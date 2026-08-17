#!/usr/bin/env python3
"""
Small-subset RetailAction downloader.

Default: max 10 .mp4 files from validation split.
Uses HTTP Range against Hugging Face TAR archives and aborts if Range is unsupported,
so it does not intentionally fall back to a full multi-GB archive download.
"""
from __future__ import annotations
import argparse, json, os
from pathlib import Path
import requests

REPO_ID = "standard-cognition/RetailAction"
BASE = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main"
BLOCK = 512

def octal(raw: bytes) -> int:
    raw = raw.rstrip(b"\0 ").strip()
    return int(raw, 8) if raw else 0

def parse_header(block: bytes):
    if len(block) != BLOCK:
        raise EOFError("Short TAR header")
    if block == b"\0" * BLOCK:
        return None
    name = block[:100].rstrip(b"\0").decode("utf-8", "replace")
    prefix = block[345:500].rstrip(b"\0").decode("utf-8", "replace")
    if prefix:
        name = f"{prefix}/{name}"
    return name, octal(block[124:136])

class RangeReader:
    def __init__(self, url, token=None, timeout=60):
        self.url = url
        self.timeout = timeout
        self.s = requests.Session()
        self.auth = {"Authorization": f"Bearer {token}"} if token else {}

    def get(self, start, end):
        h = dict(self.auth)
        h["Range"] = f"bytes={start}-{end}"
        r = self.s.get(self.url, headers=h, allow_redirects=True, timeout=self.timeout)
        if r.status_code != 206:
            raise RuntimeError(
                f"HTTP Range unsupported (status {r.status_code}). "
                "Aborting instead of downloading the full archive."
            )
        return r.content

def sample_id(name):
    for p in Path(name).parts:
        if p.startswith("sample_"):
            return p
    return None

def safe_path(root, member):
    p = Path(member)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"Unsafe path: {member}")
    dst = (root / p).resolve()
    rr = root.resolve()
    if rr not in dst.parents and dst != rr:
        raise ValueError(f"Unsafe destination: {dst}")
    return dst

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train","validation","test"], default="validation")
    ap.add_argument("--max-videos", type=int, default=10)
    ap.add_argument("--out", default="data/retailaction_subset")
    ap.add_argument("--token", default=os.getenv("HF_TOKEN"))
    ap.add_argument("--timeout", type=int, default=60)
    args = ap.parse_args()

    if not 1 <= args.max_videos <= 100:
        ap.error("--max-videos must be 1..100")

    url = f"{BASE}/data/{args.split}.tar"
    out = Path(args.out) / args.split
    out.mkdir(parents=True, exist_ok=True)
    rr = RangeReader(url, args.token, args.timeout)

    offset = 0
    downloaded = 0
    chosen_samples = set()

    while downloaded < args.max_videos:
        header = rr.get(offset, offset + BLOCK - 1)
        parsed = parse_header(header)
        if parsed is None:
            break

        name, size = parsed
        payload_start = offset + BLOCK
        padded = ((size + BLOCK - 1) // BLOCK) * BLOCK
        next_offset = payload_start + padded

        is_video = name.lower().endswith(".mp4")
        is_meta = name.lower().endswith("metadata.json")
        sid = sample_id(name)

        if is_video and downloaded < args.max_videos:
            dst = safe_path(out, name)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(rr.get(payload_start, payload_start + size - 1))
            downloaded += 1
            if sid:
                chosen_samples.add(sid)
            print(f"[{downloaded}/{args.max_videos}] {name}")

        elif is_meta and sid in chosen_samples:
            dst = safe_path(out, name)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(rr.get(payload_start, payload_start + size - 1))

        offset = next_offset

    summary = {
        "repo": REPO_ID,
        "split": args.split,
        "downloaded_videos": downloaded,
        "max_videos": args.max_videos,
    }
    (out / "subset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
