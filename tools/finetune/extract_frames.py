#!/usr/bin/env python3
"""
Extract representative frames from downloaded RetailAction videos.
This prepares material for later YOLO annotation; it does not invent bounding-box labels.
"""
from pathlib import Path
import argparse
import cv2

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/retailaction_subset")
    ap.add_argument("--out", default="data/retailaction_frames")
    ap.add_argument("--every", type=int, default=30, help="Save every Nth frame.")
    ap.add_argument("--max-per-video", type=int, default=50)
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    videos = sorted(root.rglob("*.mp4"))
    if not videos:
        raise SystemExit(f"No MP4 found under {root}")

    total = 0
    for video in videos:
        cap = cv2.VideoCapture(str(video))
        frame_idx = saved = 0
        stem = video.stem + "_" + video.parent.name

        while saved < args.max_per_video:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if frame_idx % args.every != 0:
                continue

            dst = out / f"{stem}_{frame_idx:06d}.jpg"
            cv2.imwrite(str(dst), frame)
            saved += 1
            total += 1

        cap.release()
        print(f"{video}: {saved} frames")

    print(f"Total extracted: {total}")

if __name__ == "__main__":
    main()
