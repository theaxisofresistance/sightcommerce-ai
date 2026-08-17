#!/usr/bin/env python3
"""
Train a YOLO11 segmentation model on a public dataset.

This script is meant to validate a segmentation training pipeline quickly with
public datasets that Ultralytics can auto-download, such as `coco8-seg` or
`coco128-seg`.

Important:
- COCO public segmentation datasets do NOT contain a `shelf` class.
- Use this script to verify the segmentation workflow end-to-end.
- For real shelf segmentation, replace `--data` with your own shelf dataset YAML
  and keep using a `yolo11*-seg.pt` base model.

Examples:

python tools/finetune/train_yolo_seg_public.py
python tools/finetune/train_yolo_seg_public.py --data coco128-seg.yaml --epochs 20
python tools/finetune/train_yolo_seg_public.py --data data/shelf_seg/data.yaml --model yolo11s-seg.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


PUBLIC_SEG_DATASETS = {
    "coco8-seg": "coco8-seg.yaml",
    "coco128-seg": "coco128-seg.yaml",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default="coco8-seg.yaml",
        help=(
            "Dataset YAML. Built-in public options include coco8-seg.yaml and "
            "coco128-seg.yaml. You can also pass a local YAML path."
        ),
    )
    parser.add_argument("--model", default="yolo11n-seg.pt")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--project", default="runs/segment")
    parser.add_argument("--name", default="sightcommerce_yolo11n_seg_public")
    parser.add_argument(
        "--cache",
        action="store_true",
        help="Cache images for faster repeated experiments.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume the last matching run if supported by Ultralytics.",
    )
    return parser.parse_args()


def resolve_data_arg(raw_data: str) -> str:
    if raw_data in PUBLIC_SEG_DATASETS:
        return PUBLIC_SEG_DATASETS[raw_data]
    return raw_data


def describe_dataset(data_arg: str):
    if data_arg in PUBLIC_SEG_DATASETS.values():
        print(
            "Using a public Ultralytics segmentation dataset. "
            "This validates the YOLO11-seg training pipeline, but it does not train a shelf class."
        )
    elif Path(data_arg).exists():
        print(f"Using local segmentation dataset YAML: {data_arg}")
    else:
        print(
            f"Dataset argument: {data_arg}. If this is not a built-in Ultralytics dataset, "
            "make sure the YAML path is valid."
        )


def main():
    args = parse_args()
    data_arg = resolve_data_arg(args.data)
    describe_dataset(data_arg)

    model = YOLO(args.model)
    model.train(
        data=data_arg,
        task="segment",
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        patience=args.patience,
        project=args.project,
        name=args.name,
        cache=args.cache,
        resume=args.resume,
        device=args.device,
    )


if __name__ == "__main__":
    main()