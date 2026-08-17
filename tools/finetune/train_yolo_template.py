#!/usr/bin/env python3
"""
Optional YOLO fine-tuning template.

Expected dataset YAML example:

path: data/sightcommerce_yolo
train: images/train
val: images/val
names:
  0: person
  1: interacting_person

Baseline app does NOT require these weights.
"""
import argparse
from ultralytics import YOLO

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sightcommerce_yolo/data.yaml")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default="sightcommerce_yolo11n")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name=args.name,
    )

if __name__ == "__main__":
    main()
