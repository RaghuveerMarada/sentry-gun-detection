"""Reproducible training entry point for the weapon-detection model.

The original project trained a model but the training recipe wasn't in the repo,
so nobody (including future-you) could reproduce or improve it. This script makes
training one command, with augmentations tuned to cut false positives — the main
weakness of a live safety detector.

Prep a dataset in YOLO format with a data.yaml like:

    path: datasets/weapons
    train: images/train
    val: images/val
    names:
      0: gun
      1: person

Then:  python scripts/train.py --data datasets/weapons/data.yaml --epochs 100
"""

import argparse

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="path to dataset data.yaml")
    p.add_argument("--base", default="yolov8s.pt", help="base weights to fine-tune")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="")
    p.add_argument("--name", default="weapons", help="output run name under runs/")
    args = p.parse_args()

    model = YOLO(args.base)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device or None,
        # Augmentations that improve robustness to lighting/angle and reduce
        # false alarms; hsv + flips + mosaic are the workhorses here.
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=5.0, translate=0.1, scale=0.5,
        fliplr=0.5, mosaic=1.0, mixup=0.1,
        patience=25,
        project="runs", name=args.name,
    )

    metrics = model.val()
    print("mAP50-95:", metrics.box.map)
    print("mAP50   :", metrics.box.map50)


if __name__ == "__main__":
    main()
