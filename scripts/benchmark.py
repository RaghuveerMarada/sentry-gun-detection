"""Measure a model so 'better' means something. Prints per-class mAP/precision/recall.

Run this on your current best.pt to get a baseline, then again after retraining
to prove the improvement instead of guessing.

    python scripts/benchmark.py --model models/best.pt --data datasets/weapons/data.yaml
"""

import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True, help="data.yaml with a val split")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--device", default="", help='"", "cpu", "cuda:0", or "mps"')
    args = p.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    m = model.val(data=args.data, imgsz=args.imgsz, conf=args.conf,
                  device=args.device or None, verbose=False)

    print(f"\n=== {args.model} on {args.data} ===")
    print(f"mAP50-95 : {m.box.map:.3f}")
    print(f"mAP50    : {m.box.map50:.3f}")
    print(f"precision: {m.box.mp:.3f}")
    print(f"recall   : {m.box.mr:.3f}\n")

    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    for i, ap in enumerate(m.box.maps):
        print(f"  {names.get(i, i):<12} mAP50-95 {ap:.3f}")


if __name__ == "__main__":
    main()
