"""The false-alarm benchmark: how often does the model cry wolf?

Standard gun-detection metrics (mAP, precision, recall) are all measured on
images that CONTAIN guns. They say nothing about the failure mode that actually
sinks these systems in the field: firing on gun-*like* objects — phones, drills,
wallets, tools — held in a hand. This script measures exactly that.

Point it at a folder of images KNOWN to contain no firearms. It runs one
inference pass at a low confidence floor, then sweeps decision thresholds and
reports, at each one:

  - FA-rate : fraction of images with >=1 false gun detection (image-level alarm)
  - FPPI    : false gun detections per image (how noisy the raw stream is)

Lower is better; both should be read alongside the model's recall on real guns
(there is always a tradeoff). This is the honest operating-point picture that
mAP hides.

    python scripts/eval_false_positives.py --model models/best_v2.pt \\
        --images "datasets/_src/odwd/Weapons and similar handled objects" \\
        --device cpu --save-worst 12
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
THRESHOLDS = [0.10, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--images", required=True, help="folder of KNOWN gun-free images")
    p.add_argument("--device", default="cpu", help="cpu keeps GPU free for training")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--floor", type=float, default=0.10, help="lowest conf to capture")
    p.add_argument("--save-worst", type=int, default=0, help="save N highest-conf false alarms")
    p.add_argument("--out", default="eval/false_alarms")
    args = p.parse_args()

    from src.config import load_config
    from src.detector import Detector

    cfg = load_config()
    cfg.update(model=args.model, device=args.device, imgsz=args.imgsz,
               conf=args.floor, iou=0.5, track=False)
    det = Detector(cfg)

    images = sorted(p for p in Path(args.images).rglob("*") if p.suffix.lower() in IMG_EXTS)
    if not images:
        raise SystemExit(f"no images under {args.images!r}")
    print(f"[info] {len(images)} gun-free images | model={args.model} | device={args.device}")

    # One pass: record every false gun detection's confidence per image.
    per_image_gun_confs: list[tuple[Path, list[float]]] = []
    worst: list[tuple[float, Path]] = []
    import cv2

    for i, img_path in enumerate(images, 1):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        confs = [d.confidence for d in det.detect(frame) if d.is_gun]
        per_image_gun_confs.append((img_path, confs))
        if confs:
            worst.append((max(confs), img_path))
        if i % 100 == 0:
            print(f"  {i}/{len(images)}")

    n = len(per_image_gun_confs)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    print(f"\n=== False-alarm benchmark: {args.model} on {n} gun-free images ===")
    print(f"{'conf':>6} {'FA-rate':>9} {'FPPI':>8}   {'alarms':>7}")
    for t in THRESHOLDS:
        alarm_imgs = sum(1 for _, cs in per_image_gun_confs if any(c >= t for c in cs))
        total_fp = sum(sum(1 for c in cs if c >= t) for _, cs in per_image_gun_confs)
        fa_rate = alarm_imgs / n
        fppi = total_fp / n
        rows.append([t, round(fa_rate, 4), round(fppi, 4), alarm_imgs])
        print(f"{t:>6.2f} {fa_rate:>8.1%} {fppi:>8.3f}   {alarm_imgs:>7}")

    with open(out_dir / "false_alarms.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["conf_threshold", "false_alarm_rate", "fppi", "alarm_images"])
        w.writerows(rows)
    print(f"\n[saved] {out_dir / 'false_alarms.csv'}")

    if args.save_worst and worst:
        worst.sort(reverse=True)
        wdir = out_dir / "worst"
        wdir.mkdir(exist_ok=True)
        for rank, (conf, path) in enumerate(worst[: args.save_worst], 1):
            frame = cv2.imread(str(path))
            from src.draw import draw_detections
            draw_detections(frame, det.detect(frame))
            cv2.imwrite(str(wdir / f"{rank:02d}_conf{conf:.2f}_{path.stem}.jpg"), frame)
        print(f"[saved] {len(worst[:args.save_worst])} worst false alarms -> {wdir}")


if __name__ == "__main__":
    main()
