"""Hard-negative mining — the single best way to cut false alarms.

Point this at a folder of images that contain NO weapons (people holding phones,
drills, wallets, remotes, tools, empty rooms, hands in pockets...). Any image the
model wrongly flags as a weapon is a "hard negative". Copy those into your
training set with EMPTY label files and retrain — the model learns what is *not*
a gun, which is exactly what makes a live safety demo trustworthy.

    python scripts/mine_false_positives.py --model models/best.pt \\
        --images path/to/gun_free_images --out datasets/hard_negatives --conf 0.25
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
GUN_KEYWORDS = ("gun", "weapon", "pistol", "rifle", "handgun")


def is_gun(name: str) -> bool:
    low = name.lower()
    return any(k in low for k in GUN_KEYWORDS)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--images", required=True, help="folder of KNOWN gun-free images")
    p.add_argument("--out", default="datasets/hard_negatives")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=640)
    args = p.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))

    out_dir = Path(args.out)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)

    images = [p for p in Path(args.images).rglob("*") if p.suffix.lower() in IMG_EXTS]
    print(f"[info] scanning {len(images)} gun-free images at conf>={args.conf}")

    flagged = 0
    for img in images:
        res = model.predict(str(img), conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        labels = [names.get(int(b.cls[0]), "") for b in res.boxes]
        if any(is_gun(name) for name in labels):
            flagged += 1
            shutil.copy(img, out_dir / "images" / img.name)
            # empty label file == "this image contains no objects to detect"
            (out_dir / "labels" / f"{img.stem}.txt").touch()

    print(f"[done] {flagged} false positives found -> {out_dir}")
    print("Add these (with their empty labels) to your training set and retrain.")


if __name__ == "__main__":
    main()
