"""Set up the false-alarm-reduction experiment, honestly.

To claim we reduced false alarms, we must NOT grade on the images we trained on.
So this splits the confuser set into:

  - confusers_train : added to training as hard negatives (empty labels)
  - confusers_test  : held out, used ONLY to measure the final FA-rate

It then builds `weapons_hardened`, which is the exact same weapon train/val split
as `weapons` (so gun recall stays comparable) PLUS the confuser-train images as
negatives in the train split only. Images are symlinked to save disk; labels are
real files. Deterministic given --seed.

    python scripts/prep_hardening_experiment.py \\
        --confusers datasets/confusers --weapons datasets/weapons \\
        --out-hardened datasets/weapons_hardened \\
        --test-dir datasets/confusers_test --test-frac 0.2
"""

from __future__ import annotations

import argparse
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def class_of(p: Path) -> str:
    return p.name.split("_", 1)[0]


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src.resolve())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confusers", required=True)
    ap.add_argument("--weapons", required=True)
    ap.add_argument("--out-hardened", required=True)
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--test-frac", type=float, default=0.2)
    args = ap.parse_args()

    conf_imgs = sorted(
        (p for p in Path(args.confusers).iterdir() if p.suffix.lower() in IMG_EXTS),
        key=lambda p: p.name,
    )
    by_class: dict[str, list[Path]] = {}
    for p in conf_imgs:
        by_class.setdefault(class_of(p), []).append(p)

    k = max(2, round(1 / args.test_frac))
    train_neg: list[Path] = []
    test: list[Path] = []
    for cls in sorted(by_class):
        for i, p in enumerate(sorted(by_class[cls], key=lambda p: p.name)):
            (test if i % k == 0 else train_neg).append(p)

    # held-out confuser test set
    test_dir = Path(args.test_dir)
    for p in test:
        link(p, test_dir / p.name)

    # hardened dataset = weapons (symlinked) + confuser-train negatives in train
    weapons = Path(args.weapons)
    out = Path(args.out_hardened)
    kept_gun = 0
    for split in ("train", "val"):
        for img in (weapons / "images" / split).iterdir():
            if img.suffix.lower() not in IMG_EXTS:
                continue
            link(img, out / "images" / split / img.name)
            lbl = weapons / "labels" / split / f"{img.stem}.txt"
            dst_lbl = out / "labels" / split / f"{img.stem}.txt"
            dst_lbl.parent.mkdir(parents=True, exist_ok=True)
            dst_lbl.write_text(lbl.read_text() if lbl.exists() else "")
            kept_gun += 1

    for p in train_neg:
        link(p, out / "images" / "train" / p.name)
        (out / "labels" / "train" / f"{p.stem}.txt").write_text("")  # negative

    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\n"
        "names:\n  0: gun\n  1: person\n"
    )

    print(f"[done] confuser split: {len(train_neg)} train-negatives, {len(test)} held-out test")
    print(f"[done] hardened dataset: {kept_gun} weapon images + {len(train_neg)} negatives -> {out}")
    print(f"[done] held-out confuser test -> {test_dir}")


if __name__ == "__main__":
    main()
