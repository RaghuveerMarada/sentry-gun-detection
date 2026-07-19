"""Merge several YOLO datasets into one clean, unified two-class dataset.

Public gun datasets each use their own class order and names. This tool reads
each source's data.yaml, remaps its classes to a unified schema (default:
gun=0, person=1) BY NAME, drops classes that don't map, folds in any hard-negative
folders, and writes a fresh train/val split. Consistent labels across sources is
one of the biggest, least glamorous drivers of a better model.

    python scripts/prepare_dataset.py \\
        --src datasets/roboflow_guns/data.yaml \\
        --src datasets/kaggle_guns/data.yaml \\
        --negatives datasets/hard_negatives/images \\
        --out datasets/weapons --val-split 0.2
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
UNIFIED = {"gun": 0, "person": 1}
MATCHERS = {
    "gun": ("gun", "weapon", "pistol", "rifle", "handgun", "firearm"),
    "person": ("person", "people", "human"),
}


def unified_id(source_name: str):
    low = source_name.lower()
    for target, keys in MATCHERS.items():
        if any(k in low for k in keys):
            return UNIFIED[target]
    return None  # class we don't care about -> dropped


def load_source(data_yaml: Path):
    import yaml

    doc = yaml.safe_load(data_yaml.read_text())
    names = doc.get("names", [])
    if isinstance(names, dict):
        names = {int(k): v for k, v in names.items()}
    else:
        names = {i: n for i, n in enumerate(names)}
    root = Path(doc.get("path", data_yaml.parent))
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    return names, root


def image_label_pairs(root: Path):
    for img in root.rglob("*"):
        if img.suffix.lower() not in IMG_EXTS or "labels" in img.parts:
            continue
        # YOLO convention: .../images/foo.jpg -> .../labels/foo.txt
        label = Path(str(img).replace("/images/", "/labels/")).with_suffix(".txt")
        yield img, (label if label.exists() else None)


def remap_label(label_path: Path, src_names: dict) -> list[str]:
    out = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        new_id = unified_id(src_names.get(int(parts[0]), ""))
        if new_id is not None:
            out.append(" ".join([str(new_id)] + parts[1:]))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", action="append", default=[], help="source data.yaml (repeatable)")
    p.add_argument("--negatives", action="append", default=[], help="folder of gun-free images (repeatable)")
    p.add_argument("--out", default="datasets/weapons")
    p.add_argument("--val-split", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    random.seed(args.seed)
    out = Path(args.out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0, "neg": 0}

    def place(img: Path, label_lines: list[str], idx: int):
        split = "val" if random.random() < args.val_split else "train"
        stem = f"{img.stem}_{idx}"
        shutil.copy(img, out / "images" / split / f"{stem}{img.suffix}")
        (out / "labels" / split / f"{stem}.txt").write_text("\n".join(label_lines))
        counts[split] += 1
        if not label_lines:
            counts["neg"] += 1

    idx = 0
    for src in args.src:
        names, root = load_source(Path(src))
        print(f"[src] {src}  names={names}")
        for img, label in image_label_pairs(root):
            lines = remap_label(label, names) if label else []
            place(img, lines, idx)
            idx += 1

    for neg_dir in args.negatives:
        for img in Path(neg_dir).rglob("*"):
            if img.suffix.lower() in IMG_EXTS:
                place(img, [], idx)  # empty label = hard negative
                idx += 1

    data_yaml = out / "data.yaml"
    data_yaml.write_text(
        f"path: {out.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n  0: gun\n  1: person\n"
    )
    print(f"[done] train={counts['train']} val={counts['val']} "
          f"(hard-negatives={counts['neg']}) -> {data_yaml}")


if __name__ == "__main__":
    main()
