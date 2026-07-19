"""Import a Pascal-VOC-labeled dataset (e.g. UGR OD-WeaponDetection) into YOLO format.

Two jobs:
1. Convert VOC XML boxes to YOLO txt lines, mapping weapon-ish class names to
   gun (0).
2. Optionally pseudo-label people with a stock COCO model. Public gun datasets
   rarely label humans; fine-tuning on them as-is teaches the model that the
   people in those images are background, degrading the Human class. Auto-boxing
   them with a pretrained detector (at high confidence) prevents that.

    python scripts/import_voc.py \\
        --images "odwd/Pistol detection/Weapons" \\
        --xmls   "odwd/Pistol detection/xmls" \\
        --out    datasets/ugr_pistols \\
        --pseudo-people --device mps
"""

from __future__ import annotations

import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
GUN_NAMES = ("gun", "weapon", "pistol", "rifle", "handgun", "revolver", "firearm", "arma")
GUN_ID, PERSON_ID = 0, 1


def voc_boxes(xml_path: Path):
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    w = float(size.findtext("width"))
    h = float(size.findtext("height"))
    if w <= 0 or h <= 0:
        return None, []
    out = []
    for obj in root.iter("object"):
        name = (obj.findtext("name") or "").lower()
        if not any(k in name for k in GUN_NAMES):
            continue
        bb = obj.find("bndbox")
        x1, y1 = float(bb.findtext("xmin")), float(bb.findtext("ymin"))
        x2, y2 = float(bb.findtext("xmax")), float(bb.findtext("ymax"))
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        if bw > 0 and bh > 0:
            out.append(f"{GUN_ID} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return (w, h), out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--xmls", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--pseudo-people", action="store_true")
    p.add_argument("--pseudo-model", default="yolov8s.pt", help="COCO model for person boxes")
    p.add_argument("--pseudo-conf", type=float, default=0.5)
    p.add_argument("--device", default="")
    args = p.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    xml_by_stem = {p.stem: p for p in Path(args.xmls).rglob("*.xml")}
    images = [p for p in Path(args.images).rglob("*") if p.suffix.lower() in IMG_EXTS]

    person_model = None
    if args.pseudo_people:
        from ultralytics import YOLO

        person_model = YOLO(args.pseudo_model)

    kept = skipped = people_added = 0
    for img in sorted(images):
        xml = xml_by_stem.get(img.stem)
        if xml is None:
            skipped += 1
            continue
        _, lines = voc_boxes(xml)
        if not lines:
            skipped += 1
            continue

        if person_model is not None:
            res = person_model.predict(
                str(img), conf=args.pseudo_conf, classes=[0],  # COCO 0 = person
                device=args.device or None, verbose=False,
            )[0]
            for b in res.boxes:
                cx, cy, bw, bh = (float(v) for v in b.xywhn[0])
                lines.append(f"{PERSON_ID} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                people_added += 1

        shutil.copy(img, out / "images" / img.name)
        (out / "labels" / f"{img.stem}.txt").write_text("\n".join(lines))
        kept += 1

    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images\nval: images\nnames:\n  0: gun\n  1: person\n"
    )
    print(f"[done] {kept} images imported, {skipped} skipped, "
          f"{people_added} pseudo-person boxes -> {out}")


if __name__ == "__main__":
    main()
