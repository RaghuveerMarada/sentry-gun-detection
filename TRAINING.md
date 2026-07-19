# Making the model better

`best.pt` at 89% mAP is a solid start. Getting it higher — and, more importantly,
making it *false-positive-resistant* so it doesn't cry wolf on a live feed — is
mostly about **data**, not model architecture. Here's the playbook, in priority
order.

## 1. Add hard negatives (biggest win for a live demo)

A gun detector that fires on phones, drills, and wallets is useless in the field.
Feed it gun-free images and capture the ones it wrongly flags:

```bash
python scripts/mine_false_positives.py --model models/best.pt \
    --images ~/some_folder_of_gun_free_photos --out datasets/hard_negatives
```

Then include `datasets/hard_negatives` when you build the dataset (step 3). This
alone usually does more for real-world reliability than any accuracy tweak.

## 2. Diversify the positive data

The gap between 89% and 95%+ is almost always *coverage*. You want guns:
- at many distances (across a room, not just held up to the lens),
- many angles and partial occlusion (in a hand, in a waistband, side-on),
- varied lighting (dim hallway, backlit, night),
- varied types (pistol, rifle, so the class generalizes),
- and the "on a phone screen" case you already handle — keep those.

Public sources to pull from (all YOLO-exportable):
- **Roboflow Universe** — search "weapon detection" / "gun detection"; thousands
  of labeled images, export in YOLOv8 format.
- **Kaggle** — "Guns Object Detection" and similar sets.
- **Sohas weapon dataset** / **Monash Gun dataset** — academic, well-labeled.

Label them consistently as just two classes: `gun` and `person`. Drop the
Roboflow police class entirely — it's what forced the online-only API and hurt
reliability.

## 3. Merge everything into one clean dataset

```bash
python scripts/prepare_dataset.py \
    --src datasets/roboflow_guns/data.yaml \
    --src datasets/kaggle_guns/data.yaml \
    --negatives datasets/hard_negatives/images \
    --out datasets/weapons --val-split 0.2
```

This remaps every source's classes to `gun=0, person=1` by name, folds in the
hard negatives, and writes `datasets/weapons/data.yaml`.

## 4. Retrain

Fine-tune from your existing weights (faster) or from a fresh base:

```bash
# continue from what you have:
python scripts/train.py --data datasets/weapons/data.yaml --base models/best.pt --epochs 80

# or a stronger/newer base for a bigger jump (needs more compute):
python scripts/train.py --data datasets/weapons/data.yaml --base yolo11m.pt --imgsz 960 --epochs 120
```

Bumping `--imgsz` to 960 noticeably helps small/distant guns. A larger base
(`yolov8m/l`, `yolo11m`) raises the ceiling if you have a GPU.

## 5. Prove it improved

```bash
python scripts/benchmark.py --model models/best.pt         --data datasets/weapons/data.yaml  # before
python scripts/benchmark.py --model runs/weapons/weights/best.pt --data datasets/weapons/data.yaml  # after
```

Watch **precision** (false-positive resistance) as much as mAP — for a safety
alarm, a model that's 3% lower mAP but far fewer false alarms is the better model.

## Where to run it

Training needs a GPU to be practical. Options: your old computer (where the data
lives), a free **Google Colab / Kaggle** GPU notebook, or a cheap cloud GPU. CPU
training is possible but slow — fine for a tiny fine-tune, painful for a full run.
