# Sentry — Real-Time Weapon Detection, Measured Honestly

A live weapon-detection system built to help prevent gun violence — and, more
importantly, an honest study of the failure mode the field usually hides: **how
often a gun detector cries wolf on everyday objects** (phones, wallets, cards)
and how to fix it.

This is the successor to my SunnyHacks / Random Forest Hackathon project
([GunDetection_SunnyHacks](https://github.com/RaghuveerMarada/GunDetection_SunnyHacks)).
That version was a single script with a hardcoded path and an on-screen text
flash. This version is portable, runs fully offline, ships a real alert
pipeline, and — the point of the project — **quantifies and reduces false
alarms** on held-out data.

## The headline result

Standard gun-detection papers report mAP on images that *contain* guns. They say
nothing about false alarms, which is what actually sinks these systems in the
field. So I built a benchmark for it and measured the fix.

On **646 held-out confuser images** (people holding phones, wallets, banknotes,
cards — never seen in training):

![False-alarm rate before vs after](assets/false_alarm_comparison.png)

| Model | False-alarm rate @0.25 | Gun mAP50 (held-out) | Recall |
|---|---|---|---|
| Best detector (v3) | **58.0%** | 0.795 | 0.772 |
| **Hardened** (v3 + hard negatives) | **2.9%** | 0.775 | 0.736 |

**~20× fewer false alarms for a ~2.5% relative cost in detection.** The honest
twist: v3 is a *better* detector than the earlier model yet cries wolf *more* —
proof that mAP alone is a misleading way to judge these systems.

Same purse and phone, before and after hard-negative training:

![Before/after on a purse](assets/beforeafter_purse.jpg)
![Before/after on a phone](assets/beforeafter_phone.jpg)

Detection still works — the hardened model on a real weapon:

![Detection example](assets/detection_example.jpg)

The full thesis, method, and roadmap are in [DIFFERENTIATOR.md](DIFFERENTIATOR.md);
the training recipe and generalization story are in [TRAINING.md](TRAINING.md).

## Quickstart

```bash
git clone <this-repo-url>
cd sentry-gun-detection
./run.sh                       # live webcam (first run auto-installs deps)
```

macOS will ask for camera permission the first time — click OK. A window opens
with the live feed; a confirmed weapon triggers a snapshot + clip + sound saved
to `alerts/`. Press `q` or `Esc` to quit.

```bash
./run.sh --source clip.mp4     # run on a video file
./run.sh --no-window           # headless (server / Raspberry Pi), still logs alerts
./run.sh --model models/best_v3.pt   # max-recall model instead of the low-false-alarm default
```

The default model `models/best_hardened.pt` is included and runs on the Apple GPU
(`--device mps`, ~77 FPS) out of the box.

## What it does

- **Detects** guns and people with a fine-tuned YOLOv8 model, resolving classes
  by name (not brittle indices) with configurable confidence/IoU and ByteTrack
  tracking.
- **Confirms before alerting** — a weapon must persist across several frames, so
  a single flickered false positive never fires an alarm.
- **Alerts for real** — on a confirmed threat it saves an annotated snapshot, a
  video clip of the moment, a timestamped CSV log, plays a sound, and can POST to
  a webhook (Discord/Slack), all with a cooldown so it never spams.
- **Runs anywhere** — webcam, video file, or RTSP/IP camera; fully offline; a
  browser dashboard (`src/web.py`) for demos.

## How it improved on the hackathon version

| Area | Before | Now |
|------|--------|-----|
| Generalization | mAP50 0.20 on unseen data | **0.78–0.80** after retraining |
| False alarms | never measured | **measured (58%) and reduced to 2.9%** |
| Class logic | `class 1 = person, else gun` | matched by name from the model |
| Alerting | on-screen text | snapshot + clip + CSV + sound + webhook, debounced |
| Police model | Roboflow API every frame (online-only) | removed — runs fully offline |
| Portability | hardcoded path + inline API key | config + CLI flags + env vars |
| Sources | webcam only | webcam / file / RTSP |

## Repo layout

```
src/            detector, alert pipeline, drawing, config, main loop, web dashboard
scripts/        train, benchmark, false-alarm eval, dataset prep, hard-negative mining, plotting
models/          best_hardened.pt (default, included)
assets/          figures used in this README
DIFFERENTIATOR.md  the research thesis + results
TRAINING.md        how the model was (re)trained, with data sources
```

## Honest limitations (read these)

Detection is not prevention — video only catches a *brandished* weapon, often
seconds before or during an incident. Every number here is on curated data and is
an **upper bound** on real-world performance. This is a detection aid, not a
replacement for human judgment or trained security staff, and any real deployment
should keep a human in the loop and respect local privacy law. Being careful about
these claims is deliberate: overstating detection performance is exactly what has
gotten commercial vendors into legal trouble.

## Data & credits

Retraining used the University of Granada
[OD-WeaponDetection](https://github.com/ari-dasci/OD-WeaponDetection) datasets
(pistols + the Sohas "similar handled objects" confuser set). Built with
[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) and OpenCV.

## License

MIT — see [LICENSE](LICENSE).
