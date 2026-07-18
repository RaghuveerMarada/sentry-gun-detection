# Sentry — Real-Time Weapon Detection

A live weapon-detection system built to help prevent gun violence. It watches a
camera feed, detects firearms and people with a YOLO model, and — the important
part — runs a **real alert pipeline**: it confirms a threat across multiple
frames, then saves evidence, logs the event, sounds an alarm, and can notify a
webhook.

This is the successor to my SunnyHacks / Random Forest Hackathon project. That
version was a single script with a hardcoded model path, a per-frame cloud API
call, and an on-screen text flash. This version is portable, runs fully offline,
and treats alerting as the product.

## What changed from the hackathon version

| Area | Before | Now |
|------|--------|-----|
| Class logic | `class 1 = person, else = gun` | Matches on `model.names` by keyword — works with any taxonomy |
| Thresholds | none (Roboflow at 5%) | Configurable confidence + IoU, per-alert min confidence |
| Alerting | on-screen text only | Persistence check → snapshot + clip + CSV log + sound + webhook, with cooldown |
| False alarms | one frame fires it | Must persist across N of the last M frames |
| Police model | Roboflow API every frame (needs internet) | Removed; runs **fully offline**. Add classes to your own model instead |
| Portability | hardcoded `/Users/...best.pt` + inline API key | `config.yaml` + CLI flags + env vars |
| Stability | boxes flicker | ByteTrack tracking + optional frame-skipping |
| Sources | webcam only | webcam, video file, or RTSP/IP camera |
| Demo | local window | optional browser dashboard (`src/web.py`) |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Put your trained weights at `models/best.pt` (weights are git-ignored — host them
on a GitHub Release, Git LFS, or Drive and document the link here).

## Run

```bash
python -m src.main                          # webcam, using config.yaml
python -m src.main --source clip.mp4        # a video file
python -m src.main --source rtsp://cam/live # an IP / CCTV camera
python -m src.main --no-window              # headless (server / Raspberry Pi)
python -m src.web                           # browser dashboard at :8000
```

Press `q` or `ESC` to quit. Alerts land in `alerts/` (snapshots, clips,
`events.csv`).

## Configuration

Everything lives in [`config.yaml`](config.yaml) and can be overridden per-run
with CLI flags. Secrets come from the environment:

```bash
export ALERT_WEBHOOK_URL="https://discord.com/api/webhooks/..."
```

## Retraining

Training is now one command, with augmentations tuned to cut false positives:

```bash
python scripts/train.py --data datasets/weapons/data.yaml --epochs 100
```

## Roadmap

- Export to ONNX / TensorRT for edge devices (Jetson, Raspberry Pi).
- Multi-camera fan-in with per-camera zones.
- Region-of-interest masking to ignore known-safe areas.
- SMS / phone-call escalation (Twilio) for confirmed alerts.

## Responsible use

This is a detection aid, not a replacement for human judgment or trained
security personnel. It will make mistakes in both directions. Any deployment
that could trigger a real-world response should keep a human in the loop and
respect local privacy law and consent requirements for camera monitoring.
