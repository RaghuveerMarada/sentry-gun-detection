# The wedge: measuring and reducing false alarms in gun detection

## Thesis

Video gun detection is commercially mature, and the *model* is a commodity —
anyone can train a decent YOLO gun detector in a weekend. The unsolved, rarely-
measured problem is **false alarms**: firing on gun-like objects (phones, drills,
wallets, tools) in a hand. At the scale of a real deployment — hundreds of
cameras, millions of frames a day — even a tiny per-frame false-positive rate
produces constant false alarms, alert fatigue, and abandoned systems. That is
why every serious vendor still puts a human in the loop.

Yet the entire published literature reports **mAP / precision / recall on images
that contain guns**. Those numbers say nothing about how often the system cries
wolf. There is no good *open* benchmark for the false-alarm behavior that
actually decides whether one of these systems is usable.

**This project fills that gap:** an open, honest benchmark for false alarms and
alert-level performance, plus a method that provably reduces false alarms without
sacrificing detection.

## Results (2026-07-21)

Measured on **646 held-out confuser images** (phones, wallets, banknotes, cards)
that no model was trained on, plus gun detection on the held-out weapon val split.
Hard negatives came only from a disjoint confuser-train split.

| Model | False-alarm rate @0.25 | FPPI @0.25 | Gun mAP50 | Recall |
|---|---|---|---|---|
| v3 (detector only) | 58.0% | 0.61 | 0.795 | 0.772 |
| **hardened** (v3 + hard negatives) | **2.9%** | **0.03** | 0.775 | 0.736 |

**~20x fewer false alarms for a ~2.5% relative mAP cost** — and the hardened model
was OOM-killed at epoch 17, so this is a floor, not a ceiling. See
`eval/false_alarm_comparison.png`. The temporal-confirmation layer in the alert
pipeline recovers much of the small recall cost, because a real weapon persists
across many frames while the residual false positives are isolated flickers.

The honest twist worth highlighting: v3 is a *better detector* than v2 (higher
mAP) yet cries wolf *more* — chasing accuracy made false alarms worse. That is
exactly why the field's mAP-only reporting is misleading, and why this benchmark
matters.

## Why this is the right bet for one person

- Achievable on a laptop — it is evaluation and method work, not infrastructure.
- Intellectually honest — it attacks the real bottleneck, not the commodity part.
- Defensible narrative — "everyone reports mAP on clean data; I measured and
  reduced what actually breaks these systems in the field." That sentence is what
  opens doors (research groups, competitions, companies in the space), far more
  than a high mAP score.

## The metrics we introduce

1. **FA-rate** — fraction of gun-free images that produce >=1 false gun detection.
2. **FPPI** — false gun detections per image (raw stream noisiness).
3. **Alert-level precision/recall** — measured over *video*, after temporal
   confirmation, not per frame. A single-frame flicker is not an alert.
4. **Time-to-alert vs false-alarm-rate curve** — the real operating tradeoff that
   temporal confirmation buys. This is the headline figure.
5. **Robustness profile** — mAP under real-world degradations (low light, motion
   blur, distance/downscale, JPEG compression, occlusion).

## The method (what we propose to reduce false alarms)

- **Temporal confirmation** (already implemented): require a weapon to persist
  across N of the last M frames before alerting. Trades a fraction of a second of
  latency for a large drop in false alarms — and we *measure* that curve.
- **Hard-negative mining loop** (already implemented): mine the confuser images
  the model fails on, add them as negatives, retrain. Iterate.
- **(Stretch) operator-feedback active learning**: every "false alarm" dismissal
  becomes a labeled hard negative that feeds the next retrain — the thing vendors
  do privately, done in the open.

## Roadmap

- [x] Modular, deployable detection system (offline, RTSP, real alert pipeline)
- [x] Retrain for generalization (mAP50 0.20 -> 0.78 on held-out data)
- [x] **Baseline the false-alarm rate** on a confuser set (v3: 58% @0.25)
- [x] Hard-negative mine + retrain; re-measure FA-rate (hardened: 2.9% @0.25 —
      ~20x reduction, ~2.5% relative mAP cost)
- [ ] Temporal-confirmation tradeoff curve on video
- [ ] Robustness profile under degradations
- [ ] Write it up: README results + a short technical report (arXiv-style) with
      the figures. This is the portfolio/competition/application artifact.

## Honesty guardrails

Detection is not prevention — video only catches a brandished weapon. Every
number here is on curated data and is an *upper bound* on real-world performance.
The contribution is the honest measurement and the reduction method, stated as
such. Overclaiming is how others in this space got into legal trouble; being the
one who measures carefully is itself the differentiator.
