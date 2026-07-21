"""Plot the false-alarm-rate curves for two models from their benchmark CSVs.

Produces the headline figure: false-alarm rate vs confidence threshold, before
and after hard-negative training.

    python scripts/plot_false_alarms.py \\
        --before eval/fa_v3_heldout/false_alarms.csv --before-label "v3 (detector only)" \\
        --after  eval/fa_hardened/false_alarms.csv    --after-label  "hardened" \\
        --out eval/false_alarm_comparison.png
"""

from __future__ import annotations

import argparse
import csv


def load(path):
    xs, ys = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            xs.append(float(row["conf_threshold"]))
            ys.append(float(row["false_alarm_rate"]) * 100)
    return xs, ys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--before-label", default="before")
    ap.add_argument("--after", required=True)
    ap.add_argument("--after-label", default="after")
    ap.add_argument("--out", default="eval/false_alarm_comparison.png")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bx, by = load(args.before)
    ax, ay = load(args.after)

    fig, ax_ = plt.subplots(figsize=(7, 4.5), dpi=140)
    ax_.plot(bx, by, "o-", color="#c0392b", lw=2, label=args.before_label)
    ax_.plot(ax, ay, "o-", color="#27ae60", lw=2, label=args.after_label)
    ax_.set_xlabel("Confidence threshold")
    ax_.set_ylabel("False-alarm rate (%)  — gun-free images flagged")
    ax_.set_title("False alarms on held-out confuser images\n(phones, wallets, banknotes, cards)")
    ax_.grid(True, alpha=0.3)
    ax_.legend()
    ax_.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(args.out)
    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
