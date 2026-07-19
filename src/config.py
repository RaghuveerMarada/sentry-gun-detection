"""Load config.yaml and apply environment / CLI overrides.

Secrets (API keys, webhook URLs) come from the environment, never from source.
"""

from __future__ import annotations

import os

DEFAULTS: dict = {
    "source": 0,
    "model": "models/best.pt",
    "imgsz": 640,
    "device": "",
    "conf": 0.35,
    "iou": 0.5,
    "gun_classes": ["gun", "weapon", "pistol", "rifle", "handgun"],
    "person_classes": ["person", "human"],
    "track": True,
    "vid_stride": 1,
    "alert": {
        "window_frames": 8,
        "persistence_frames": 5,
        "min_conf": 0.45,
        "cooldown_seconds": 20,
        "save_snapshots": True,
        "save_clips": True,
        "clip_seconds": 6,
        "output_dir": "alerts",
        "sound": True,
        "webhook_url": "",
    },
    "display": {"show_window": True, "show_fps": True},
    "record_output": False,
    "output_video": "output.avi",
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str = "config.yaml") -> dict:
    cfg = dict(DEFAULTS)
    if os.path.exists(path):
        try:
            import yaml

            with open(path) as f:
                cfg = _deep_merge(cfg, yaml.safe_load(f) or {})
        except ImportError:
            print("[warn] pyyaml not installed; using built-in defaults")

    # Secrets from env win over the file.
    if os.getenv("ALERT_WEBHOOK_URL"):
        cfg["alert"]["webhook_url"] = os.environ["ALERT_WEBHOOK_URL"]
    return cfg
