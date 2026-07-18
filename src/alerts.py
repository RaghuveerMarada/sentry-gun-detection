"""Alert pipeline: the part that actually makes this a safety tool.

A single-frame flag is not an alert. Here we require a weapon to persist across
several recent frames, then fire ONE alert (with a cooldown) that:
  - saves an annotated snapshot,
  - saves a short clip of the seconds around the event,
  - appends a row to a CSV event log,
  - plays a local sound,
  - posts to an optional webhook (Discord/Slack/generic) on a background thread.

Everything is best-effort and guarded, so a failing webhook or missing sound
device never crashes the video loop.
"""

from __future__ import annotations

import csv
import datetime as dt
import os
import platform
import subprocess
import threading
from collections import deque

import cv2


class AlertManager:
    def __init__(self, cfg: dict):
        a = cfg.get("alert", {})
        self.window = int(a.get("window_frames", 8))
        self.persistence = int(a.get("persistence_frames", 5))
        self.min_conf = float(a.get("min_conf", 0.45))
        self.cooldown = float(a.get("cooldown_seconds", 20))
        self.save_snapshots = bool(a.get("save_snapshots", True))
        self.save_clips = bool(a.get("save_clips", True))
        self.clip_seconds = float(a.get("clip_seconds", 6))
        self.output_dir = a.get("output_dir", "alerts")
        self.sound = bool(a.get("sound", True))
        self.webhook_url = a.get("webhook_url") or ""

        os.makedirs(self.output_dir, exist_ok=True)
        self.log_path = os.path.join(self.output_dir, "events.csv")
        if not os.path.exists(self.log_path):
            with open(self.log_path, "w", newline="") as f:
                csv.writer(f).writerow(["timestamp", "max_confidence", "num_weapons", "snapshot", "clip"])

        self._recent = deque(maxlen=self.window)          # bools: weapon present this frame
        self._frame_buffer = deque(maxlen=256)            # (frame, ts) for clip assembly
        self._last_alert_ts = 0.0
        self._fps = 15.0

    def set_fps(self, fps: float) -> None:
        if fps and fps > 0:
            self._fps = float(fps)
            self._frame_buffer = deque(self._frame_buffer, maxlen=max(1, int(self._fps * self.clip_seconds)))

    def update(self, gun_detections: list, raw_frame, now: float) -> bool:
        """Feed one frame of results. Returns True exactly when an alert fires."""
        self._frame_buffer.append(raw_frame.copy())

        strong = [d for d in gun_detections if d.confidence >= self.min_conf]
        self._recent.append(len(strong) > 0)

        confirmed = sum(self._recent) >= self.persistence
        cooling = (now - self._last_alert_ts) < self.cooldown
        if not (confirmed and not cooling):
            return False

        self._last_alert_ts = now
        self._fire(strong, raw_frame)
        return True

    # -- side effects -------------------------------------------------------
    def _fire(self, weapons: list, frame) -> None:
        ts = dt.datetime.now()
        stamp = ts.strftime("%Y%m%d_%H%M%S")
        max_conf = round(max((w.confidence for w in weapons), default=0.0), 3)

        snap_path = ""
        if self.save_snapshots:
            snap_path = os.path.join(self.output_dir, f"gun_{stamp}.jpg")
            cv2.imwrite(snap_path, frame)

        clip_path = ""
        if self.save_clips and self._frame_buffer:
            clip_path = self._write_clip(stamp)

        with open(self.log_path, "a", newline="") as f:
            csv.writer(f).writerow([ts.isoformat(timespec="seconds"), max_conf, len(weapons), snap_path, clip_path])

        if self.sound:
            self._play_sound()

        if self.webhook_url:
            threading.Thread(
                target=self._post_webhook,
                args=(ts.isoformat(timespec="seconds"), max_conf, len(weapons)),
                daemon=True,
            ).start()

        print(f"[ALERT] {ts:%H:%M:%S}  weapon detected  conf={max_conf}  count={len(weapons)}  -> {snap_path}")

    def _write_clip(self, stamp: str) -> str:
        frames = list(self._frame_buffer)
        h, w = frames[0].shape[:2]
        path = os.path.join(self.output_dir, f"gun_{stamp}.mp4")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), self._fps, (w, h))
        for fr in frames:
            writer.write(fr)
        writer.release()
        return path

    def _play_sound(self) -> None:
        try:
            system = platform.system()
            if system == "Darwin":
                subprocess.Popen(["afplay", "/System/Library/Sounds/Sosumi.aiff"])
            elif system == "Windows":
                import winsound

                winsound.Beep(1000, 600)
            else:
                print("\a", end="", flush=True)
        except Exception:
            print("\a", end="", flush=True)

    def _post_webhook(self, iso_ts: str, conf: float, count: int) -> None:
        try:
            import requests

            payload = {"content": f":rotating_light: Weapon detected at {iso_ts} (conf {conf}, {count} object(s))"}
            requests.post(self.webhook_url, json=payload, timeout=5)
        except Exception as exc:  # never let notification failure break the loop
            print(f"[warn] webhook failed: {exc}")
