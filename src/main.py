"""Sentry — real-time weapon detection with a real alert pipeline.

Usage:
    python -m src.main                          # use config.yaml (webcam)
    python -m src.main --source video.mp4       # run on a file
    python -m src.main --source rtsp://cam/live  # run on an IP/CCTV camera
    python -m src.main --model models/best.pt --conf 0.4 --no-window
"""

from __future__ import annotations

import argparse
import time

import cv2

from .alerts import AlertManager
from .config import load_config
from .detector import Detector
from .draw import draw_detections, draw_hud


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-time weapon detection")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--source", help="webcam index, video file, or rtsp:// url")
    p.add_argument("--model", help="path to YOLO weights (.pt)")
    p.add_argument("--conf", type=float, help="detection confidence threshold")
    p.add_argument("--device", help='"", "cpu", "cuda:0", or "mps"')
    p.add_argument("--no-window", action="store_true", help="run headless (no display window)")
    p.add_argument("--vid-stride", type=int, help="run detection every N frames")
    return p.parse_args()


def resolve_source(value):
    if value is None:
        return 0
    s = str(value)
    return int(s) if s.isdigit() else s


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.source is not None:
        cfg["source"] = args.source
    if args.model:
        cfg["model"] = args.model
    if args.conf is not None:
        cfg["conf"] = args.conf
    if args.device is not None:
        cfg["device"] = args.device
    if args.vid_stride is not None:
        cfg["vid_stride"] = args.vid_stride
    if args.no_window:
        cfg["display"]["show_window"] = False

    detector = Detector(cfg)
    alerts = AlertManager(cfg)
    stride = max(1, int(cfg.get("vid_stride", 1)))

    source = resolve_source(cfg["source"])
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {source!r}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0
    alerts.set_fps(src_fps if src_fps > 1 else 15.0)

    writer = None
    show = cfg["display"]["show_window"]
    frame_idx = 0
    last_time = time.time()
    fps_ema = 0.0
    detections: list = []

    print("[info] running — press q or ESC in the window to quit (Ctrl-C if headless)")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % stride == 0:
                detections = detector.detect(frame)
            frame_idx += 1

            guns = [d for d in detections if d.is_gun]
            now = time.time()
            firing = alerts.update(guns, frame, now)

            # timing / smoothed FPS
            dt = now - last_time
            last_time = now
            inst = 1.0 / dt if dt > 0 else 0.0
            fps_ema = inst if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst

            annotated = frame.copy()
            draw_detections(annotated, detections)
            draw_hud(annotated, fps_ema, weapon_active=bool(guns), alerting=firing)

            if cfg.get("record_output"):
                if writer is None:
                    h, w = annotated.shape[:2]
                    writer = cv2.VideoWriter(
                        cfg["output_video"], cv2.VideoWriter_fourcc(*"XVID"),
                        max(1.0, fps_ema), (w, h),
                    )
                writer.write(annotated)

            if show:
                cv2.imshow("Sentry — Weapon Detection", annotated)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
    except KeyboardInterrupt:
        print("\n[info] stopped")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
