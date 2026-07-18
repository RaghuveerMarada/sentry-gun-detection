"""Optional browser dashboard — an MJPEG stream with live annotations.

This makes the project demoable from any device on the network (phone, laptop)
instead of only a local OpenCV window — much nicer for a hackathon demo or a
real monitoring station. Requires Flask (`pip install flask`).

    python -m src.web            # then open http://localhost:8000
"""

from __future__ import annotations

import time

import cv2

from .alerts import AlertManager
from .config import load_config
from .detector import Detector
from .draw import draw_detections, draw_hud


def frames(cfg):
    detector = Detector(cfg)
    alerts = AlertManager(cfg)
    src = cfg["source"]
    src = int(src) if str(src).isdigit() else src
    cap = cv2.VideoCapture(src)
    last = time.time()
    fps = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dets = detector.detect(frame)
        guns = [d for d in dets if d.is_gun]
        now = time.time()
        firing = alerts.update(guns, frame, now)
        dt = now - last
        last = now
        fps = (1.0 / dt) if dt > 0 else fps
        draw_detections(frame, dets)
        draw_hud(frame, fps, bool(guns), firing)
        ok, buf = cv2.imencode(".jpg", frame)
        if ok:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")


def create_app():
    from flask import Flask, Response

    cfg = load_config()
    app = Flask(__name__)

    @app.route("/")
    def index():
        return (
            "<html><body style='margin:0;background:#111;text-align:center'>"
            "<h2 style='color:#eee;font-family:sans-serif'>Sentry — Live Weapon Detection</h2>"
            "<img src='/stream' style='max-width:100%'></body></html>"
        )

    @app.route("/stream")
    def stream():
        return Response(frames(cfg), mimetype="multipart/x-mixed-replace; boundary=frame")

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=8000, threaded=True)
