"""Frame annotation helpers (all colors are BGR, as OpenCV expects)."""

import cv2

GREEN = (0, 255, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
WHITE = (255, 255, 255)


def _color(det):
    if det.is_gun:
        return RED
    if det.is_person:
        return GREEN
    return YELLOW


def draw_detections(frame, detections) -> None:
    for det in detections:
        x1, y1, x2, y2 = det.xyxy
        color = _color(det)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        tag = f"{det.label} {det.confidence:.2f}"
        if det.track_id is not None:
            tag = f"#{det.track_id} {tag}"
        cv2.putText(frame, tag, (x1, max(0, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def draw_hud(frame, fps: float, weapon_active: bool, alerting: bool) -> None:
    h, w = frame.shape[:2]
    cv2.putText(frame, f"{fps:4.1f} FPS", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
    if weapon_active:
        cv2.putText(frame, "WEAPON DETECTED", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, RED, 3)
    if alerting:
        # full-frame red border flash while an alert is active
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), RED, 12)
