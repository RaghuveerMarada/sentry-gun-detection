"""YOLO-based weapon/person detector.

Wraps an Ultralytics YOLO model and exposes a clean, name-based detection API.
The original hackathon code decided "class 1 = person, everything else = gun",
which silently mislabels anything the model wasn't expecting. Here we resolve
labels from ``model.names`` and match them against configurable keyword lists,
so the same code works whether your weights have classes ``[gun, person]`` or a
full COCO taxonomy.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Detection:
    label: str
    confidence: float
    xyxy: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    track_id: int | None
    is_gun: bool
    is_person: bool


class Detector:
    def __init__(self, cfg: dict):
        # Imported lazily so the rest of the project (config, alerts, tests)
        # can be used without a heavy torch/ultralytics install present.
        from ultralytics import YOLO

        self.cfg = cfg
        self.model = YOLO(cfg["model"])
        self.imgsz = int(cfg.get("imgsz", 640))
        self.conf = float(cfg.get("conf", 0.35))
        self.iou = float(cfg.get("iou", 0.5))
        self.device = cfg.get("device") or None
        self.track = bool(cfg.get("track", True))

        self.names = self._resolve_names()
        self.gun_keywords = [k.lower() for k in cfg.get("gun_classes", ["gun", "weapon", "pistol", "rifle", "handgun"])]
        self.person_keywords = [k.lower() for k in cfg.get("person_classes", ["person"])]

    def _resolve_names(self) -> dict[int, str]:
        names = getattr(self.model, "names", {}) or {}
        if isinstance(names, (list, tuple)):
            return {i: n for i, n in enumerate(names)}
        return dict(names)

    def _classify(self, label: str) -> tuple[bool, bool]:
        low = label.lower()
        is_gun = any(k in low for k in self.gun_keywords)
        is_person = any(k in low for k in self.person_keywords)
        return is_gun, is_person

    def detect(self, frame) -> list[Detection]:
        common = dict(imgsz=self.imgsz, conf=self.conf, iou=self.iou, verbose=False)
        if self.device:
            common["device"] = self.device

        if self.track:
            # persist=True keeps track IDs stable across frames (ByteTrack).
            results = self.model.track(frame, persist=True, **common)
        else:
            results = self.model.predict(frame, **common)

        detections: list[Detection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                cls_id = int(box.cls[0])
                label = self.names.get(cls_id, str(cls_id))
                conf = float(box.conf[0])
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                track_id = int(box.id[0]) if getattr(box, "id", None) is not None else None
                is_gun, is_person = self._classify(label)
                detections.append(
                    Detection(label, conf, (x1, y1, x2, y2), track_id, is_gun, is_person)
                )
        return detections
