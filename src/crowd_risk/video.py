"""Optional detector + persistent tracker backend for a fixed-camera video."""
from __future__ import annotations

import csv
from pathlib import Path

from .geometry import load_site


def video_to_tracks(video_path: str | Path, site_path: str | Path, weights: str | Path,
                    output: str | Path, every_s: float = 0.5,
                    tracker: str = "bytetrack.yaml", confidence: float = 0.25,
                    person_class_id: int = 0) -> dict:
    try:
        import cv2
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install pip install -e '.[video]' to process video") from exc
    site = load_site(site_path)
    if not site.mapping_verified or not site.geometry_verified:
        raise ValueError("Verified metric camera mapping and zone geometry required")
    video_path, weights = Path(video_path), Path(weights)
    if not video_path.is_file() or not weights.is_file():
        raise FileNotFoundError("Video and local person-detector weights must exist")
    if every_s <= 0 or not 0 <= confidence <= 1:
        raise ValueError("Invalid sampling interval or confidence")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        cap.release()
        raise ValueError("Video FPS unavailable; convert video with a valid FPS first")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    expected = site.mapping.get("image_size_px")
    if expected and expected != [width, height]:
        cap.release()
        raise ValueError(f"Video resolution {width}x{height} differs from calibrated {expected}")
    detector = YOLO(str(weights))
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame_index, emitted, tracked = 0, 0, 0
    next_emit = 0.0
    try:
        with out.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["time_s", "track_id", "u_px", "v_px", "confidence"])
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t = frame_index / fps
                # Track every frame; sample only the emitted observations.
                result = detector.track(frame, persist=True, tracker=tracker,
                                        classes=[person_class_id], conf=confidence, verbose=False)[0]
                if t + 1e-6 >= next_emit:
                    emitted += 1
                    count = 0
                    boxes = result.boxes
                    if boxes is not None and len(boxes) and boxes.id is None:
                        raise RuntimeError(f"Tracker has detections without IDs at {t:.3f}s; no zero-count substitution")
                    if boxes is not None and boxes.id is not None:
                        for xyxy, ident, conf in zip(boxes.xyxy.cpu().tolist(),
                                                     boxes.id.cpu().tolist(),
                                                     boxes.conf.cpu().tolist()):
                            x1, y1, x2, y2 = xyxy
                            writer.writerow([round(t, 4), int(ident), (x1+x2)/2, y2, conf])
                            tracked += 1
                            count += 1
                    if count == 0:
                        writer.writerow([round(t, 4), "", "", "", ""])
                    next_emit += every_s
                frame_index += 1
    finally:
        cap.release()
    return {"video": str(video_path), "frames_seen": frame_index,
            "sampled_frames": emitted, "track_observations": tracked,
            "status": "requires_manual_step1_validation"}

