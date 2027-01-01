"""Read-only local dashboard for the saved Mall prototype results."""
from __future__ import annotations

import csv
import json
import shutil
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .geometry import load_site


ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "dashboard"
OUTPUT = ROOT / "outputs" / "mall_torchvision_conf01"
FRAMES = ROOT.parent / "원본데이터" / "Mall_Dataset" / "mall_dataset" / "frames"
SITE = ROOT / "configs" / "mall_virtual_alley.json"
FIRST_FRAME = 801
LAST_FRAME = 1200


def _read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _box_iou(a: list[float], b: list[float]) -> float:
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    return overlap / (area_a + area_b - overlap) if area_a + area_b > overlap else 0.0


def _dashboard_payload() -> bytes:
    required = [OUTPUT / "torchvision_tracks.csv", OUTPUT / "torchvision_features.jsonl",
                OUTPUT / "research_grades.jsonl", OUTPUT / "risk_reference.json",
                ROOT / "reports" / "torchvision_evaluation.json", SITE]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing dashboard data: " + ", ".join(missing))
    site = load_site(SITE)
    by_time: dict[int, list[dict]] = defaultdict(list)
    with (OUTPUT / "torchvision_tracks.csv").open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if not row["track_id"]:
                continue
            t = round(float(row["time_s"]))
            u, v = float(row["u_px"]), float(row["v_px"])
            x, y = site.to_ground(u, v)
            zone = site.zone_at(x, y)
            box = [float(row[k]) for k in ("box_x1_px", "box_y1_px", "box_x2_px", "box_y2_px")]
            by_time[t].append({"id": row["track_id"], "u": round(u, 2), "v": round(v, 2),
                               "x": round(x, 3), "y": round(y, 3),
                               "zone": zone.zone_id if zone else None,
                               "box": [round(a, 2) for a in box],
                               "score": round(float(row["confidence"]), 3),
                               "quality": row["tracking_quality"]})
    features = _read_jsonl(OUTPUT / "torchvision_features.jsonl")
    grades = _read_jsonl(OUTPUT / "research_grades.jsonl")
    reference = json.loads((OUTPUT / "risk_reference.json").read_text(encoding="utf-8"))
    evaluation = json.loads((ROOT / "reports" / "torchvision_evaluation.json").read_text(encoding="utf-8"))
    grade_index = {(r["zone_id"], r["window_end_s"]): r for r in grades}
    windows = [{"zone": r["zone_id"], "time": r["window_end_s"],
                "values": r["features"], "quality": r["feature_quality"],
                "quality_reasons": r["missing_or_quality_reasons"],
                "grade": grade_index[(r["zone_id"], r["window_end_s"])]["research_grade"],
                "signals": grade_index[(r["zone_id"], r["window_end_s"])]["signals"],
                "context": grade_index[(r["zone_id"], r["window_end_s"])].get("context", []),
                "rule_checks": grade_index[(r["zone_id"], r["window_end_s"])].get("rule_checks", {}),
                "grade_reasons": grade_index[(r["zone_id"], r["window_end_s"])]["reasons"]}
               for r in features]
    zones = [{"id": z.zone_id, "name": {"A_INLET": "A · 입구", "B_NARROW": "B · 병목",
                                                "C_OUTLET": "C · 출구"}.get(z.zone_id, z.zone_id),
              "width": z.width_m, "length": z.length_m, "area": z.area_m2,
              "slope": z.slope_deg, "bounds": z.bounds} for z in site.zones]
    frames = [{"index": FIRST_FRAME + t, "time": t, "tracks": by_time[t]}
              for t in range(LAST_FRAME - FIRST_FRAME + 1)]
    grade_counts_by_zone = {zone["id"]: {str(grade): sum(w["zone"] == zone["id"] and w["grade"] == grade
                                              for w in windows) for grade in (0, 1, 2, 3)}
                            | {"null": sum(w["zone"] == zone["id"] and w["grade"] is None for w in windows)}
                            for zone in zones}
    opposing_by_zone = {zone["id"]: sum(w["zone"] == zone["id"] and "opposing_flow" in w["signals"]
                                      for w in windows) for zone in zones}
    nearest = [w["values"]["nearest_distance_p10_m"] for w in windows
               if w["values"]["nearest_distance_p10_m"] is not None]
    high_overlap_pairs = sum(_box_iou(a["box"], b["box"]) >= .5
                             for frame in frames for i, a in enumerate(frame["tracks"])
                             for b in frame["tracks"][i+1:])
    assigned = sum(person["zone"] is not None for frame in frames for person in frame["tracks"])
    v_from_y = lambda y: site.mapping["image_size_px"][1] * (1 - y * (1 + site.mapping["perspective_strength"])
                        / (site.mapping["mapped_length_m"] + y * site.mapping["perspective_strength"]))
    photo_zones = {zone["id"]: {"top": round(v_from_y(zone["bounds"][3]), 2),
                                "bottom": round(v_from_y(zone["bounds"][1]), 2)} for zone in zones}
    payload = {"site": site.site_id, "first_frame": FIRST_FRAME, "last_frame": LAST_FRAME,
               "frame_interval_s": 1.0, "image_size": site.mapping["image_size_px"],
               "frame_url_prefix": "/api/frame?index=", "frame_url_suffix": "",
               "zones": zones, "photo_zones": photo_zones, "frames": frames, "windows": windows,
               "reference_limits_by_zone": reference["limits_by_zone"],
               "reference_end_s": reference["reference_end_s"],
               "health": {"count_mae": evaluation["count_mae"],
                          "head_precision_20px": evaluation["head_precision_20px"],
                          "head_recall_20px": evaluation["head_recall_20px"],
                          "grade_counts_by_zone": grade_counts_by_zone,
                          "opposing_signal_by_zone": opposing_by_zone,
                          "near_10cm_share": sum(v < .1 for v in nearest) / len(nearest) if nearest else None,
                          "near_10cm_valid_windows": len(nearest),
                          "high_iou_pairs": high_overlap_pairs,
                          "assigned_detections": assigned},
               "model": "Faster R-CNN MobileNetV3 320 FPN · COCO pretrained",
               "assumptions": ["가상 골목 지형", "가상 원근 매핑", "1초/Frame 가정"],
               "operational_valid": False}
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def export_offline(destination: str | Path = STATIC / "mall_replay.html") -> dict:
    """Embed results and frontend code; keep original photos beside the HTML."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame_dir = destination.parent / "assets" / "frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(_dashboard_payload())
    for index in range(FIRST_FRAME, LAST_FRAME + 1):
        source = FRAMES / f"seq_{index:06d}.jpg"
        target = frame_dir / source.name
        if not source.is_file():
            raise FileNotFoundError(source)
        if not target.is_file() or target.stat().st_size != source.stat().st_size:
            shutil.copy2(source, target)
    data["frame_url_prefix"] = "assets/frames/seq_"
    data["frame_url_suffix"] = ".jpg"
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    css = (STATIC / "styles.css").read_text(encoding="utf-8")
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    serialized = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    page = page.replace('<link rel="stylesheet" href="/styles.css">', f"<style>{css}</style>")
    page = page.replace('href="/api/session"', 'href="../reports/torchvision_summary.json"')
    page = page.replace('분석 데이터 보기 →', '분석 결과 요약 보기 →')
    page = page.replace('<script src="/app.js" defer></script>',
                        f'<script id="session-data" type="application/json">{serialized}</script>\n<script>{js}</script>')
    destination.write_text(page, encoding="utf-8")
    return {"html": str(destination.resolve()), "frames": LAST_FRAME - FIRST_FRAME + 1,
            "photo_dir": str(frame_dir.resolve()), "bytes": destination.stat().st_size}


def serve(port: int = 8765, host: str = "127.0.0.1") -> None:
    if not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535")
    payload = _dashboard_payload()
    assets = {"/": (STATIC / "index.html", "text/html; charset=utf-8"),
              "/styles.css": (STATIC / "styles.css", "text/css; charset=utf-8"),
              "/app.js": (STATIC / "app.js", "text/javascript; charset=utf-8")}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, content: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self) -> None:
            url = urlsplit(self.path)
            if url.path in assets:
                path, content_type = assets[url.path]
                self._send(200, path.read_bytes(), content_type)
            elif url.path == "/api/session":
                self._send(200, payload, "application/json; charset=utf-8")
            elif url.path == "/api/frame":
                raw = parse_qs(url.query).get("index", [""])[0]
                try:
                    index = int(raw)
                except ValueError:
                    index = -1
                if not FIRST_FRAME <= index <= LAST_FRAME:
                    self._send(400, b"Invalid frame index", "text/plain; charset=utf-8")
                    return
                photo = FRAMES / f"seq_{index:06d}.jpg"
                if not photo.is_file():
                    self._send(404, b"Frame not found", "text/plain; charset=utf-8")
                    return
                self._send(200, photo.read_bytes(), "image/jpeg")
            else:
                self._send(404, b"Not found", "text/plain; charset=utf-8")

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Dashboard: http://{host}:{port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
