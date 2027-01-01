"""Deterministic synthetic tracks; never generates risk labels."""
from __future__ import annotations

import csv
import math
from pathlib import Path

from .features import run_tracks


def make_demo(site_path: str | Path, output_dir: str | Path) -> dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tracks = out / "virtual_tracks.csv"
    with tracks.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["time_s", "track_id", "u_px", "v_px", "confidence"])
        for t in range(101):
            count = 0
            for i in range(32):
                # People move through A-B-C, with a temporary slow B cohort.
                y = -3.2 - i * 0.35 + (0.19 + 0.012 * (i % 3)) * t
                if 4.0 <= y < 8.0 and 35 <= t <= 75:
                    y = 4.0 + (y - 4.0) * 0.38
                if not 0 <= y < 12:
                    continue
                width = 1.6 if 4 <= y < 8 else (3.0 if y < 4 else 2.5)
                x = (math.sin(i * 2.4) * 0.42) * width
                writer.writerow([t, f"p{i}", 200 + x*100, 1200 - y*100, 0.98])
                count += 1
            # A small opposing flow appears after 40s.
            if 40 <= t <= 80:
                for i in range(4):
                    y = 9.0 - (t - 40) * (0.09 + i*0.005)
                    if 0 <= y < 12:
                        width = 1.6 if 4 <= y < 8 else (3.0 if y < 4 else 2.5)
                        x = (i - 1.5) * min(0.26, width / 5)
                        writer.writerow([t, f"r{i}", 200 + x*100, 1200 - y*100, 0.96])
                        count += 1
            if count == 0:
                writer.writerow([t, "", "", "", ""])
    features = out / "virtual_features.jsonl"
    rows = run_tracks(tracks, site_path, features, rho_high=3.0,
                      session_id="SYNTHETIC_DEMO", date="2099-01-01")
    return {"tracks": str(tracks), "features": str(features), "windows": len(rows),
            "status": "synthetic_features_only_no_risk_grade"}

