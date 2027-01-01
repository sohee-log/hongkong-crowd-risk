"""Optional CSRNet counting branch. Its output cannot supply motion features."""
from __future__ import annotations

import json
from pathlib import Path

from .geometry import Site, load_site


def project_density_cells(density: list[list[float]], width_px: int, height_px: int,
                          site: Site) -> dict:
    """Assign each density-cell mass to a ground zone without changing its mass."""
    h = len(density)
    w = len(density[0]) if h else 0
    if not h or not w or any(len(row) != w for row in density):
        raise ValueError("Density map must be a nonempty rectangle")
    zone_counts = {z.zone_id: 0.0 for z in site.zones}
    raw_total = 0.0
    unassigned = 0.0
    for iy, line in enumerate(density):
        v = (iy + 0.5) * height_px / h
        for ix, mass in enumerate(line):
            u = (ix + 0.5) * width_px / w
            value = float(mass)
            raw_total += value
            zone = site.zone_at(*site.to_ground(u, v))
            if zone is None:
                unassigned += value
            else:
                zone_counts[zone.zone_id] += value
    assert abs(raw_total - (unassigned + sum(zone_counts.values()))) < 1e-5 * max(1, abs(raw_total))
    return {"raw_total_count": raw_total, "unassigned_count": unassigned,
            "zone_counts": zone_counts,
            "zone_densities_m2": {z.zone_id: zone_counts[z.zone_id] / z.area_m2 for z in site.zones}}


def _model():
    import torch
    from torch import nn

    def layers(sequence, channels=3, dilation=1):
        result = []
        for value in sequence:
            if value == "M":
                result.append(nn.MaxPool2d(2, 2))
            else:
                result += [nn.Conv2d(channels, value, 3, padding=dilation,
                                     dilation=dilation), nn.ReLU(inplace=True)]
                channels = value
        return nn.Sequential(*result)

    class CSRNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.frontend = layers([64,64,"M",128,128,"M",256,256,256,"M",512,512,512])
            self.backend = layers([512,512,512,256,128,64], 512, dilation=2)
            self.output_layer = nn.Conv2d(64, 1, 1)

        def forward(self, x):
            return self.output_layer(self.backend(self.frontend(x)))

    return CSRNet()


def compare_video(video_path: str | Path, site_path: str | Path, weights: str | Path,
                  output: str | Path, every_s: float = 5.0, long_side: int = 512) -> dict:
    try:
        import cv2
        import numpy as np
        import torch
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Install pip install -e '.[csrnet]' first") from exc
    site = load_site(site_path)
    if not site.mapping_verified or not site.geometry_verified:
        raise ValueError("Verified metric geometry and mapping required")
    if every_s <= 0 or long_side < 64:
        raise ValueError("Invalid sampling interval or input size")
    weights = Path(weights)
    if not weights.is_file():
        raise FileNotFoundError(weights)
    model = _model()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        cap.release()
        raise ValueError("Video FPS unavailable")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    expected = site.mapping.get("image_size_px")
    if expected and expected != [width, height]:
        cap.release()
        raise ValueError("Video resolution differs from calibrated image size")
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames, emitted, next_emit = 0, 0, 0.0
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    try:
        with out.open("w", encoding="utf-8") as fh:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t = frames / fps
                if t + 1e-6 >= next_emit:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    size = (max(8, round(width * long_side / max(width, height))),
                            max(8, round(height * long_side / max(width, height))))
                    image = Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR)
                    tensor = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float()/255
                    with torch.inference_mode():
                        density = model(((tensor - mean)/std).unsqueeze(0))[0, 0].numpy()
                    report = project_density_cells(density.tolist(), width, height, site)
                    report.update(time_s=round(t, 4), site_id=site.site_id,
                                  status="research_count_comparison_only")
                    fh.write(json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n")
                    emitted += 1
                    next_emit += every_s
                frames += 1
    finally:
        cap.release()
    return {"out": str(out), "sampled_frames": emitted,
            "status": "csrnet_count_comparison_only"}
