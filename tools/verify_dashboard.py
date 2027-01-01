"""Exercise the offline dashboard controls in headless Chrome."""
from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "dashboard" / "mall_replay.html"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def main() -> None:
    check = ROOT / "dashboard" / "_interaction_check.html"
    script = """<script>
setTimeout(() => {
  const slider = document.getElementById('timeline');
  slider.value = '199';
  slider.dispatchEvent(new Event('input', {bubbles: true}));
  document.querySelectorAll('#zone-tabs button')[0].click();
  const chart = document.getElementById('chart-metric');
  chart.value = 'mean_speed_mps';
  chart.dispatchEvent(new Event('change', {bubbles: true}));
  const first =
    document.getElementById('frame-label').textContent + '|' +
    document.querySelector('#zone-tabs button.active').textContent + '|' +
    document.getElementById('limit-legend').textContent;
  document.getElementById('next-event').click();
  const eventGrade = document.getElementById('grade-value').textContent;
  document.querySelectorAll('#grade-heatmap rect.heatmap-cell')[156].dispatchEvent(new Event('click'));
  document.body.setAttribute('data-interaction-test', first + '|' + eventGrade + '|' +
    document.getElementById('frame-label').textContent + '|' +
    document.querySelector('#zone-tabs button.active').textContent);
}, 100);
</script>"""
    check.write_text(SOURCE.read_text(encoding="utf-8").replace("</body>", script + "</body>"),
                     encoding="utf-8")
    try:
        with tempfile.TemporaryDirectory(prefix="dashboard-chrome-", dir=ROOT / "outputs") as profile:
            result = subprocess.run([
                str(CHROME), "--headless=new", "--no-sandbox", "--disable-gpu",
                "--virtual-time-budget=3000", f"--user-data-dir={profile}",
                "--dump-dom", check.resolve().as_uri()],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30)
        dom = result.stdout.decode("utf-8", errors="replace")
        expected = 'data-interaction-test="프레임 1000 / 1200|A'
        if (expected not in dom or "기준 분포 p20" not in dom or
                "프레임 811 / 1200|C" not in dom or
                not any(f"|{grade} ·" in dom for grade in ("2", "3")) or
                dom.count('class="feature-compare-card"') != 9 or
                'class="top-nav"' not in dom or 'class="sidebar"' in dom or
                'class="chart-smooth"' not in dom or
                'id="session-data"' not in dom or
                'class="photo-zone-line"' not in dom or
                'class="map-cell"' not in dom or
                'class="trust-note' not in dom):
            raise RuntimeError("Dashboard controls did not update the rendered DOM")
        print("Dashboard controls OK: slider, zone, metric, next 2+, heatmap cell")
    finally:
        check.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
