"""Render reports/figures/architecture.mmd (the Mermaid source in report.md §2) to reports/figures/architecture.png.

    python scripts/render_mermaid.py [--browser "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"]

No Node needed: a local HTML page loads mermaid.js (v11, jsDelivr CDN) and a headless Chromium browser (Edge or Chrome)
screenshots it; Pillow trims the white margin. The diagram text stays on this machine (no online renderer).
"""
import argparse
import html
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageChops

CFG = ('{startOnLoad:true,theme:"default",themeVariables:{fontSize:"18px",fontFamily:"Arial, Helvetica, sans-serif"},'
       'flowchart:{htmlLabels:true,useMaxWidth:false,nodeSpacing:40,rankSpacing:45}}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="reports/figures/architecture.mmd")
    ap.add_argument("--out", default="reports/figures/architecture.png")
    ap.add_argument("--browser", default="C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
    a = ap.parse_args()
    src = Path(a.src).read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        page = ('<!DOCTYPE html><html><head><meta charset="utf-8"><style>body{margin:0;background:#fff}'
                '#d{display:inline-block;padding:24px}</style>'
                '<script src="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"></script></head>'
                f'<body><div id="d"><pre class="mermaid">{html.escape(src)}</pre></div>'
                f'<script>mermaid.initialize({CFG});</script></body></html>')
        (tmp / "page.html").write_text(page, encoding="utf-8")
        raw = tmp / "raw.png"
        subprocess.run([a.browser, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                        "--window-size=1400,2800", "--virtual-time-budget=15000", f"--user-data-dir={tmp / 'profile'}",
                        f"--screenshot={raw}", (tmp / "page.html").as_uri()], check=True)
        for _ in range(120):                   # msedge.exe hands off to a child process and may return before the file exists
            if raw.exists() and raw.stat().st_size > 0:
                time.sleep(1)
                break
            time.sleep(0.5)
        else:
            raise SystemExit("no screenshot written")
        im = Image.open(raw).convert("RGB")
        box = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
        if box[3] >= im.size[1]:
            raise SystemExit("diagram reaches the bottom of the page: increase --window-size height")
        pad = 30
        im.crop((max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, im.size[0]),
                 min(box[3] + pad, im.size[1]))).save(a.out, optimize=True)
    print(a.out)


if __name__ == "__main__":
    main()
