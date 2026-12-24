"""Draws bench/results.json as docs/assets/bench.svg, in blood."""

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "results.json").read_text())
MS = {(r["task"], r["program"]): r["median_ms"] for r in DATA["rows"]}
N = DATA["photos"]
RED, GRAY = "#f01c28", "#8f8a8a"
NAME = {"slash": "SLASH", "slash onnx": "SLASH, ONNX", "sahi": "SAHI", "sahi onnx": "SAHI, ONNX", "sahi pytorch": "SAHI, PyTorch"}
CPU, GPU, TOOL = ("slash onnx", "sahi onnx", "sahi pytorch"), ("slash onnx", "sahi pytorch"), ("slash", "sahi")


def total(task, programs):
    return [(p, MS[task, p]) for p in programs]


def further(device, programs):
    """What one more photo costs once the model is loaded."""
    return [(p, (MS[f"yolo {device} {N}", p] - MS[f"yolo {device} 1", p]) / (N - 1)) for p in programs]


PANELS = [
    ("1 photo, CPU", total("yolo cpu 1", CPU)),
    ("1 photo, GPU", total("yolo cuda 1", GPU)),
    (f"{N} photos, CPU", total(f"yolo cpu {N}", CPU)),
    (f"{N} photos, GPU", total(f"yolo cuda {N}", GPU)),
    ("Each further photo, CPU", further("cpu", CPU)),
    ("Each further photo, GPU", further("cuda", GPU)),
    ("COCO slicing", total("coco slice", TOOL)),
    ("COCO evaluation", total("coco evaluate", TOOL)),
]


def text(ms):
    return f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:.0f} ms"


def main():
    rng = random.Random(3)
    width, col, bar, step = 1000, 480, 16, 25
    body, y = [], 120
    for i in range(0, len(PANELS), 2):
        for k, (title, rows) in enumerate(PANELS[i : i + 2]):
            x0 = 24 + k * col
            top = max(v for _, v in rows)
            body.append(f'<text x="{x0}" y="{y}" font-size="17" font-weight="700" fill="#ffdada">{title}</text>')
            for j, (program, v) in enumerate(rows):
                by, w = y + 14 + j * step, max(v / top * 235, 3)
                body.append(f'<text x="{x0}" y="{by + 13}" font-size="14" fill="#d8b9b9">{NAME[program]}</text>')
                body.append(f'<path d="M{x0 + 122} {by}h{w - 3:.1f}q3 0 3 3v{bar - 6}q0 3 -3 3h-{w - 3:.1f}z" fill="{RED if program.startswith('slash') else GRAY}"/>')
                body.append(f'<text x="{x0 + 130 + w:.1f}" y="{by + 13}" font-size="14" font-weight="700" fill="#ffffff">{text(v)}</text>')
        y += 24 + max(len(r) for _, r in PANELS[i : i + 2]) * step + 30
    drips = "".join(
        f'<path d="M{x - 6} 0q4 2 5 {h * 0.6:.0f}q-3 {h * 0.2:.0f} -3 {h * 0.3:.0f}a4 4 0 0 0 8 0q0 -{h * 0.1:.0f} -3 -{h * 0.3:.0f}q1 -{h * 0.6 - 2:.0f} 5 -{h * 0.6:.0f}z"/>'
        for x in range(30, 990, 38) for h in [rng.randint(12, 34)]
    )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {y + 10}" font-family="Verdana, Geneva, sans-serif" role="img" aria-label="Times of SLASH and SAHI, shorter is better">
<rect width="{width}" height="{y + 10}" rx="14" fill="#160204"/>
<g fill="#b00012"><rect width="{width}" height="8" rx="4"/>{drips}</g>
<text x="24" y="70" font-size="24" font-weight="700" fill="#ff5a5a">SLASH against SAHI</text>
<text x="24" y="92" font-size="14" fill="#d8b9b9">yolo11n on 256 pixel slices. Shorter is better, each group has its own scale. Median of {DATA["repeat"]} runs.</text>
{chr(10).join(body)}
<text x="24" y="{y - 6}" font-size="13" fill="#d8b9b9">Times are whole commands with startup, "each further photo" is what one more costs with the model loaded.</text>
</svg>
"""
    (ROOT.parent / "docs" / "assets" / "bench.svg").write_text(svg)


if __name__ == "__main__":
    main()
