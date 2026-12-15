"""Draw case 22 from its exact assignment. Requires Pillow and DejaVu fonts."""

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from adrs.credits import Model, certificates  # noqa: E402

PAPER = "#f7f5ee"
INK = "#232321"
MUTE = "#57574f"
HAIR = "#c9c7be"
BLUE = "#0072b2"
LIGHT = "#c3dce4"
GOLD = "#e69f00"
SCALE = 2


def draw(font_dir, output):
    i, case, groups, prices, t, _ = next(c for c in certificates() if c[0] == 22)
    items = [Model(*values) for values in case["models"]]
    weights = [m.model_size + m.load / t for m in items]
    credits = prices["values"]
    bound = prices["bound"]
    n = len(groups)
    image = Image.new("RGB", (1440 * SCALE, 930 * SCALE), PAPER)
    ctx = ImageDraw.Draw(image)

    def box(x, y, w, h, color):
        ctx.rectangle([round(z * SCALE) for z in (x, y, x + w, y + h)], fill=color)

    def label(x, y, s, size, color=INK, face="Sans", anchor="lm"):
        font = ImageFont.truetype(str(font_dir / f"DejaVu{face}.ttf"), size * SCALE)
        ctx.text((x * SCALE, y * SCALE), str(s), font=font, fill=color, anchor=anchor)

    label(65, 68, f"PRISM    /    CASE {i}", 31, MUTE, "Sans-Bold")
    label(1375, 68, f"Pressure  {t}", 34, MUTE, "Sans", "rm")
    label(62, 168, "One pair fits exactly.", 78, INK, "Serif")
    left, right = 178, 956
    width = right - left
    label(65, 280, "GPU", 32, MUTE, "Sans-Bold")
    label(left, 280, "Models by effective size", 37, MUTE)
    label(right, 280, "80", 36, INK, "Sans-Bold", "mm")
    label(1105, 280, "Total", 36, MUTE, "Sans-Bold", "mm")
    label(1300, 280, "Credits", 36, MUTE, "Sans-Bold", "mm")
    box(right, 316, 3, 437, INK)
    for b, group in enumerate(groups):
        y = 365 + b * 86
        total = sum(credits[j] for j in group)
        full = sum(weights[j] for j in group) == 80
        label(106, y, b, 44, INK, "Sans", "mm")
        start = left
        box(left, y - 30, width, 60, "#e6e3d9")
        for k, j in enumerate(group):
            length = float(weights[j]) * width / 80
            fill = [BLUE, LIGHT, INK][k]
            if full and k == 1:
                fill = GOLD
            box(start, y - 30, length, 60, fill)
            if k:
                box(start - 2, y - 30, 4, 60, PAPER)
            label(start + length / 2, y, j, 38, PAPER if k != 1 else INK, "Sans-Bold", "mm")
            start += length
        used = sum(weights[j] for j in group)
        label(1105, y, f"{float(used):.3f}", 39, INK, "Sans-Bold" if full else "Sans", "mm")
        if full:
            box(right - 2, y - 36, 7, 72, INK)
            box(1264, y - 31, 72, 62, GOLD)
        label(1300, y, total, 44, INK, "Sans-Bold" if full else "Sans", "mm")
    box(65, 790, 1310, 2, HAIR)
    label(65, 857, "Credits needed", 36, MUTE)
    label(375, 856, sum(credits), 48, INK, "Sans-Bold")
    label(
        1375, 856, f"A better placement allows  {n} × {bound} = {n * bound}", 39, INK, "Sans", "rm"
    )
    image.resize((1440, 930), Image.Resampling.LANCZOS).save(output, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "font_dir", type=Path, help="directory containing DejaVuSans.ttf and its family"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "docs/case-22.png")
    args = parser.parse_args()
    draw(args.font_dir, args.output)
