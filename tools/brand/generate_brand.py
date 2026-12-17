"""Generate the NeuralBridge brand images for Home Assistant and HACS.

The artwork is original: a through-arch bridge whose deck links two network
nodes, with synapse nodes where the hangers meet the arch and a ringed hub at
the crown. Everything is drawn with Pillow primitives; the only external asset is
the font for the logo wordmark, Pillow's bundled public-domain (CC0) Aileron.
Regenerate after any change and commit the PNGs.

Usage (from the repository root)::

    uv run python tools/brand/generate_brand.py

Writes ``custom_components/neuralbridge/brand/`` (icon, logo and their dark and
@2x variants). Home Assistant's brand rules: transparent background, trimmed,
icons square (256 and 512 px), logos landscape with the shortest side 128-256 px
(512 px for @2x).
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).resolve().parents[2] / "custom_components" / "neuralbridge" / "brand"

# Drawing happens at this multiple of the output size, then is downsampled for
# smooth anti-aliased edges.
_SUPERSAMPLE = 4

RGB = tuple[int, int, int]


@dataclass(frozen=True)
class Palette:
    """Colours for one theme variant."""

    start: RGB  # left end of the arch gradient
    end: RGB  # right end of the arch gradient
    deck: RGB  # deck and hangers
    text: RGB


# For light backgrounds: deeper, saturated colours.
LIGHT = Palette(
    start=(0, 150, 170),
    end=(98, 70, 214),
    deck=(38, 50, 72),
    text=(38, 50, 72),
)

# For dark backgrounds: brighter colours, light deck and text.
DARK = Palette(
    start=(40, 214, 226),
    end=(160, 138, 255),
    deck=(226, 232, 242),
    text=(236, 240, 247),
)


def _gradient(size: int, start: RGB, end: RGB) -> Image.Image:
    """Return a square RGBA image with a left-to-right colour gradient."""
    row = Image.new("RGBA", (size, 1))
    for x in range(size):
        t = x / (size - 1)
        row.putpixel(
            (x, 0),
            (
                round(start[0] + (end[0] - start[0]) * t),
                round(start[1] + (end[1] - start[1]) * t),
                round(start[2] + (end[2] - start[2]) * t),
                255,
            ),
        )
    return row.resize((size, size))


def _arc_points(
    cx: float, base: float, half_span: float, height: float, steps: int = 240
) -> list[tuple[float, float]]:
    """Points on a half-ellipse from (cx - half_span, base) to (cx + half_span, base)."""
    pts = []
    for i in range(steps + 1):
        theta = math.pi * (1 - i / steps)
        pts.append((cx + half_span * math.cos(theta), base - height * math.sin(theta)))
    return pts


def _stroke_polygon(points: list[tuple[float, float]], width: float) -> list[tuple[float, float]]:
    """Outline of a constant-width stroke along ``points`` (smoother than a polyline)."""
    outer, inner = [], []
    for i, (x, y) in enumerate(points):
        x0, y0 = points[max(i - 1, 0)]
        x1, y1 = points[min(i + 1, len(points) - 1)]
        dx, dy = x1 - x0, y1 - y0
        norm = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / norm * width / 2, dx / norm * width / 2
        outer.append((x + nx, y + ny))
        inner.append((x - nx, y - ny))
    return outer + inner[::-1]


def _circle(draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float, fill: object) -> None:
    """Fill a circle (replaces pixels, so a transparent fill punches a hole)."""
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=fill)  # type: ignore[arg-type]


def _mix(a: RGB, b: RGB, t: float) -> RGB:
    """Linear blend of two colours (``t`` = 0 gives ``a``, 1 gives ``b``)."""
    return (
        round(a[0] + (b[0] - a[0]) * t),
        round(a[1] + (b[1] - a[1]) * t),
        round(a[2] + (b[2] - a[2]) * t),
    )


def _gradient_stroke(
    s: int, points: list[tuple[float, float]], width: float, pal: Palette
) -> Image.Image:
    """A layer holding a gradient-filled stroke along ``points``."""
    mask = Image.new("L", (s, s), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.polygon(_stroke_polygon(points, width), fill=255)
    for x, y in (points[0], points[-1]):  # round caps
        _circle(mdraw, x, y, width / 2, 255)
    layer = _gradient(s, pal.start, pal.end)
    layer.putalpha(mask)
    return layer


def draw_mark(size: int, pal: Palette) -> Image.Image:
    """Draw the square bridge mark at ``size`` pixels (transparent background).

    A through-arch bridge: the arch springs from below the deck, rises through it
    to a ringed hub at the crown, and the deck runs between two bank nodes.
    """
    s = size * _SUPERSAMPLE
    cx, spring_y, deck_y = 0.5 * s, 0.78 * s, 0.58 * s
    half_span, rise = 0.32 * s, 0.62 * s
    arch = _arc_points(cx, spring_y, half_span, rise)
    crown = arch[len(arch) // 2]
    deck_l, deck_r = (0.075 * s, deck_y), (0.925 * s, deck_y)

    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    # Hangers: verticals from the arch down to the deck.
    hanger_tops = [arch[round(f * (len(arch) - 1))] for f in (0.3, 0.7)]
    for x, y in hanger_tops:
        draw.line([(x, y), (x, deck_y)], fill=pal.deck, width=round(0.03 * s))
    draw.line([deck_l, deck_r], fill=pal.deck, width=round(0.06 * s))

    img.alpha_composite(_gradient_stroke(s, arch, 0.08 * s, pal))
    draw = ImageDraw.Draw(img)

    # Network nodes: the two banks, small synapses where the hangers meet the
    # arch, and a ringed hub at the crown.
    node_r = 0.07 * s
    _circle(draw, *deck_l, node_r, pal.start)
    _circle(draw, *deck_r, node_r, pal.end)
    for x, y in hanger_tops:
        _circle(draw, x, y, 0.048 * s, _mix(pal.start, pal.end, x / s))
    hub_r = 0.11 * s
    _circle(draw, *crown, hub_r, _mix(pal.start, pal.end, 0.5))
    _circle(draw, *crown, hub_r * 0.45, (0, 0, 0, 0))  # punched-out core

    return img.resize((size, size), Image.Resampling.LANCZOS)


def _trim(img: Image.Image, pad: int) -> Image.Image:
    """Crop to the visible content plus ``pad`` transparent pixels on each side."""
    bbox = img.getchannel("A").getbbox()
    if bbox is None:
        return img
    left, top, right, bottom = bbox
    return img.crop(
        (
            max(left - pad, 0),
            max(top - pad, 0),
            min(right + pad, img.width),
            min(bottom + pad, img.height),
        )
    )


def make_icon(size: int, pal: Palette) -> Image.Image:
    """Square icon: the mark trimmed and re-centred to fill ``size`` with a small margin."""
    big = draw_mark(size * 2, pal)
    content = _trim(big, 0)
    margin = round(size * 0.04)
    inner = size - 2 * margin
    scale = inner / max(content.size)
    w, h = (max(1, round(d * scale)) for d in content.size)
    content = content.resize((w, h), Image.Resampling.LANCZOS)
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(content, ((size - w) // 2, (size - h) // 2), content)
    return out


def make_logo(height: int, pal: Palette) -> Image.Image:
    """Landscape logo: the mark followed by the "NeuralBridge" wordmark."""
    s = _SUPERSAMPLE
    mark = _trim(draw_mark(height * 2 * s, pal), 0)
    mark_h = height * s
    mark = mark.resize((round(mark.width * mark_h / mark.height), mark_h), Image.Resampling.LANCZOS)

    font = ImageFont.load_default(size=round(height * 0.62 * s))
    words = (("Neural", pal.text), ("Bridge", pal.end))
    stroke = max(1, round(height * 0.018 * s))  # gives the regular face some weight
    gap = round(height * 0.28 * s)
    widths = [math.ceil(font.getlength(w)) + 2 * stroke for w, _ in words]
    canvas_w = mark.width + gap + sum(widths)
    canvas = Image.new("RGBA", (canvas_w, mark_h), (0, 0, 0, 0))
    canvas.paste(mark, (0, 0), mark)

    draw = ImageDraw.Draw(canvas)
    x = mark.width + gap
    y = mark_h * 0.53
    for (word, colour), w in zip(words, widths, strict=True):
        draw.text(
            (x + stroke, y),
            word,
            font=font,
            fill=colour,
            anchor="lm",
            stroke_width=stroke,
            stroke_fill=colour,
        )
        x += w
    canvas = _trim(canvas, 0)
    out_h = height
    out_w = 2 * round(canvas.width * out_h / canvas.height / 2)  # even, so @1x is exactly half
    return canvas.resize((out_w, out_h), Image.Resampling.LANCZOS)


def _save(img: Image.Image, name: str) -> None:
    """Save as an optimised palette PNG (keeps alpha, much smaller than RGBA)."""
    path = OUT_DIR / name
    quant = img.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    quant.save(path, optimize=True)
    rel = path.relative_to(OUT_DIR.parents[2])
    sys.stdout.write(f"{rel}: {img.width}x{img.height}, {path.stat().st_size} B\n")


def main() -> None:
    """Render every brand file."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for prefix, pal in (("", LIGHT), ("dark_", DARK)):
        _save(make_icon(256, pal), f"{prefix}icon.png")
        _save(make_icon(512, pal), f"{prefix}icon@2x.png")
        logo_2x = make_logo(256, pal)
        _save(
            logo_2x.resize((logo_2x.width // 2, 128), Image.Resampling.LANCZOS), f"{prefix}logo.png"
        )
        _save(logo_2x, f"{prefix}logo@2x.png")


if __name__ == "__main__":
    main()
