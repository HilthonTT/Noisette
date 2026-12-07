"""Generate Noisette's logo and README banners as SVG.

    uv run python docs/brand/build.py

The mark is a hazelnut — *noisette* in French, and "a little noise" — drawn as
a pixel mosaic that is still dissolving into noise on its left side, the way an
image looks part of the way through a diffusion model's denoising chain. The
banner's dot field does the same from left to right behind the wordmark.

Everything is seeded, so the output is identical on every run.
"""

import math
import random
from dataclasses import dataclass
from pathlib import Path

OUT = Path(__file__).parent

WORDMARK_FONT = "Inter, 'Segoe UI', 'Helvetica Neue', Helvetica, Arial, sans-serif"
LABEL_FONT = "ui-monospace, SFMono-Regular, 'Cascadia Mono', Consolas, Menlo, monospace"


@dataclass(frozen=True)
class Palette:
    """One colour scheme for the banner and the mark."""

    background: str
    ink: str  # frame, rules, wordmark
    muted: str  # small labels
    dots: str  # the dot field
    band: str  # the tagline band
    band_text: str
    nut: str  # the hazelnut's shell
    nut_dark: str  # its shaded rim
    nut_light: str  # its highlight
    nut_base: str  # the pale base it grew from
    husk: str  # the leafy cap


LIGHT = Palette(
    background="#F7F1E8",
    ink="#1E1915",
    muted="#7A6B5E",
    dots="#E3D7C6",
    band="#1E1915",
    band_text="#F7F1E8",
    nut="#A0612F",
    nut_dark="#6E3F1C",
    nut_light="#D59A62",
    nut_base="#E2C9A0",
    husk="#5E7A3A",
)

DARK = Palette(
    background="#110F0D",
    ink="#F3EBDD",
    muted="#A6978A",
    dots="#2A241F",
    band="#F3EBDD",
    band_text="#110F0D",
    nut="#C27A44",
    nut_dark="#8C5229",
    nut_light="#EDB47C",
    nut_base="#E7CDA3",
    husk="#86A45C",
)


# The hazelnut, as a function from a point in [-1, 1]^2 (y down) to a tone ---


def _rotated(u: float, v: float, cx: float, cy: float, angle: float) -> tuple[float, float]:
    """(u, v) in a frame centred on (cx, cy) and turned by `angle` radians."""
    du, dv = u - cx, v - cy
    c, s = math.cos(angle), math.sin(angle)
    return du * c + dv * s, -du * s + dv * c


def _tone(u: float, v: float) -> str | None:
    """Which part of the hazelnut covers (u, v), if any."""
    # A leaf off the tip, for the one touch of green.
    lu, lv = _rotated(u, v, 0.43, -0.7, -0.6)
    if (lu / 0.36) ** 2 + (lv / 0.15) ** 2 <= 1:
        return "husk"
    # The nut: a round body drawn up into a point, like a drop upside down.
    tip, centre, radius = -0.92, 0.2, 0.7
    in_body = u**2 + (v - centre) ** 2 <= radius**2
    if tip <= v <= centre:
        in_body = in_body or abs(u) <= radius * ((v - tip) / (centre - tip)) ** 0.8
    if not in_body:
        return None
    # The pale, rough base a hazelnut sits on.
    if v > 0.66:
        return "nut_base"
    if (u + 0.24) ** 2 / 0.04 + (v + 0.02) ** 2 / 0.13 < 1:
        return "nut_light"
    if u**2 + (v - centre) ** 2 > (radius * 0.74) ** 2 and u + 0.3 * (v - centre) > 0.2:
        return "nut_dark"
    return "nut"


def mosaic(
    palette: Palette,
    *,
    x: float,
    y: float,
    size: float,
    cells: int = 23,
    noise: float = 1.0,
    seed: int = 7,
) -> list[str]:
    """Draw the hazelnut as a grid of rounded squares, noisier to the left.

    Args:
        palette: colours to draw in.
        x: left edge of the square the mark occupies.
        y: top edge.
        size: side of that square.
        cells: grid resolution.
        noise: how strongly the left side dissolves; 0 draws a clean mark.
        seed: RNG seed for the noise.

    Returns:
        SVG elements.
    """
    rng = random.Random(seed)
    pitch = size / cells
    side = pitch * 0.84
    tones = {
        "nut": palette.nut,
        "nut_dark": palette.nut_dark,
        "nut_light": palette.nut_light,
        "nut_base": palette.nut_base,
        "husk": palette.husk,
    }
    choices = list(tones.values())
    out = []
    for row in range(cells):
        for col in range(cells):
            u = (col + 0.5) / cells * 2 - 1
            v = (row + 0.5) / cells * 2 - 1
            # 0 on the right half, rising to 1 at the far left.
            t = noise * min(1.0, max(0.0, (-u + 0.05) / 0.95)) ** 1.4
            tone = _tone(u, v)
            near = any(
                _tone(u + du, v + dv) is not None
                for du, dv in ((0.2, 0), (-0.2, 0), (0, 0.2), (0, -0.2), (0.2, 0.2), (-0.2, -0.2))
            )
            if tone is not None:
                if rng.random() < 0.55 * t:
                    continue  # this pixel has not formed yet
                fill = rng.choice(choices) if rng.random() < 0.5 * t else tones[tone]
                opacity = 1.0 - 0.55 * t * rng.random()
            elif near and rng.random() < 0.5 * t:
                fill = rng.choice(choices)  # noise that has not settled yet
                opacity = 0.25 + 0.5 * rng.random()
            else:
                continue
            jitter = pitch * 0.35 * t
            cx = x + col * pitch + (pitch - side) / 2 + rng.uniform(-jitter, jitter)
            cy = y + row * pitch + (pitch - side) / 2 + rng.uniform(-jitter, jitter)
            out.append(
                f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{side:.1f}" height="{side:.1f}" '
                f'rx="{side * 0.22:.1f}" fill="{fill}"'
                + (f' fill-opacity="{opacity:.2f}"' if opacity < 0.995 else "")
                + "/>"
            )
    return out


def dot_field(
    palette: Palette, *, x0: float, y0: float, x1: float, y1: float, seed: int = 3
) -> list[str]:
    """A lattice of dots that is scattered noise at the left and orderly at the right."""
    rng = random.Random(seed)
    pitch = 22.0
    out = []
    cols = int((x1 - x0) / pitch) + 1
    rows = int((y1 - y0) / pitch) + 1
    for row in range(rows):
        for col in range(cols):
            t = 1 - col / (cols - 1)  # 1 = noise, 0 = clean
            t = t**1.6
            if rng.random() < 0.45 * t:
                continue
            cx = x0 + col * pitch + rng.gauss(0, 7.5 * t)
            cy = y0 + row * pitch + rng.gauss(0, 7.5 * t)
            r = 1.9 + rng.uniform(-1.2, 2.2) * t
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.2f}" fill="{palette.dots}"/>')
    return out


def banner(palette: Palette, title: str) -> str:
    """The 1500x500 README banner."""
    w, h, frame = 1500, 500, 10
    split = 500
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" '
        f'height="{h}" role="img" aria-label="{title}">',
        f"<title>{title}</title>",
        f'<rect width="{w}" height="{h}" fill="{palette.background}"/>',
    ]
    # Right panel: noise resolving into a lattice, behind the wordmark.
    parts += dot_field(palette, x0=528, y0=118, x1=1470, y1=392)
    # Left panel: the mark.
    parts += mosaic(palette, x=78, y=78, size=344)

    # Rules and frame.
    parts += [
        f'<rect x="{split - frame / 2}" y="0" width="{frame}" height="{h}" fill="{palette.ink}"/>',
        f'<rect x="{split}" y="92" width="{w - split}" height="5" fill="{palette.ink}"/>',
        f'<rect x="{split}" y="408" width="{w - split}" height="{h - 408}" fill="{palette.band}"/>',
        f'<rect x="{frame / 2}" y="{frame / 2}" width="{w - frame}" height="{h - frame}" '
        f'fill="none" stroke="{palette.ink}" stroke-width="{frame}"/>',
    ]
    # Labels along the top.
    label = f'font-family="{LABEL_FONT}" font-size="21" letter-spacing="2" fill="{palette.muted}"'
    parts += [
        f'<text x="540" y="58" {label}>DDPM · DDIM · DPM-SOLVER++ · CFG</text>',
        f'<text x="1462" y="58" text-anchor="end" {label}>PYTORCH · MIT</text>',
    ]
    # Wordmark, with a hazel full stop. textLength pins the width whatever font
    # the viewer has, so the stop always lands just after the final letter.
    parts += [
        f'<text x="536" y="338" font-family="{WORDMARK_FONT}" font-size="196" '
        f'font-weight="800" letter-spacing="-2" textLength="800" '
        f'lengthAdjust="spacingAndGlyphs" fill="{palette.ink}">noisette</text>',
        f'<rect x="1352" y="296" width="44" height="44" rx="9" fill="{palette.nut}"/>',
    ]
    # The tagline band.
    parts += [
        f'<text x="540" y="461" font-family="{LABEL_FONT}" font-size="28" '
        f'fill="{palette.band_text}">small, readable diffusion models</text>',
    ]
    # A five-step strip at the end of the band: noise settling into a square.
    rng = random.Random(11)
    for i in range(5):
        t = 1 - i / 4
        bx = 1316 + i * 34 + rng.uniform(-6, 6) * t
        by = 434 + rng.uniform(-9, 9) * t
        size = 22 - 8 * t * rng.random()
        parts.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{size:.1f}" height="{size:.1f}" '
            f'rx="4" fill="{palette.nut}" fill-opacity="{0.35 + 0.65 * (1 - t):.2f}"/>'
        )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def mark(palette: Palette, title: str, *, noise: float = 0.8) -> str:
    """The square mark, for avatars, favicons and the docs."""
    side = 300
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {side} {side}" width="{side}" '
        f'height="{side}" role="img" aria-label="{title}">',
        f"<title>{title}</title>",
        f'<rect width="{side}" height="{side}" rx="64" fill="{palette.background}"/>',
        *mosaic(palette, x=34, y=34, size=232, noise=noise),
        "</svg>",
    ]
    return "\n".join(parts) + "\n"


def main() -> None:
    """Write every asset next to this script."""
    files = {
        "banner-light.svg": banner(LIGHT, "Noisette: small, readable diffusion models"),
        "banner-dark.svg": banner(DARK, "Noisette: small, readable diffusion models"),
        "mark-light.svg": mark(LIGHT, "Noisette"),
        "mark-dark.svg": mark(DARK, "Noisette"),
    }
    for name, svg in files.items():
        # LF on every platform, matching .gitattributes, so a rebuild on
        # Windows leaves the files byte-identical.
        (OUT / name).write_text(svg, encoding="utf-8", newline="\n")
        print(f"wrote {OUT / name} ({len(svg) / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
