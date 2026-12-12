"""Byte-deterministic, publication-quality vector SVG figures.

Two figures are provided:

* ``love_plot_svg`` — absolute SMD before versus after, with the conventional
  0.10 dashed threshold and a colour-blind-safe palette (Okabe–Ito).
* ``ps_mirror_histogram_svg`` — treated (up) and control (down) propensity-score
  distributions, before and after matching or weighting.

No third-party plotting library, no timestamps, no random identifiers: the same
inputs always produce byte-identical output.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence
from xml.sax.saxutils import escape

BLUE = "#0072B2"
VERMILLION = "#D55E00"
GREY = "#666666"
LIGHT = "#DDDDDD"
INK = "#222222"


def _n(value: float, digits: int = 3) -> str:
    text = f"{value:.{digits}f}"
    return "0." + "0" * digits if text == "-0." + "0" * digits else text


def _header(width: int, height: int, title: str, subtitle: str | None = None) -> list[str]:
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">'
        ),
        "  <style>",
        "    .title { font-family: Helvetica, Arial, sans-serif; font-size: 17px; font-weight: 700; fill: #222222; }",
        "    .subtitle { font-family: Helvetica, Arial, sans-serif; font-size: 12px; fill: #666666; }",
        "    .axis { stroke: #666666; stroke-width: 1; }",
        "    .grid { stroke: #DDDDDD; stroke-width: 1; }",
        "    .tick { font-family: Helvetica, Arial, sans-serif; font-size: 11px; fill: #444444; }",
        "    .label { font-family: Helvetica, Arial, sans-serif; font-size: 12px; fill: #222222; }",
        "    .legend { font-family: Helvetica, Arial, sans-serif; font-size: 12px; fill: #222222; }",
        "    .note { font-family: Helvetica, Arial, sans-serif; font-size: 11px; fill: #666666; }",
        "  </style>",
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF"/>',
        f'  <text class="title" x="{width / 2:.0f}" y="30" text-anchor="middle">{escape(title)}</text>',
    ]
    if subtitle:
        lines.append(
            f'  <text class="subtitle" x="{width / 2:.0f}" y="50" text-anchor="middle">{escape(subtitle)}</text>'
        )
    return lines


def love_plot_svg(
    rows: Sequence[Mapping[str, Any]],
    *,
    title: str = "Covariate balance — Love plot",
    subtitle: str = "Absolute standardized mean difference, before versus after",
    threshold: float = 0.10,
) -> str:
    """Render a Love plot from rows with ``covariate``, ``abs_smd_before``/``_after``."""
    if not rows:
        raise ValueError("love plot requires at least one covariate")
    width = 800
    top = 92
    row_height = 30
    left = 210
    plot_width = 520
    height = top + row_height * len(rows) + 56

    values = []
    for row in rows:
        for key in ("abs_smd_before", "abs_smd_after"):
            value = row.get(key)
            if value is not None:
                values.append(float(value))
    peak = max(values) if values else threshold
    x_max = max(0.2, math.ceil((peak + 0.02) * 10.0) / 10.0)
    if peak > x_max:
        x_max = math.ceil((peak + 0.05) * 10.0) / 10.0

    def sx(value: float) -> float:
        return left + plot_width * (value / x_max)

    lines = _header(width, height, title, subtitle)

    # Grid and x-axis ticks.
    tick = 0.0
    while tick <= x_max + 1e-9:
        x = sx(tick)
        lines.append(f'  <line class="grid" x1="{_n(x, 1)}" y1="{top - 8}" x2="{_n(x, 1)}" y2="{height - 46}"/>')
        lines.append(
            f'  <text class="tick" x="{_n(x, 1)}" y="{height - 28}" text-anchor="middle">{tick:.1f}</text>'
        )
        tick = round(tick + 0.1, 10)

    # 0.10 threshold.
    threshold_x = sx(threshold)
    lines.append(
        f'  <line x1="{_n(threshold_x, 1)}" y1="{top - 14}" x2="{_n(threshold_x, 1)}" y2="{height - 46}" '
        f'stroke="#D55E00" stroke-width="1.5" stroke-dasharray="6 4"/>'
    )
    lines.append(
        f'  <text class="note" x="{_n(threshold_x + 6, 1)}" y="{top - 18}">0.10 threshold</text>'
    )

    # Legend.
    legend_y = 70
    lines.append(
        f'  <circle cx="{width - 214}" cy="{legend_y - 4}" r="5" fill="{VERMILLION}"/>'
    )
    lines.append(f'  <text class="legend" x="{width - 202}" y="{legend_y}">Before</text>')
    lines.append(
        f'  <polygon points="{width - 134},{legend_y - 10} {width - 124},{legend_y - 4} '
        f'{width - 134},{legend_y + 2} {width - 144},{legend_y - 4}" fill="{BLUE}"/>'
    )
    lines.append(f'  <text class="legend" x="{width - 118}" y="{legend_y}">After</text>')

    # Rows.
    for index, row in enumerate(rows):
        y = top + row_height * index + row_height / 2.0
        before = row.get("abs_smd_before")
        after = row.get("abs_smd_after")
        lines.append(
            f'  <line class="grid" x1="{left}" y1="{_n(y, 1)}" x2="{left + plot_width}" y2="{_n(y, 1)}"/>'
        )
        if before is not None and after is not None:
            lines.append(
                f'  <line x1="{_n(sx(float(before)), 1)}" y1="{_n(y, 1)}" '
                f'x2="{_n(sx(float(after)), 1)}" y2="{_n(y, 1)}" stroke="#BBBBBB" stroke-width="1.5"/>'
            )
        if before is not None:
            x = sx(float(before))
            lines.append(f'  <circle cx="{_n(x, 1)}" cy="{_n(y, 1)}" r="5" fill="{VERMILLION}"/>')
        if after is not None:
            x = sx(float(after))
            lines.append(
                f'  <polygon points="{_n(x, 1)},{_n(y - 6, 1)} {_n(x + 6, 1)},{_n(y, 1)} '
                f'{_n(x, 1)},{_n(y + 6, 1)} {_n(x - 6, 1)},{_n(y, 1)}" fill="{BLUE}"/>'
            )
        lines.append(
            f'  <text class="label" x="{left - 12}" y="{_n(y + 4, 1)}" text-anchor="end">'
            f'{escape(str(row["covariate"]))}</text>'
        )

    lines.append(
        f'  <text class="tick" x="{left + plot_width / 2:.0f}" y="{height - 8}" text-anchor="middle">'
        "|SMD| (absolute standardized mean difference)</text>"
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _bin_counts(values: Sequence[float], treated: Sequence[int], bins: int) -> tuple[list[int], list[int]]:
    up = [0] * bins
    down = [0] * bins
    for value, group in zip(values, treated):
        index = min(max(int(float(value) * bins), 0), bins - 1)
        if group == 1:
            up[index] += 1
        else:
            down[index] += 1
    return up, down


def ps_mirror_histogram_svg(
    ps_before: Sequence[float],
    treated_before: Sequence[int],
    ps_after: Sequence[float],
    treated_after: Sequence[int],
    *,
    bins: int = 20,
    title: str = "Propensity score distribution — mirror histogram",
    subtitle: str = "Treated (up) versus control (down), before and after matching",
) -> str:
    """Render the two-panel mirror histogram."""
    if len(ps_before) != len(treated_before) or len(ps_after) != len(treated_after):
        raise ValueError("propensity score and treatment vectors must have equal length")
    if bins < 2:
        raise ValueError("bins must be at least 2")

    width, height = 940, 610
    panel_w, panel_h = 340, 350
    top = 118
    panel_y = top
    baseline = panel_y + panel_h / 2.0
    panels = [
        ("Before matching", ps_before, treated_before, 78),
        ("After matching", ps_after, treated_after, 522),
    ]
    counts = [_bin_counts(values, groups, bins) for _, values, groups, _ in panels]
    peak = max(
        max(max(up), max(down)) for up, down in counts
    )
    peak = max(peak, 1)
    half = panel_h / 2.0 - 12.0
    bar_w = panel_w / bins - 1.0

    lines = _header(width, height, title, subtitle)

    for panel_index, (label, values, groups, x0) in enumerate(panels):
        up, down = counts[panel_index]
        lines.append(
            f'  <rect x="{x0}" y="{panel_y}" width="{panel_w}" height="{panel_h}" fill="#FCFCFC" stroke="#DDDDDD"/>'
        )
        lines.append(
            f'  <line class="axis" x1="{x0}" y1="{_n(baseline, 1)}" x2="{x0 + panel_w}" y2="{_n(baseline, 1)}"/>'
        )
        for index in range(bins):
            x = x0 + index * (panel_w / bins) + 0.5
            if up[index] > 0:
                h = half * up[index] / peak
                lines.append(
                    f'  <rect x="{_n(x, 1)}" y="{_n(baseline - h, 1)}" width="{_n(bar_w, 1)}" '
                    f'height="{_n(h, 1)}" fill="{BLUE}" fill-opacity="0.78"/>'
                )
            if down[index] > 0:
                h = half * down[index] / peak
                lines.append(
                    f'  <rect x="{_n(x, 1)}" y="{_n(baseline, 1)}" width="{_n(bar_w, 1)}" '
                    f'height="{_n(h, 1)}" fill="{VERMILLION}" fill-opacity="0.78"/>'
                )
        # x ticks
        for q in (0.0, 0.25, 0.5, 0.75, 1.0):
            x = x0 + panel_w * q
            lines.append(
                f'  <line class="axis" x1="{_n(x, 1)}" y1="{panel_y + panel_h}" x2="{_n(x, 1)}" y2="{panel_y + panel_h + 5}"/>'
            )
            lines.append(
                f'  <text class="tick" x="{_n(x, 1)}" y="{panel_y + panel_h + 19}" text-anchor="middle">{q:.2f}</text>'
            )
        # y ticks
        for value, label_text in ((peak, str(peak)), (0, "0"), (-peak, f"-{peak}")):
            y = baseline - half * value / peak
            lines.append(
                f'  <line class="axis" x1="{x0 - 5}" y1="{_n(y, 1)}" x2="{x0}" y2="{_n(y, 1)}"/>'
            )
            lines.append(
                f'  <text class="tick" x="{x0 - 9}" y="{_n(y + 4, 1)}" text-anchor="end">{label_text}</text>'
            )
        lines.append(
            f'  <text class="label" x="{x0 + panel_w / 2:.0f}" y="{panel_y - 14}" text-anchor="middle">'
            f'{escape(label)} (n={len(values)})</text>'
        )

    lines.append(
        f'  <text class="tick" x="{width / 2:.0f}" y="{top + panel_h + 44}" text-anchor="middle">'
        "Estimated propensity score</text>"
    )
    lines.append(
        f'  <text class="tick" x="24" y="{top + panel_h / 2:.0f}" text-anchor="middle" '
        f'transform="rotate(-90 24 {top + panel_h / 2:.0f})">Count</text>'
    )
    # Legend.
    legend_y = height - 26
    lines.append(f'  <rect x="{width / 2 - 150}" y="{legend_y - 11}" width="12" height="12" fill="{BLUE}" fill-opacity="0.78"/>')
    lines.append(f'  <text class="legend" x="{width / 2 - 132}" y="{legend_y}">Treated (up)</text>')
    lines.append(f'  <rect x="{width / 2 + 8}" y="{legend_y - 11}" width="12" height="12" fill="{VERMILLION}" fill-opacity="0.78"/>')
    lines.append(f'  <text class="legend" x="{width / 2 + 26}" y="{legend_y}">Control (down)</text>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def write_svg(path: str, content: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)
