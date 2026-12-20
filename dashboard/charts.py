"""Inline SVG charts for the defence dashboard (no JavaScript, no external files)."""
from __future__ import annotations

import math
from html import escape

ACCENT = "#2f5fd0"
TINT = "#b9c9f0"
GREY = "#9aa3ad"
INK = "#1f2933"
W = 800  # internal width; the SVG scales to its container


def _svg(height: float, title: str, body: list[str]) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height:.0f}" width="100%" '
        f'role="img" aria-label="{escape(title)}" style="font-family: inherit">'
        f'<text x="0" y="24" font-size="22" font-weight="600" fill="{INK}">{escape(title)}</text>'
        + "".join(body)
        + "</svg>"
    )


def _text(x, y, s, size=18, anchor="start", fill=INK, weight="400") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" '
        f'font-weight="{weight}" fill="{fill}">{escape(str(s))}</text>'
    )


def _tip(text: str) -> str:
    return f' data-tip="{escape(text)}"'


def _nice_floor(x: float) -> float:
    if x <= 0:
        return 0.0
    step = 10 ** math.floor(math.log10(x)) / 2
    return math.floor(x / step) * step


def _axis_low(values: list[float]) -> float:
    """Start bars just below the minimum so close scores stay distinguishable; counts start at 0."""
    lo, hi = min(values), max(values)
    if lo <= 0 or lo <= 0.5 * hi or hi == lo:
        return 0.0
    return _nice_floor(lo - 0.6 * (hi - lo))


def _scale(lo: float, hi: float, width: float):
    span = (hi - lo) or 1.0
    return lambda v: max(2.0, (v - lo) / span * width)


def bar_chart(labels: list[str], values: list[float], *, title: str, fmt: str = ".3f",
              highlight: str | None = None, reference: tuple[str, float] | None = None,
              lower_is_better: bool = False) -> str:
    label_w, value_w, row_h, top = 280, 90, 42, 50
    plot_w = W - label_w - value_w
    all_values = list(values) + ([reference[1]] if reference else [])
    lo = _axis_low(all_values)
    x = _scale(lo, max(all_values), plot_w)
    body = []
    for i, (lab, v) in enumerate(zip(labels, values)):
        y = top + i * row_h
        colour = ACCENT if (highlight is None or lab == highlight) else TINT
        weight = "700" if lab == highlight else "400"
        body.append(_text(label_w - 12, y + 26, lab, anchor="end", weight=weight))
        body.append(f'<rect class="bar" x="{label_w}" y="{y + 6}" width="{x(v):.1f}" '
                    f'height="{row_h - 14}" rx="3" fill="{colour}"{_tip(f"{lab}: {format(v, fmt)}")}/>')
        body.append(_text(label_w + x(v) + 8, y + 26, format(v, fmt), weight=weight))
    height = top + len(labels) * row_h + 10
    if reference:
        rx = label_w + x(reference[1])
        body.append(f'<line x1="{rx:.1f}" y1="{top - 4}" x2="{rx:.1f}" y2="{height - 6}" '
                    f'stroke="{GREY}" stroke-width="2" stroke-dasharray="6 5"/>')
        height += 26
        body.append(_text(rx, height - 8, f"{reference[0]} {format(reference[1], fmt)}",
                          size=16, anchor="middle", fill=GREY))
    if lower_is_better:
        height += 24
        body.append(_text(W, height - 6, "lower is better", size=15, anchor="end", fill=GREY))
    if lo > 0:
        body.append(_text(label_w, height + 16, f"axis starts at {format(lo, fmt)}",
                          size=14, fill=GREY))
        height += 22
    return _svg(height, title, body)


def paired_bar_chart(labels: list[str], a: list[float], b: list[float], *, a_name: str,
                     b_name: str, title: str, fmt: str = ".3f") -> str:
    label_w, value_w, bar_h, gap, top = 280, 90, 18, 18, 76
    plot_w = W - label_w - value_w
    lo = _axis_low(list(a) + list(b))
    x = _scale(lo, max(list(a) + list(b)), plot_w)
    body = [
        f'<g class="legend" data-series="a"><rect x="{label_w}" y="40" width="16" height="16" '
        f'fill="{ACCENT}"/>{_text(label_w + 22, 54, a_name, size=16)}</g>',
        f'<g class="legend" data-series="b"><rect x="{label_w + 200}" y="40" width="16" height="16" '
        f'fill="{GREY}"/>{_text(label_w + 222, 54, b_name, size=16)}</g>',
    ]
    group_h = 2 * bar_h + 4 + gap
    for i, (lab, va, vb) in enumerate(zip(labels, a, b)):
        y = top + i * group_h
        body.append(_text(label_w - 12, y + bar_h + 8, lab, anchor="end"))
        for j, (v, colour, series, name) in enumerate(((va, ACCENT, "a", a_name), (vb, GREY, "b", b_name))):
            yy = y + j * (bar_h + 4)
            tip = _tip(f"{lab}, {name}: {format(v, fmt)}")
            body.append(f'<g class="s-{series}"><rect class="bar s-{series}" x="{label_w}" y="{yy}" '
                        f'width="{x(v):.1f}" height="{bar_h}" rx="3" fill="{colour}"{tip}/>'
                        f'{_text(label_w + x(v) + 8, yy + bar_h - 3, format(v, fmt), size=16)}</g>')
    height = top + len(labels) * group_h + 4
    if lo > 0:
        body.append(_text(label_w, height + 10, f"axis starts at {format(lo, fmt)}",
                          size=14, fill=GREY))
        height += 20
    return _svg(height, title, body)


def score_line_chart(xs: list[int], ys: list[float], *, title: str, highlight_x: int, band: float,
                     divider_after: int | None = None, divider_label: str = "",
                     fmt: str = ".3f", details: list[str] | None = None) -> str:
    left, right, top, bottom, height = 70, 30, 60, 60, 420
    plot_w, plot_h = W - left - right, height - top - bottom
    hv = ys[xs.index(highlight_x)]
    lo = min(min(ys), hv - band) - 0.01
    hi = max(max(ys), hv + band) + 0.01
    px = lambda i: left + (i * plot_w / max(1, len(xs) - 1))  # noqa: E731
    py = lambda v: top + (hi - v) / (hi - lo) * plot_h  # noqa: E731
    body = [
        f'<rect class="band" x="{left}" y="{py(hv + band):.1f}" width="{plot_w}" '
        f'height="{py(hv - band) - py(hv + band):.1f}" fill="{TINT}" opacity="0.45"/>',
        _text(left + 10, py(hv + band) + 20, f"±{band:g} around the best", size=14, fill=GREY),
    ] if band else []
    for tick in (lo + 0.01, (lo + hi) / 2, hi - 0.01):
        body.append(_text(left - 10, py(tick) + 5, format(tick, ".2f"), size=14, anchor="end",
                          fill=GREY))
    if divider_after is not None and divider_after in xs:
        k = xs.index(divider_after)
        dx = (px(k) + px(k + 1)) / 2 if k + 1 < len(xs) else px(k)
        body.append(f'<line x1="{dx:.1f}" y1="{top - 10}" x2="{dx:.1f}" y2="{top + plot_h}" '
                    f'stroke="{GREY}" stroke-width="2" stroke-dasharray="6 5"/>')
        body.append(_text(dx + 8, top + 4, divider_label, size=15, fill=GREY))
    points = " ".join(f"{px(i):.1f},{py(v):.1f}" for i, v in enumerate(ys))
    body.append(f'<polyline points="{points}" fill="none" stroke="{ACCENT}" stroke-width="3"/>')
    for i, (xv, v) in enumerate(zip(xs, ys)):
        big = xv == highlight_x
        detail = f' data-detail="{escape(details[i])}"' if details else ""
        body.append(f'<circle class="pt" cx="{px(i):.1f}" cy="{py(v):.1f}" r="{9 if big else 5}" '
                    f'fill="{ACCENT}"{_tip(details[i] if details else f"#{xv}: {format(v, fmt)}")}{detail}/>')
        body.append(_text(px(i), top + plot_h + 26, f"#{xv}", size=14, anchor="middle", fill=GREY))
        if big:
            body.append(_text(px(i) - 14, py(v) - 16, format(v, fmt), size=22, anchor="end",
                              weight="700"))
    body.append(_text(left + plot_w / 2, height - 6, "submission", size=15, anchor="middle",
                      fill=GREY))
    return _svg(height, title, body)


def confusion_matrix(tn: int, fp: int, fn: int, tp: int, *, title: str) -> str:
    left, top, cw, ch = 250, 90, 240, 110
    body = [
        _text(left + cw / 2, top - 14, "predicted: no return", size=16, anchor="middle", fill=GREY),
        _text(left + 1.5 * cw, top - 14, "predicted: returns", size=16, anchor="middle", fill=GREY),
        _text(left - 14, top + ch / 2 + 6, "actual: no return", size=16, anchor="end", fill=GREY),
        _text(left - 14, top + 1.5 * ch + 6, "actual: returns", size=16, anchor="end", fill=GREY),
    ]
    names = ("no return", "returns")
    for r, row in enumerate(((tn, fp), (fn, tp))):
        for c, v in enumerate(row):
            correct = r == c
            tip = _tip(f"actual {names[r]}, predicted {names[c]}: {v}")
            body.append(f'<rect x="{left + c * cw + 3}" y="{top + r * ch + 3}" width="{cw - 6}" '
                        f'height="{ch - 6}" rx="6" fill="{TINT if correct else "#eef0f3"}"{tip}/>')
            body.append(_text(left + c * cw + cw / 2, top + r * ch + ch / 2 + 13, v, size=38,
                              anchor="middle", weight="700" if correct else "400"))
    return _svg(top + 2 * ch + 12, title, body)
