"""Self-contained HTML report (no external assets, no JavaScript dependencies).

Charts are hand-built inline SVG: thin 2px lines, >=8px markers, hairline grid,
a legend whenever there are two series, and a native hover tooltip (<title>)
on every data mark.  Colours come from CSS custom properties with a separately
selected dark-mode palette.
"""

from __future__ import annotations

import html
import math
from collections.abc import Sequence

_CSS = """
.viz-root{color-scheme:light;--surface-1:#ffffff;--page:#f9f9f9;--text-primary:#191919;--text-secondary:#666666;
--grid:#e7e7e7;--axis:#c2c2c2;--series-1:#257de0;--series-2:#f47230;--good:#006c10;--critical:#dc3c3d;
--border:rgba(11,11,11,0.10)}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--surface-1:#191919;--page:#0b0b0b;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;
--series-1:#338ced;--series-2:#e76624;--good:#53c556;--critical:#eb6263;--border:rgba(255,255,255,0.10)}}
body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",sans-serif}
.viz-root{background:var(--page);color:var(--text-primary);padding:24px 32px;min-height:100vh}
h1{font-size:22px;margin:0 0 4px} h2{font-size:17px;margin:32px 0 8px}
.sub{color:var(--text-secondary);font-size:13px;margin:0 0 16px}
.tiles{display:flex;gap:12px;flex-wrap:wrap}
.tile{background:var(--surface-1);border:1px solid var(--border);border-radius:8px;padding:12px 16px;min-width:150px}
.tile .v{font-size:24px;font-weight:600} .tile .l{font-size:12px;color:var(--text-secondary)}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:8px;padding:16px;margin:8px 0;overflow-x:auto}
table{border-collapse:collapse;font-size:12px;width:100%}
th,td{padding:4px 8px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}
th{color:var(--text-secondary);font-weight:600} td:first-child,th:first-child{text-align:left}
td{font-variant-numeric:tabular-nums}
.ok{color:var(--good);font-weight:600} .bad{color:var(--critical);font-weight:600}
svg text{fill:var(--text-secondary);font-size:11px} svg .title{fill:var(--text-primary);font-size:13px;font-weight:600}
svg .lbl{fill:var(--text-primary)}
.charts{display:flex;gap:12px;flex-wrap:wrap} .charts .card{flex:1 1 420px}
"""


def esc(x: object) -> str:
    return html.escape(str(x))


def fmt(x: object, digits: int = 4) -> str:
    if isinstance(x, float):
        if math.isnan(x):
            return "-"
        if abs(x) >= 1e6:
            return f"{x:,.0f}"
        return f"{x:,.{digits}f}"
    return esc(x)


def table(headers: Sequence[str], rows: Sequence[Sequence[object]], digits: int = 4) -> str:
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{fmt(c, digits)}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def status_cell(passed: bool) -> str:
    return '<span class="ok">&#10003; pass</span>' if passed else '<span class="bad">&#10007; FAIL</span>'


# ------------------------------------------------------------------ charts
class _Frame:
    def __init__(self, w, h, x0, x1, y0, y1, logx=False, pad=(48, 20, 36, 56)):
        self.w, self.h = w, h
        self.top, self.right, self.bottom, self.left = pad
        self.logx = logx
        self.x0, self.x1 = (math.log10(x0), math.log10(x1)) if logx else (x0, x1)
        self.y0, self.y1 = y0, y1

    def x(self, v):
        v = math.log10(v) if self.logx else v
        return self.left + (v - self.x0) / (self.x1 - self.x0) * (self.w - self.left - self.right)

    def y(self, v):
        return self.h - self.bottom - (v - self.y0) / (self.y1 - self.y0) * (self.h - self.top - self.bottom)


def _nice_ticks(lo, hi, n=5):
    span = hi - lo
    step = 10 ** math.floor(math.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    start = math.ceil(lo / step) * step
    ticks, v = [], start
    while v <= hi + 1e-12:
        ticks.append(round(v, 10))
        v += step
    return ticks


def _axes(fr: _Frame, xticks, yticks, xfmt, yfmt, xlabel, ylabel, title) -> list[str]:
    s = [f'<text class="title" x="{fr.left}" y="20">{esc(title)}</text>']
    for t in yticks:
        yy = fr.y(t)
        s.append(f'<line x1="{fr.left}" x2="{fr.w - fr.right}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="var(--grid)"/>')
        s.append(f'<text x="{fr.left - 6}" y="{yy + 4:.1f}" text-anchor="end">{esc(yfmt(t))}</text>')
    for t in xticks:
        xx = fr.x(t)
        s.append(f'<text x="{xx:.1f}" y="{fr.h - fr.bottom + 16}" text-anchor="middle">{esc(xfmt(t))}</text>')
    base = fr.h - fr.bottom
    s.append(f'<line x1="{fr.left}" x2="{fr.w - fr.right}" y1="{base}" y2="{base}" stroke="var(--axis)"/>')
    s.append(f'<text x="{(fr.left + fr.w - fr.right) / 2:.0f}" y="{fr.h - 4}" text-anchor="middle">{esc(xlabel)}</text>')
    s.append(
        f'<text x="12" y="{(fr.top + base) / 2:.0f}" text-anchor="middle" '
        f'transform="rotate(-90 12 {(fr.top + base) / 2:.0f})">{esc(ylabel)}</text>'
    )
    return s


def line_chart(
    title: str,
    series: list[tuple[str, str, list[tuple[float, float]]]],  # (name, css var, points)
    xlabel: str,
    ylabel: str,
    xfmt=lambda v: f"{v:g}",
    yfmt=lambda v: f"{v:g}",
    marker: tuple[float, float, str] | None = None,
    w: int = 520,
    h: int = 300,
) -> str:
    xs = [p[0] for _, _, pts in series for p in pts]
    ys = [p[1] for _, _, pts in series for p in pts]
    ylo, yhi = min(ys), max(ys)
    padv = (yhi - ylo) * 0.08 or 1.0
    fr = _Frame(w, h, min(xs), max(xs), ylo - padv, yhi + padv)
    parts = _axes(fr, _nice_ticks(min(xs), max(xs)), _nice_ticks(ylo - padv, yhi + padv), xfmt, yfmt, xlabel, ylabel, title)
    for name, color, pts in series:
        d = " ".join(f"{'M' if i == 0 else 'L'}{fr.x(px):.1f},{fr.y(py):.1f}" for i, (px, py) in enumerate(pts))
        parts.append(f'<path d="{d}" fill="none" stroke="var({color})" stroke-width="2" stroke-linejoin="round"/>')
        step = max(1, len(pts) // 24)
        for px, py in pts[::step]:  # invisible, larger hit targets carrying the tooltip
            parts.append(
                f'<circle cx="{fr.x(px):.1f}" cy="{fr.y(py):.1f}" r="7" fill="transparent">'
                f"<title>{esc(name)}: {esc(xfmt(px))} -> {esc(yfmt(py))}</title></circle>"
            )
    if len(series) >= 2:  # legend + direct labels (identity never by colour alone)
        lx = fr.left
        for name, color, pts in series:
            parts.append(f'<line x1="{lx}" x2="{lx + 16}" y1="34" y2="34" stroke="var({color})" stroke-width="2"/>')
            parts.append(f'<text class="lbl" x="{lx + 20}" y="38">{esc(name)}</text>')
            lx += 28 + 7 * len(name)
    if marker:
        mx, my, label = marker
        parts.append(
            f'<circle cx="{fr.x(mx):.1f}" cy="{fr.y(my):.1f}" r="5" fill="var(--series-1)" stroke="var(--surface-1)" '
            f'stroke-width="2"><title>{esc(label)}</title></circle>'
        )
        parts.append(f'<text class="lbl" x="{fr.x(mx) + 8:.1f}" y="{fr.y(my) - 8:.1f}">{esc(label)}</text>')
    return f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{esc(title)}">{"".join(parts)}</svg>'


def dot_plot_log(title: str, items: list[tuple[str, float]], xlabel: str, w: int = 520, h: int | None = None) -> str:
    h = h or 70 + 34 * len(items)
    vals = [v for _, v in items]
    lo = 10 ** math.floor(math.log10(min(vals)))
    hi = 10 ** math.ceil(math.log10(max(vals)))
    fr = _Frame(w, h, lo, hi, 0, len(items), logx=True, pad=(40, 90, 36, 150))
    parts = [f'<text class="title" x="12" y="20">{esc(title)}</text>']
    dec = int(math.log10(lo))
    while 10**dec <= hi:
        xx = fr.x(10**dec)
        parts.append(f'<line x1="{xx:.1f}" x2="{xx:.1f}" y1="{fr.top}" y2="{h - fr.bottom}" stroke="var(--grid)"/>')
        parts.append(f'<text x="{xx:.1f}" y="{h - fr.bottom + 16}" text-anchor="middle">1e{dec}</text>')
        dec += 1
    parts.append(f'<text x="{(fr.left + w - fr.right) / 2:.0f}" y="{h - 4}" text-anchor="middle">{esc(xlabel)}</text>')
    for i, (name, v) in enumerate(items):
        yy = fr.top + (i + 0.5) * (h - fr.top - fr.bottom) / len(items)
        parts.append(f'<text class="lbl" x="{fr.left - 10}" y="{yy + 4:.1f}" text-anchor="end">{esc(name)}</text>')
        parts.append(f'<line x1="{fr.left}" x2="{fr.x(v):.1f}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="var(--grid)"/>')
        parts.append(
            f'<circle cx="{fr.x(v):.1f}" cy="{yy:.1f}" r="5" fill="var(--series-1)" stroke="var(--surface-1)" '
            f'stroke-width="2"><title>{esc(name)}: {v:,.0f}</title></circle>'
        )
        parts.append(f'<text class="lbl" x="{fr.x(v) + 10:.1f}" y="{yy + 4:.1f}">{v:,.0f}</text>')
    return f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{esc(title)}">{"".join(parts)}</svg>'


def page(title: str, subtitle: str, body: str) -> str:
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<meta name='viewport' content='width=device-width,initial-scale=1'><title>{esc(title)}</title>"
        f"<style>{_CSS}</style></head><body><div class='viz-root'><h1>{esc(title)}</h1>"
        f"<p class='sub'>{esc(subtitle)}</p>{body}</div></body></html>"
    )


def tiles(items: list[tuple[str, str]]) -> str:
    return "<div class='tiles'>" + "".join(
        f"<div class='tile'><div class='v'>{esc(v)}</div><div class='l'>{esc(label)}</div></div>" for label, v in items
    ) + "</div>"


def card(inner: str) -> str:
    return f"<div class='card'>{inner}</div>"
