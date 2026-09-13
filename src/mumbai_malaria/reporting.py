"""Small reporting utilities with no plotting dependency."""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np


def metrics(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    return {
        "mae": float(np.mean(np.abs(y - pred))),
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
    }


def coverage(y, lo, hi):
    y, lo, hi = map(lambda z: np.asarray(z, float), (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi)))


def line_svg(years, series, labels, path: Path, title: str):
    """Write a simple, accessible SVG line chart."""
    width, height = 900, 480
    left, right, top, bottom = 75, 25, 55, 65
    years = np.asarray(years, float)
    values = np.concatenate([np.asarray(s, float) for s in series])
    ymin, ymax = 0.0, max(values.max() * 1.08, 1.0)
    sx = lambda x: left + (x - years.min()) / (years.max() - years.min()) * (width-left-right)
    sy = lambda y: height-bottom - (y-ymin)/(ymax-ymin)*(height-top-bottom)
    colors = ["#1967d2", "#d93025", "#188038", "#9334e6", "#f29900"]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{left}" y="30" font-family="Arial" font-size="20" font-weight="bold">{html.escape(title)}</text>']
    for frac in np.linspace(0, 1, 6):
        value = ymin + frac * (ymax-ymin)
        yy = sy(value)
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{width-right}" y2="{yy:.1f}" stroke="#e0e0e0"/>')
        parts.append(f'<text x="{left-10}" y="{yy+4:.1f}" text-anchor="end" font-family="Arial" font-size="12">{value:.0f}</text>')
    for yr in years:
        xx = sx(yr)
        parts.append(f'<text x="{xx:.1f}" y="{height-bottom+24}" text-anchor="middle" font-family="Arial" font-size="12">{int(yr)}</text>')
    for i, (s, label) in enumerate(zip(series, labels)):
        points = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(years, s))
        color = colors[i % len(colors)]
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{left+i*170}" y="{height-15}" font-family="Arial" font-size="13" fill="{color}">— {html.escape(label)}</text>')
    parts.append('</svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


def forest_svg(rows, path: Path, title: str):
    width, row_h = 900, 27
    height = 80 + row_h * len(rows)
    left, right = 120, 30
    vals = np.array([[r[1], r[2], r[3]] for r in rows], float)
    xmin, xmax = min(vals[:, 0].min(), 0.2), max(vals[:, 2].max(), 2.0)
    lx, ux = np.log(xmin), np.log(xmax)
    sx = lambda x: left + (np.log(x)-lx)/(ux-lx)*(width-left-right)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{left}" y="28" font-family="Arial" font-size="20" font-weight="bold">{html.escape(title)}</text>',
             f'<line x1="{sx(1):.1f}" y1="48" x2="{sx(1):.1f}" y2="{height-28}" stroke="#777" stroke-dasharray="4 4"/>']
    for i, (name, med, lo, hi) in enumerate(rows):
        y = 55 + i * row_h
        parts += [f'<text x="{left-12}" y="{y+4}" text-anchor="end" font-family="Arial" font-size="12">{html.escape(name)}</text>',
                  f'<line x1="{sx(lo):.1f}" y1="{y}" x2="{sx(hi):.1f}" y2="{y}" stroke="#1967d2" stroke-width="2"/>',
                  f'<circle cx="{sx(med):.1f}" cy="{y}" r="4" fill="#1967d2"/>']
    parts.append('</svg>')
    path.write_text("\n".join(parts), encoding="utf-8")

