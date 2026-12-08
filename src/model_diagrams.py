"""Journal-style model diagrams drawn with matplotlib patches in millimetre coordinates.

Every text is at least 7 pt at the printed size (190 mm for the architecture, 90 mm for the LSTM cell),
and no line is thinner than 0.25 pt (Elsevier artwork guideline).
"""
import logging

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

from .figure_style import (BACKGROUND, BLUE, DARK_BLUE, GREY, LIGHT_BLUE, LIGHT_RED, MID_BLUE, MID_RED, MM, RED,
                           apply_style)

# fontTools reports harmless font-header notes while embedding fonts in the PDF
logging.getLogger("fontTools").setLevel(logging.ERROR)

INK = "#333333"        # text
LINE = "#4D4D4D"       # dark grey arrows and outlines
PALE = "#D1E5F0"       # RdBu light blue for faces
PALER = "#EAF2F8"
FONT = 7
# Channel groups in tensor order, with RdBu blue steps (static attributes lightest, being constant in time).
GROUPS = (("Discharge,", "fill flag (2)", 2, DARK_BLUE),
          ("Rainfall (2):", "morning, same day", 2, BLUE),
          ("Tmax, Tmin (2)", "", 2, MID_BLUE),
          ("Static", "attributes (5)", 5, LIGHT_BLUE),
          ("Soil moisture (2):", "0–10, 0–100 cm", 2, PALE))


def _canvas(width_mm, height_mm):
    apply_style()
    mpl.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                         "mathtext.bf": "Arial:bold", "mathtext.cal": "cmsy10", "font.size": FONT})
    figure = plt.figure(figsize=(width_mm * MM, height_mm * MM))
    ax = figure.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, width_mm), ylim=(0, height_mm), aspect="equal")
    ax.axis("off")
    return figure, ax


def _text(ax, x, y, s, size=FONT, color=INK, **kw):
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    return ax.text(x, y, s, fontsize=size, color=color, **kw)


def _arrow(ax, start, end, color=LINE, lw=0.6, style="-|>", size=5, ls="-", z=5):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=size, color=color, lw=lw,
                                 linestyle=ls, shrinkA=0, shrinkB=0, zorder=z))


def _dropout(ax, x, y):
    ax.plot(x, y, marker="x", ms=3.4, mew=0.9, color=RED, zorder=7)


def _flatten_arrow(ax, x, y, length=4.2, height=2.2):
    """Hollow arrow with stripes: a matrix flattened to a vector."""
    body = length * 0.6
    ax.add_patch(Polygon([(x, y - height / 4), (x + body, y - height / 4), (x + body, y - height / 2),
                          (x + length, y), (x + body, y + height / 2), (x + body, y + height / 4),
                          (x, y + height / 4)], closed=True, fc="white", ec=LINE, lw=0.4, zorder=4))
    for k in range(3):
        xs = x + 0.35 + k * 0.5
        ax.plot([xs, xs], [y - height / 4, y + height / 4], color=LINE, lw=0.4, zorder=5)


def _sparkline(ax, x, y, w, h, kind, color):
    """Small time-series icon for an input group."""
    s = np.linspace(0, 1, 40)
    if kind == 0:   # hydrograph: baseflow with two peaks
        v = 0.15 + 0.8 * np.exp(-((s - 0.3) / 0.06) ** 2) + 0.45 * np.exp(-((s - 0.72) / 0.08) ** 2)
    elif kind == 1:  # rainfall bars
        for xi, hi in zip((0.12, 0.28, 0.33, 0.6, 0.66, 0.85), (0.5, 0.9, 0.35, 0.7, 0.25, 0.45)):
            ax.add_patch(Rectangle((x + xi * w, y), 0.07 * w, hi * h, fc=color, ec="none", zorder=4))
        return
    elif kind == 2:  # temperature cycle
        v = 0.5 + 0.4 * np.sin(2 * np.pi * (s - 0.1))
    elif kind == 3:  # static attribute
        v = np.full_like(s, 0.5)
    else:            # soil moisture: slow rise and recession
        v = 0.2 + 0.6 * (1 - np.exp(-s / 0.25)) * np.exp(-np.clip(s - 0.55, 0, None) / 0.5)
    ax.plot(x + s * w, y + v * h, color=color if color != PALE else BLUE, lw=0.8, zorder=4,
            ls="--" if kind == 3 else "-")


def _cuboid(ax, x, y, nx, ny, nz, cell, depth, row_colors=None, edge=BLUE):
    """Gridded box: nx * ny front cells at (x, y), nz layers receding up and to the right."""
    w, h = nx * cell, ny * cell
    dx, dy = nz * depth[0], nz * depth[1]
    ax.add_patch(Polygon([(x, y + h), (x + w, y + h), (x + w + dx, y + h + dy), (x + dx, y + h + dy)],
                         closed=True, fc=PALER, ec=edge, lw=0.4, zorder=1))
    ax.add_patch(Polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                         closed=True, fc=PALE, ec=edge, lw=0.4, zorder=1))
    if row_colors is None:
        ax.add_patch(Rectangle((x, y), w, h, fc=PALE, ec=edge, lw=0.4, zorder=1))
    else:  # row r counted from the top
        for r, color in enumerate(row_colors):
            ax.add_patch(Rectangle((x, y + h - (r + 1) * cell), w, cell, fc=color, ec="none", alpha=0.55, zorder=1))
        ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=edge, lw=0.4, zorder=1.2))
    grid = dict(color=edge, lw=0.25, alpha=0.55, zorder=1.1)
    for i in range(1, nx):
        ax.plot([x + i * cell] * 2, [y, y + h], **grid)
        ax.plot([x + i * cell, x + i * cell + dx], [y + h, y + h + dy], **grid)
    for j in range(1, ny):
        ax.plot([x, x + w], [y + j * cell] * 2, **grid)
        ax.plot([x + w, x + w + dx], [y + j * cell, y + j * cell + dy], **grid)
    for k in range(1, nz):
        ox, oy = k * depth[0], k * depth[1]
        ax.plot([x + ox, x + w + ox], [y + h + oy] * 2, **grid)
        ax.plot([x + w + ox] * 2, [y + oy, y + h + oy], **grid)
    return w, h, dx, dy


def _stage_axis(ax, y, stages):
    """Double-headed arrows with stage names below them."""
    for (x0, x1), name in stages:
        _arrow(ax, (x0 + 0.6, y), (x1 - 0.6, y), style="<|-|>", size=3.5, lw=0.5)
        _text(ax, (x0 + x1) / 2, y - 1.6, name, va="top", linespacing=1.15)


def _vdots(ax, x, y, gap=1.3):
    for k in (-1, 0, 1):
        ax.plot(x, y + k * gap, marker="o", ms=1.4, color=LINE, zorder=4)


def _box(ax, x, y, w, h, lines, fc=PALER, ec=BLUE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc=fc, ec=ec, lw=0.5,
                                zorder=3))
    _text(ax, x + w / 2, y + h / 2, lines, linespacing=1.2, zorder=4)


def cnn_lstm_diagram(config, days=8, gauges=17, channels=13, kernel=3, seeds=8, passes=1000):
    """Full CNN-LSTM figure: inputs, tensor, convolution, flattening, LSTM, output (row 1) and MC Dropout (row 2)."""
    W, H = 190, 130
    figure, ax = _canvas(W, H)
    filters, units, dropout = config["filters"], config["units"], config["dropout"]
    positions = gauges - kernel + 1

    # ---- symbol legend (top) ----
    ly = 126
    _dropout(ax, 3, ly)
    _text(ax, 5, ly, f"Dropout ({dropout:g}), kept active in MC inference", ha="left")
    ax.add_patch(Rectangle((60, ly - 1.4), 3.2, 2.8, fc="none", ec=RED, lw=0.9))
    _text(ax, 64.5, ly, f"Kernel 1 × {kernel} × {channels}, one day", ha="left")
    _flatten_arrow(ax, 108, ly)
    _text(ax, 113.5, ly, "Flatten", ha="left")
    _arrow(ax, (127, ly + 0.9), (133, ly + 0.9), color=DARK_BLUE, lw=0.7, size=4)
    _arrow(ax, (127, ly - 0.9), (133, ly - 0.9), color=DARK_BLUE, lw=0.7, size=4, ls=(0, (2, 1.2)))
    _text(ax, 134.5, ly, "Hidden state $\\mathbf{h}_\\tau$ (solid), cell state $\\mathbf{c}_\\tau$ (dashed)",
          ha="left")

    # ---- (1) input data ----
    for k in range(gauges):
        ax.plot(3.2 + k * 1.6, 113, marker="^", ms=3.0, mew=0,
                color=RED if k == gauges - 1 else DARK_BLUE, zorder=4)
    _text(ax, 1.5, 117.2, f"{gauges} USGS gauges", ha="left")
    _text(ax, 1.5, 109.6, "upstream → outlet", ha="left")
    _text(ax, 1.5, 104.2, f"{channels} channels per day", ha="left")
    row_colors = []
    for g, (line1, line2, count, color) in enumerate(GROUPS):
        yc = 98 - g * 7.6
        ax.add_patch(Rectangle((1.5, yc - 2.4), 7.0, 4.8, fc="white", ec=color if color != PALE else BLUE, lw=0.5,
                               zorder=3))
        _sparkline(ax, 2.1, yc - 1.8, 5.8, 3.6, g, color)
        _text(ax, 10, yc, f"{line1}\n{line2}" if line2 else line1, ha="left", linespacing=1.15)
        row_colors += [color] * count

    # ---- (2) input tensor ----
    cell, depth = 1.38, (0.95, 0.68)
    x0, y0 = 38.5, 72
    w, h, dx, dy = _cuboid(ax, x0, y0, gauges, channels, days, cell, depth, row_colors=row_colors)
    k0 = 6
    kx, kw = x0 + k0 * cell, kernel * cell
    ax.add_patch(Polygon([(kx, y0 + h), (kx + kw, y0 + h), (kx + kw + depth[0], y0 + h + depth[1]),
                          (kx + depth[0], y0 + h + depth[1])], closed=True, fc="none", ec=RED, lw=0.9, zorder=3))
    ax.add_patch(Polygon([(kx + kw, y0), (kx + kw + depth[0], y0 + depth[1]), (kx + kw + depth[0], y0 + h + depth[1]),
                          (kx + kw, y0 + h)], closed=True, fc="none", ec=RED, lw=0.9, zorder=3))
    ax.add_patch(Rectangle((kx, y0), kw, h, fc="none", ec=RED, lw=0.9, zorder=3))
    _arrow(ax, (kx, y0 - 1.6), (kx + kw + 5, y0 - 1.6), color=RED, style="<|-|>", size=3.5, lw=0.6)
    _text(ax, x0 + w / 2, y0 - 3.6, f"Gauge $j$ ({gauges})", va="top")
    _text(ax, x0 - 1.2, y0 + h / 2, f"Channel $c$ ({channels})", rotation=90, ha="right")
    _text(ax, x0 + w + dx + 0.6, y0 + h + dy + 0.6, f"Day $\\tau$ ({days})", ha="right", va="bottom")
    _text(ax, x0 + w / 2 - 2, y0 + h + dy + 6.2, "$\\mathbf{X}_t$")
    _text(ax, x0 + w / 2 - 2, y0 + h + dy + 2.6, f"{days} × {gauges} × {channels}")

    # ---- (3) convolution output ----
    x1, y1 = 78, 70
    w1, h1, dx1, dy1 = _cuboid(ax, x1, y1, positions, 16, days, cell, depth)
    out_row = 3  # one output cell: position k0, one filter
    cx, cy = x1 + k0 * cell, y1 + h1 - (out_row + 1) * cell
    ax.add_patch(Rectangle((cx, cy), cell, cell, fc=RED, ec=RED, lw=0.6, zorder=3))
    for px, py in ((kx, y0 + h), (kx + kw, y0 + h), (kx, y0), (kx + kw, y0)):
        ax.plot([px, cx + cell / 2], [py, cy + cell / 2], color=RED, lw=0.5, ls=(0, (2.2, 1.6)), zorder=2)
    _text(ax, x1 + w1 / 2, y1 - 3.6, f"Position $j$ ({positions})", va="top")
    _text(ax, x1 - 1.0, y1 + 4.6, f"Filter $f$\n({filters})", rotation=90, ha="right", linespacing=1.1)
    _text(ax, x1 + w1 + dx1 + 0.6, y1 + h1 + dy1 + 0.6, f"Day $\\tau$ ({days})", ha="right", va="bottom")
    _text(ax, x1 + w1 / 2 - 2, y1 + h1 + dy1 + 6.2, f"Conv 1 × {kernel}, ReLU")
    _text(ax, x1 + w1 / 2 - 2, y1 + h1 + dy1 + 2.6, f"{days} × {positions} × {filters}")

    # ---- (4) flatten per day and (5) two LSTM layers unrolled over the window (top = t-7) ----
    rows = [("$t-7$", 111), ("$t-6$", 101), (None, 92), ("$t-1$", 83), ("$t$", 73)]
    x_lab, x_slice, x_bar, bar_w = 114.5, 118.6, 127.2, 8.0
    l1, l2, bw, bh = 140.0, 157.0, 11.5, 5.4
    bracket = 116.2
    ax.plot([bracket, bracket], [rows[-1][1], rows[0][1]], color=LINE, lw=0.5, zorder=2)
    _arrow(ax, (x1 + w1 + dx1 + 0.3, 78.0), (bracket, 78.0))
    _dropout(ax, (x1 + w1 + dx1 + bracket) / 2 + 0.6, 78.0)
    for label, yc in rows:
        if label is None:
            for xx in (x_slice + 2, x_bar + bar_w / 2, l1 + bw / 2, l2 + bw / 2):
                _vdots(ax, xx, yc)
            continue
        _text(ax, x_lab - 3.4, yc, label, ha="left")
        ax.plot([bracket, x_slice], [yc, yc], color=LINE, lw=0.5, zorder=2)
        ax.add_patch(Rectangle((x_slice, yc - 2.0), 4.0, 4.0, fc=PALE, ec=BLUE, lw=0.4, zorder=3))
        for q in (1, 2, 3):
            ax.plot([x_slice + q, x_slice + q], [yc - 2.0, yc + 2.0], color=BLUE, lw=0.25, zorder=3.1)
            ax.plot([x_slice, x_slice + 4.0], [yc - 2.0 + q, yc - 2.0 + q], color=BLUE, lw=0.25, zorder=3.1)
        _flatten_arrow(ax, x_slice + 4.3, yc, length=4.0, height=2.4)
        ax.add_patch(Rectangle((x_bar, yc - 0.8), bar_w, 1.6, fc=PALE, ec=BLUE, lw=0.4, zorder=3))
        for q in range(1, 8):
            ax.plot([x_bar + q, x_bar + q], [yc - 0.8, yc + 0.8], color=BLUE, lw=0.25, zorder=3.1)
        _arrow(ax, (x_bar + bar_w, yc), (l1, yc))
        for xb, fc, ink in ((l1, LIGHT_BLUE, DARK_BLUE), (l2, MID_BLUE, "white")):
            ax.add_patch(FancyBboxPatch((xb, yc - bh / 2), bw, bh, boxstyle="round,pad=0,rounding_size=1.0",
                                        fc=fc, ec=DARK_BLUE, lw=0.5, zorder=3))
            _text(ax, xb + bw / 2, yc, "LSTM", color=ink, zorder=4)
        _arrow(ax, (l1 + bw, yc), (l2, yc))
        _dropout(ax, (l1 + bw + l2) / 2, yc)
    # recurrence between consecutive days in each layer
    for (_, ya), (_, yb) in zip(rows[:-1], rows[1:]):
        for xb in (l1, l2):
            top, bottom = ya - bh / 2, yb + bh / 2
            if ya == 92:
                top = ya - 1.6
            if yb == 92:
                bottom = yb + 2.2
            _arrow(ax, (xb + bw / 2 - 2.2, top), (xb + bw / 2 - 2.2, bottom), color=DARK_BLUE, lw=0.6, size=3.5)
            _arrow(ax, (xb + bw / 2 + 2.2, top), (xb + bw / 2 + 2.2, bottom), color=DARK_BLUE, lw=0.6, size=3.5,
                   ls=(0, (2, 1.2)))
    _text(ax, x_slice + 2, rows[0][1] + 4.3, f"{positions} × {filters}")
    _text(ax, x_bar + bar_w / 2, rows[-1][1] - 3.6, f"$\\mathbf{{e}}_\\tau$ ({positions * filters:,})", va="top")
    _text(ax, l1 + bw / 2, rows[0][1] + 4.3, f"Layer 1 ({units})")
    _text(ax, l2 + bw / 2, rows[0][1] + 4.3, f"Layer 2 ({units})")

    # ---- (6) dense output from the last day ----
    yo, xo = rows[-1][1], 181.5
    _arrow(ax, (l2 + bw, yo), (xo - 2.2, yo))
    _dropout(ax, (l2 + bw + xo - 2.2) / 2, yo)
    ax.add_patch(Circle((xo, yo), 2.2, fc=RED, ec=RED, zorder=4))
    _text(ax, xo, yo + 3.2, "Dense (1)", va="bottom")
    _text(ax, xo, yo - 3.2, "$\\hat{y}_{t+h}$", va="top", color=RED, size=8)

    _stage_axis(ax, 60.5, [((0, 37), "Input data"), ((37, 77), "Input tensor"),
                            ((77, 113), "Convolution along\ngauge axis"), ((113, 138), "Flatten\nper day"),
                            ((138, 172), "Stacked LSTM"), ((172, 190), "Dense\noutput")])

    # ---- (7) MC Dropout inference (row 2) ----
    for k in range(seeds - 1, -1, -1):
        ax.add_patch(FancyBboxPatch((2 + 0.8 * k, 22 + 0.8 * k), 17, 9, boxstyle="round,pad=0,rounding_size=1.0",
                                    fc=MID_BLUE if k == 0 else PALE, ec=DARK_BLUE, lw=0.4, zorder=3 - k * 0.01))
    _text(ax, 10.5, 26.5, "CNN-LSTM", color="white", zorder=4)
    _text(ax, 13.5, 19.6, f"{seeds} seeds, $s$ = 1, …, {seeds}", va="top")
    upper, lower = 41.0, 25.0
    _arrow(ax, (25.5, 34.5), (31, upper))
    _arrow(ax, (25.5, 27.0), (31, lower))
    _box(ax, 31, upper - 4, 31, 8, "Dropout off\n1 pass per seed")
    _box(ax, 31, lower - 4, 31, 8, f"Dropout on\n{passes:,} passes per seed", fc="white", ec=RED)
    _arrow(ax, (62, upper), (67, upper))
    _arrow(ax, (62, lower), (67, lower))
    _box(ax, 67, upper - 4, 31, 8, f"{seeds} deterministic\nforecasts")
    _box(ax, 67, lower - 4, 31, 8, "+ noise $\\varepsilon \\sim \\mathcal{N}(0, \\sigma_s^2)$\nback-transform to m³/s",
         fc="white", ec=RED)
    _arrow(ax, (98, upper), (103, upper))
    _arrow(ax, (98, lower), (103, lower))
    _box(ax, 103, upper - 4, 29, 8, f"Mean of {seeds}\n= point forecast")
    _box(ax, 103, lower - 4, 29, 8, f"{seeds} × {passes:,} =\n{seeds * passes:,} samples", fc="white", ec=RED)

    rng = np.random.default_rng(7)
    sample = rng.lognormal(mean=0.0, sigma=0.32, size=seeds * passes)
    lower_q, upper_q = np.percentile(sample, (2.5, 97.5))
    point = np.exp(0.02)
    hx, hy, hw, hh = 142, 17, 46, 21
    inset = figure.add_axes((hx / W, hy / H, hw / W, hh / H))
    inset.patch.set_alpha(0)
    inset.hist(sample, bins=40, color=LIGHT_BLUE, edgecolor="white", linewidth=0.25)
    inset.axvspan(lower_q, upper_q, color=BACKGROUND, zorder=0)
    inset.set(xlim=(0.3, 2.6), ylim=(0, inset.get_ylim()[1]), xticks=[], yticks=[])
    inset.spines[["left", "top", "right"]].set_visible(False)
    inset.spines["bottom"].set_color(LINE)
    to_mm = lambda value: hx + hw * (value - 0.3) / 2.3
    x_point, x_low, x_high = to_mm(point), to_mm(lower_q), to_mm(upper_q)
    inset.axvline(point, color=RED, lw=0.9, zorder=5)
    inset.plot(point, 0, marker="o", ms=3.6, color=RED, clip_on=False, zorder=6)
    ax.plot([x_point, x_point], [hy + hh, upper], color=RED, lw=0.9, zorder=6)
    _arrow(ax, (132, upper), (x_point - 0.3, upper))
    _text(ax, (132 + x_point) / 2, upper + 0.9, "$\\hat{y}_{t+h}$", va="bottom", color=RED, size=8)
    _arrow(ax, (132, lower), (hx - 0.5, lower))
    _text(ax, 189.5, upper + 3.4, "Pooled samples (m³/s)", ha="right")
    _text(ax, hx + hw - 0.5, hy + hh - 1.5, "Schematic", ha="right", va="top", color=GREY, style="italic")
    _arrow(ax, (x_low, hy - 1.8), (x_high, hy - 1.8), color=RED, style="<|-|>", size=3.5)
    _text(ax, (x_low + x_high) / 2, hy - 3.2, "95% interval: 2.5th–97.5th percentile", va="top")
    _stage_axis(ax, 9.5, [((0, 190), "MC Dropout inference")])
    return figure


def lstm_cell_diagram():
    """One LSTM cell with forget, input, and output gates, in the notation of the notebook equations."""
    W, H = 90, 58
    figure, ax = _canvas(W, H)
    ax.add_patch(FancyBboxPatch((15, 8), 60, 42, boxstyle="round,pad=0,rounding_size=2", fc=PALER, ec=LINE, lw=0.6,
                                zorder=0))
    yc, yb, yg = 42, 14, 25  # cell-state line, input bus, gate row
    xf, xi, xg, xo = 24, 36, 47, 58
    xmul_f, xadd, xmul_i, xtanh = xf, xg, (xi + xg) / 2, 68

    def node(x, y, s, fc="white", ec=LINE, r=2.4):
        ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=0.6, zorder=4))
        _text(ax, x, y, s, size=9, zorder=5)

    def gate(x, y, s, act, fc, ec, label):
        ax.add_patch(FancyBboxPatch((x - 3.6, y - 2.4), 7.2, 4.8, boxstyle="round,pad=0,rounding_size=1.0",
                                    fc=fc, ec=ec, lw=0.6, zorder=4))
        _text(ax, x, y, act, zorder=5, color="white" if fc in (MID_BLUE, MID_RED) else INK)
        _text(ax, x - 4.0, y + 3.6, label, ha="right", va="center")

    # cell-state line
    ax.plot([11, 79], [yc, yc], color=DARK_BLUE, lw=1.2, zorder=1)
    _text(ax, 6, yc, "$\\mathbf{c}_{\\tau-1}$")
    _text(ax, 84, yc, "$\\mathbf{c}_{\\tau}$")
    _arrow(ax, (77, yc), (79.5, yc), color=DARK_BLUE, lw=1.2)
    node(xmul_f, yc, "×")
    node(xadd, yc, "+")
    # input bus: [h_{tau-1}; e_tau]
    ax.plot([11, xo], [yb, yb], color=LINE, lw=0.8, zorder=1)
    _text(ax, 6, yb, "$\\mathbf{h}_{\\tau-1}$")
    ax.plot([19, 19], [2.5, yb], color=LINE, lw=0.8, zorder=1)
    _text(ax, 24, 3.6, "$\\mathbf{e}_{\\tau}$")
    ax.plot(19, yb, marker="o", ms=2.2, color=LINE, zorder=2)
    for x in (xf, xi, xg, xo):
        _arrow(ax, (x, yb), (x, yg - 2.4))
    for x, act, fc, ec, name in ((xf, "σ", LIGHT_BLUE, DARK_BLUE, "$\\mathbf{f}_\\tau$"),
                                 (xi, "σ", LIGHT_BLUE, DARK_BLUE, "$\\mathbf{i}_\\tau$"),
                                 (xg, "tanh", MID_RED, RED, "$\\tilde{\\mathbf{c}}_\\tau$"),
                                 (xo, "σ", LIGHT_BLUE, DARK_BLUE, "$\\mathbf{o}_\\tau$")):
        gate(x, yg, "", act, fc, ec, name)
    # forget path
    _arrow(ax, (xf, yg + 2.4), (xmul_f, yc - 2.4))
    # input gate times candidate, added to the cell state
    node(xmul_i, 33.5, "×")
    ax.plot([xi, xi, xmul_i - 2.4], [yg + 2.4, 33.5, 33.5], color=LINE, lw=0.6, zorder=2)
    ax.plot([xg, xg, xmul_i + 2.4], [yg + 2.4, 33.5, 33.5], color=LINE, lw=0.6, zorder=2)
    _arrow(ax, (xmul_i, 35.9), (xadd - 1.7, yc - 1.7))
    # output: tanh(c) times o
    ax.plot([xtanh, xtanh], [yc, 36], color=DARK_BLUE, lw=0.8, zorder=1)
    ax.add_patch(FancyBboxPatch((xtanh - 3.6, 31.6), 7.2, 4.4, boxstyle="round,pad=0,rounding_size=1.0",
                                fc="white", ec=RED, lw=0.6, zorder=4))
    _text(ax, xtanh, 33.8, "tanh", zorder=5)
    node(xtanh, yg, "×")
    _arrow(ax, (xtanh, 31.6), (xtanh, yg + 2.4))
    _arrow(ax, (xo + 3.6, yg), (xtanh - 2.4, yg))
    ax.plot([xtanh, xtanh], [yg - 2.4, yb], color=LINE, lw=0.8, zorder=1)
    ax.plot([xtanh, 79], [yb, yb], color=LINE, lw=0.8, zorder=1)
    _arrow(ax, (77, yb), (79.5, yb), lw=0.8)
    _text(ax, 84, yb, "$\\mathbf{h}_{\\tau}$")
    _text(ax, 45, 46.5, "LSTM cell (one layer, one day $\\tau$)", color=INK)
    _text(ax, 40, yb - 2.6, "$[\\mathbf{h}_{\\tau-1}; \\mathbf{e}_\\tau]$", va="top")
    return figure
