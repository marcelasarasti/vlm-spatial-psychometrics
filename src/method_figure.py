"""Illustrated flowchart of the study (standard symbols + real material from the study).

Symbols: ovals (start/end), rectangles (operations), diamond (decision, Yes/No), document
(records), cylinder (database), circle (connector), arrows (flow). Illustrations: real scenes,
the real prompt, real model outputs and fitted curves, and a screenshot of the human study.

Usage:
    python src/method_figure.py --scenes data/scenes --results results --ui human_ui.png --out method
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path

sys.path.insert(0, os.path.dirname(__file__))

INK = "#0f172a"
NAVY, NAVY_D = "#1e3a8a", "#172554"
OP_EC = "#1e3a8a"
DB_F, DB_E, DB_T = "#0f766e", "#0b5550", "#14b8a6"
DOC_F, DOC_E = "#6d28d9", "#4c1d95"
DEC_F, DEC_E = "#f59e0b", "#b45309"
CON_F, CON_E = "#ea580c", "#9a3412"
ARROW = "#334155"
RED, GREEN = "#c0392b", "#1e8449"
COLORS = {"red": (220, 40, 40), "blue": (40, 90, 220), "green": (40, 160, 70), "orange": (245, 140, 20),
          "purple": (140, 60, 180), "yellow": (235, 200, 30)}
BG = {"white": (255, 255, 255), "lightgray": (225, 225, 225)}
FS = 6.3


def rgb(c):
    return tuple(v / 255 for v in c)


def anchors(cx, cy, w, h):
    return dict(l=(cx - w / 2, cy), r=(cx + w / 2, cy), t=(cx, cy + h / 2), b=(cx, cy - h / 2))


def txt(ax, x, y, s, size=FS, color=INK, weight="normal", style="normal", ha="center", va="center"):
    ax.text(x, y, s, ha=ha, va=va, fontsize=size, color=color, linespacing=1.2, fontweight=weight, fontstyle=style)


def op(ax, cx, cy, w, h, s):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.5",
                                fc="white", ec=OP_EC, lw=1.1))
    txt(ax, cx, cy, s)
    return anchors(cx, cy, w, h)


def term(ax, cx, cy, w, h, s):
    ax.add_patch(Ellipse((cx, cy), w, h, fc=NAVY, ec=NAVY_D, lw=1.0))
    txt(ax, cx, cy, s, color="white", weight="bold")
    return anchors(cx, cy, w, h)


def decision(ax, cx, cy, w, h, s):
    ax.add_patch(Polygon([(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)],
                         fc=DEC_F, ec=DEC_E, lw=1.0))
    txt(ax, cx, cy, s, weight="bold")
    return anchors(cx, cy, w, h)


def document(ax, cx, cy, w, h, s):
    x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
    a = 0.13 * h
    verts = [(x0, y1), (x1, y1), (x1, y0 + a), (x1 - w * 0.25, y0 - a), (cx, y0 + a * 0.2),
             (x0 + w * 0.25, y0 + a * 1.4), (x0, y0 + a), (x0, y1)]
    codes = [Path.MOVETO, Path.LINETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.CURVE3, Path.CURVE3,
             Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), fc=DOC_F, ec=DOC_E, lw=1.0))
    txt(ax, cx, cy + a * 0.6, s, color="white", weight="bold")
    return anchors(cx, cy, w, h)


def database(ax, cx, cy, w, h, s):
    eh = 0.26 * h
    x0, x1 = cx - w / 2, cx + w / 2
    yb, yt = cy - h / 2 + eh / 2, cy + h / 2 - eh / 2
    ax.add_patch(Ellipse((cx, yb), w, eh, fc=DB_F, ec=DB_E, lw=1.0))
    ax.add_patch(Rectangle((x0, yb), w, yt - yb, fc=DB_F, ec="none"))
    ax.plot([x0, x0], [yb, yt], color=DB_E, lw=1.0); ax.plot([x1, x1], [yb, yt], color=DB_E, lw=1.0)
    ax.add_patch(Ellipse((cx, yt), w, eh, fc=DB_T, ec=DB_E, lw=1.0))
    txt(ax, cx, cy - eh * 0.3, s, color="white", weight="bold")
    return anchors(cx, cy, w, h)


def connector(ax, cx, cy, r, s):
    ax.add_patch(Circle((cx, cy), r, fc=CON_F, ec=CON_E, lw=1.0))
    txt(ax, cx, cy, s, color="white", weight="bold")
    return anchors(cx, cy, 2 * r, 2 * r)


def arrow(ax, pts, text=None, tpos=0, dx=0.0, dy=0.8, color=ARROW, ls="-", lw=1.0):
    for (x0, y0), (x1, y1) in zip(pts[:-2], pts[1:-1]):
        ax.plot([x0, x1], [y0, y1], color=color, lw=lw, ls=ls)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=7.5, lw=lw, color=color,
                                 linestyle=ls, shrinkA=0, shrinkB=0))
    if text:
        (x0, y0), (x1, y1) = pts[tpos], pts[tpos + 1]
        ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, text, ha="center", va="bottom", fontsize=6.2,
                color=INK, fontweight="bold")


def link(ax, p, q):
    """Dotted connector between an illustration and its symbol."""
    ax.plot([p[0], q[0]], [p[1], q[1]], ls=(0, (1.2, 1.2)), lw=0.6, color="#94a3b8")


def scene(ax, r, x, y, s):
    W = r.image_size
    ax.add_patch(Rectangle((x, y), s, s, fc=rgb(BG[r.background]), ec="#64748b", lw=0.5))

    def shp(kind, cx, cy, size, col):
        X, Y, h = x + cx / W * s, y + s - cy / W * s, size / W * s / 2
        kw = dict(fc=rgb(COLORS[col]), ec="#111", lw=0.3)
        if kind == "circle":
            ax.add_patch(Circle((X, Y), h, **kw))
        elif kind == "square":
            ax.add_patch(Rectangle((X - h, Y - h), 2 * h, 2 * h, **kw))
        else:
            ax.add_patch(Polygon([(X, Y + h), (X - h, Y - h), (X + h, Y - h)], **kw))
    rc, rs = r.reference.split(); tc, ts = r.target.split()
    shp(rs, r.ref_x, r.ref_y, r.ref_size_px, rc)
    shp(ts, r.target_x, r.target_y, r.target_size_px, tc)


def inset(fig, ax, x, y, w, h):
    """Axes placed in data coordinates of the main axes."""
    X0, Y0 = ax.transData.transform((x, y))
    X1, Y1 = ax.transData.transform((x + w, y + h))
    inv = fig.transFigure.inverted()
    (a, b), (c, d) = inv.transform((X0, Y0)), inv.transform((X1, Y1))
    return fig.add_axes([a, b, c - a, d - b])


def real_curves(results):
    from analyze import logistic
    from report import curve_params, human_quality, load, spatial
    m, h = load(results)
    hq = human_quality(h)
    inc = h[h.session_id.isin(hq[hq.status == "included"].session_id)]
    q = spatial(m)
    q = q[(q.model == "Qwen2.5-VL-3B") & (q.scene_set == "fine_512") & (q.qtype == "positive")]
    hs = spatial(inc)
    hs = hs[(hs.scene_set == "fine_512") & (hs.qtype == "positive")]
    return q, hs, curve_params, logistic


PALETTES = {
    "strong": dict(NAVY="#1e3a8a", NAVY_D="#172554", OP_EC="#1e3a8a", DB_F="#0f766e", DB_E="#0b5550", DB_T="#14b8a6",
                   DOC_F="#6d28d9", DOC_E="#4c1d95", DEC_F="#f59e0b", DEC_E="#b45309", CON_F="#ea580c", CON_E="#9a3412"),
    "blue": dict(NAVY="#1e3a8a", NAVY_D="#172554", OP_EC="#1e3a8a", DB_F="#2563eb", DB_E="#1e3a8a", DB_T="#60a5fa",
                 DOC_F="#3b82f6", DOC_E="#1e3a8a", DEC_F="#fbbf24", DEC_E="#b45309", CON_F="#1e3a8a", CON_E="#172554"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="data/scenes")
    ap.add_argument("--results", default="results")
    ap.add_argument("--ui", required=True, help="screenshot of the human study interface")
    ap.add_argument("--out", default="method")
    ap.add_argument("--palette", default="blue", choices=list(PALETTES))
    args = ap.parse_args()
    globals().update(PALETTES[args.palette])
    sc = pd.read_csv(f"{args.scenes}/scenes.csv").set_index("scene_id")

    fig = plt.figure(figsize=(7.16, 3.6))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 143.2); ax.set_ylim(0, 72); ax.axis("off")

    # ======================= (a) diagnostic protocol
    ax.text(0.8, 71.4, "(a) Diagnostic protocol", fontsize=7.4, fontweight="bold", color=INK, va="top")
    y = 36.5
    s0 = term(ax, 6.2, y, 10, 6.6, "Start")
    s1 = op(ax, 25, y, 20, 10, "Generate scenes\nwith known\ndisplacement $d$")
    s2 = database(ax, 44.5, y, 13, 12.5, "Scenes +\ngeometry")
    s3 = op(ax, 64, y, 19, 10, "Ask the VLM\nthe question and\nits complement")
    s4 = document(ax, 83.2, y, 13, 10, "$p_{yes}$ and\nanswers")
    s5 = op(ax, 102.5, y, 19, 10, "Fit psychometric\ncurve: $d_{50}$,\nwidth, floor")
    s6 = op(ax, 122, y, 17.5, 10, "Compare with\nhumans;\ntest H1–H3")
    s7 = connector(ax, 139.7, y, 2.6, "A")
    for a, b in ((s0, s1), (s1, s2), (s2, s3), (s3, s4), (s4, s5), (s5, s6), (s6, s7)):
        arrow(ax, [a["r"], b["l"]])
    hum = document(ax, 122, 48.5, 19, 6.4, "Human answers")
    arrow(ax, [hum["b"], s6["t"]])
    txt(ax, 64, 29.6, "+ controls: recognition, no image,\nwording, Spanish, 4-bit", size=5.4, color="#475569", va="top")

    # ---- illustrations (real material)
    iy, ih = 53.5, 13.5
    # scenes
    picks = ["h_v00_d-0.1750", "h_v00_d+0.0000", "h_v00_d+0.1750"]
    for k, sid in enumerate(picks):
        scene(ax, sc.loc[sid], 12.0 + k * 9.0, iy + 3.0, 8.2)
    for k, lab in enumerate(["d<0", "d=0", "d>0"]):
        txt(ax, 12.0 + k * 9.0 + 4.1, iy + 1.5, lab, size=5.2, color="#475569")
    link(ax, (25, iy), s1["t"])
    # prompt
    ax.add_patch(FancyBboxPatch((53.5, iy + 1.5), 21, ih - 2.5, boxstyle="round,pad=0,rounding_size=0.8",
                                fc="#eef2ff", ec="#6366f1", lw=0.7))
    txt(ax, 64, iy + 1.5 + (ih - 2.5) / 2,
        "“From the viewer's point of\nview, is the green square to\nthe right of the yellow\ncircle? Answer yes or no.”",
        size=5.0, style="italic")
    link(ax, (64, iy + 1.5), s3["t"])
    # screenshot of the human study
    ui = plt.imread(args.ui)
    hpx, wpx = ui.shape[:2]
    sh = 16.5
    sw = sh * wpx / hpx * (72 / 3.6) / (143.2 / 7.16)
    a3 = inset(fig, ax, 122 - sw / 2, 53.3, sw, sh)
    a3.imshow(ui); a3.set_xticks([]); a3.set_yticks([])
    for sp in a3.spines.values():
        sp.set_linewidth(0.5); sp.set_color("#64748b")
    link(ax, (122, 53.3), hum["t"])
    txt(ax, 122 + sw / 2 + 1.0, 61.5, "web study\n(N=13)", size=5.2, color="#475569", ha="left")

    # ======================= (b) decision rule
    ax.text(0.8, 25.0, "(b) Decision rule for integration", fontsize=7.4, fontweight="bold", color=INK, va="top")
    yb = 15.0
    c0 = connector(ax, 3.4, yb, 2.6, "A")
    t0 = term(ax, 22, yb, 15, 6.6, "Image + task")
    o1 = op(ax, 45, yb, 20, 8, "Ask the question\nand its complement")
    d1 = decision(ax, 72, yb, 22, 12, "Same answer\nto both?")
    o2 = op(ax, 106, yb, 22, 7, "Act on the answer")
    o3 = op(ax, 72, 3.4, 24, 6.2, "Geometric verification\n(depth, markers)")
    t1 = term(ax, 133, yb, 13, 6.6, "End")
    arrow(ax, [c0["r"], t0["l"]])
    arrow(ax, [t0["r"], o1["l"]])
    arrow(ax, [o1["r"], d1["l"]])
    arrow(ax, [d1["r"], o2["l"]], "No", dy=0.5)
    arrow(ax, [d1["b"], o3["t"]])
    ax.text(d1["b"][0] + 1.0, (d1["b"][1] + o3["t"][1]) / 2, "Yes", ha="left", va="center", fontsize=6.2,
            color=INK, fontweight="bold")
    arrow(ax, [o3["r"], (o2["b"][0], o3["r"][1]), o2["b"]])
    arrow(ax, [o2["r"], t1["l"]])

    for ext in ("pdf", "svg"):
        fig.savefig(f"{args.out}.{ext}", dpi=400)
    fig.savefig(f"{args.out}.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
