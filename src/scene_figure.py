"""Vector figure with example scenes, redrawn from the exact geometry in scenes.csv.

Usage:
    python src/scene_figure.py --scenes data/scenes --out paper/figures/scenes
writes scenes.pdf (for LaTeX) and scenes.svg.
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Circle, Polygon, Rectangle

COLORS = {"red": (220, 40, 40), "blue": (40, 90, 220), "green": (40, 160, 70), "orange": (245, 140, 20),
          "purple": (140, 60, 180), "yellow": (235, 200, 30)}
BACKGROUNDS = {"white": (255, 255, 255), "lightgray": (225, 225, 225)}


def rgb(c):
    return tuple(v / 255 for v in c)


def shape(ax, kind, cx, cy, size, colour):
    h = size / 2
    kw = dict(facecolor=rgb(COLORS[colour]), edgecolor=rgb((30, 30, 30)), linewidth=0.4)
    if kind == "circle":
        ax.add_patch(Circle((cx, cy), h, **kw))
    elif kind == "square":
        ax.add_patch(Rectangle((cx - h, cy - h), size, size, **kw))
    else:  # triangle, same vertices as the generator
        ax.add_patch(Polygon([(cx, cy - h), (cx - h, cy + h), (cx + h, cy + h)], closed=True, **kw))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="data/scenes")
    ap.add_argument("--out", default="scenes")
    ap.add_argument("--picks", nargs="+",
                    default=["h_v00_d-0.1750", "h_v00_d+0.0000", "h_v00_d+0.1750", "v_v01_d-0.1750", "v_v01_d+0.1750"])
    args = ap.parse_args()
    sc = pd.read_csv(f"{args.scenes}/scenes.csv").set_index("scene_id")
    fig, axs = plt.subplots(1, len(args.picks), figsize=(3.5, 1.05))  # IEEE column width, no rescaling
    for ax, sid in zip(axs, args.picks):
        r = sc.loc[sid]
        W = r.image_size
        ax.add_patch(Rectangle((0, 0), W, W, facecolor=rgb(BACKGROUNDS[r.background]), edgecolor="0.6", linewidth=0.6))
        rc, rs = r.reference.split()
        tc, ts = r.target.split()
        shape(ax, rs, r.ref_x, r.ref_y, r.ref_size_px, rc)
        shape(ax, ts, r.target_x, r.target_y, r.target_size_px, tc)
        ax.set_xlim(-2, W + 2); ax.set_ylim(W + 2, -2)  # image coordinates: y grows downwards
        ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(f"{r.axis}\n$d={r.d:+.3f}$", fontsize=6.5, pad=2, linespacing=1.1)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.74, bottom=0.02, wspace=0.08)
    for ext in ("pdf", "svg"):
        fig.savefig(f"{args.out}.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    main()
