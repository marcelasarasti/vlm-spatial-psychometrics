"""Generate controlled two-object scenes with graded spatial displacements.

Each scene contains a fixed *reference* object and a movable *target* object.
The target is displaced along one axis (horizontal or vertical) in equal steps,
and the exact geometry of every scene is written to a CSV file.

Displacement convention (normalized by image size):
    horizontal: d = (x_target - x_reference) / W   -> d > 0 means "right of"
    vertical:   d = (y_reference - y_target) / H   -> d > 0 means "above"
(image coordinates have their origin at the top-left corner)

Object centres are bounding-box centres (for triangles the centroid lies h/3 lower).
A constant offset on the perpendicular axis (default 0.15) keeps both objects
visible at every step, including d = 0 (aligned centres), which is labelled
"ambiguous" and excluded from accuracy.

Usage:
    python src/generate_scenes.py --out data/scenes --variants 12
    # fine sweep near the boundary (step 0.005) for the resolution experiment
    python src/generate_scenes.py --out data/fine_512 --axes horizontal --variants 8 --dmax 0.1 --steps 41 --size 512
    # held-out confirmation set: new object combinations, both perpendicular signs per variant
    python src/generate_scenes.py --out data/conf --variants 12 --skip 12 --cross-perp
"""

import argparse
import csv
import itertools
import os
import random

import numpy as np
from PIL import Image, ImageDraw

COLORS = {
    "red": (220, 40, 40),
    "blue": (40, 90, 220),
    "green": (40, 160, 70),
    "orange": (245, 140, 20),
    "purple": (140, 60, 180),
    "yellow": (235, 200, 30),
}
SHAPES = ["circle", "square", "triangle"]
BACKGROUNDS = {"white": (255, 255, 255), "lightgray": (225, 225, 225)}


def draw_shape(draw, shape, cx, cy, size, color):
    """Draw a filled shape centred at (cx, cy) with side/diameter `size` (pixels)."""
    h = size / 2
    outline = (30, 30, 30)
    if shape == "circle":
        draw.ellipse([cx - h, cy - h, cx + h, cy + h], fill=color, outline=outline, width=2)
    elif shape == "square":
        draw.rectangle([cx - h, cy - h, cx + h, cy + h], fill=color, outline=outline, width=2)
    elif shape == "triangle":
        pts = [(cx, cy - h), (cx - h, cy + h), (cx + h, cy + h)]
        draw.polygon(pts, fill=color, outline=outline)
    else:
        raise ValueError(shape)


def boxes_overlap(c1, c2, s1, s2):
    """Axis-aligned bounding-box overlap test between two shapes."""
    return abs(c1[0] - c2[0]) < (s1 + s2) / 2 and abs(c1[1] - c2[1]) < (s1 + s2) / 2


def sample_variants(n, rng, skip=0):
    """Sample `n` distinct visual variants (object identities, sizes, background, reference jitter).
    `skip` discards the first variants of the same random sequence, so a held-out set built with
    the same seed never reuses an object combination of an earlier set."""
    combos = []
    for (tc, rc) in itertools.permutations(COLORS.keys(), 2):
        for ts, rs in itertools.product(SHAPES, SHAPES):
            combos.append((tc, ts, rc, rs))
    rng.shuffle(combos)
    variants = []
    for i, (tc, ts, rc, rs) in enumerate(combos[:skip + n]):
        variants.append({
            "variant": i,
            "target_color": tc, "target_shape": ts,
            "ref_color": rc, "ref_shape": rs,
            "target_size": rng.choice([0.07, 0.08, 0.09]),
            "ref_size": rng.choice([0.08, 0.09, 0.10]),
            "background": rng.choice(list(BACKGROUNDS.keys())),
            # small jitter of the reference position around the centre
            "ref_x": 0.5 + rng.uniform(-0.05, 0.05),
            "ref_y": 0.5 + rng.uniform(-0.05, 0.05),
            # side of the perpendicular offset alternates so the target is not always on the same side
            "perp_sign": 1 if i % 2 == 0 else -1,
        })
    return variants[skip:]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/scenes")
    ap.add_argument("--size", type=int, default=512, help="image side in pixels")
    ap.add_argument("--variants", type=int, default=12, help="visual variants per axis")
    ap.add_argument("--dmax", type=float, default=0.35, help="max normalized displacement")
    ap.add_argument("--steps", type=int, default=21, help="number of displacement levels (odd -> includes 0)")
    ap.add_argument("--axes", default="horizontal,vertical")
    ap.add_argument("--perp-offset", type=float, default=0.15,
                    help="constant separation on the perpendicular axis (normalized) so objects never overlap")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip", type=int, default=0,
                    help="skip the first N variants of the sequence (held-out set: --skip 12)")
    ap.add_argument("--cross-perp", action="store_true",
                    help="render every variant with both signs of the perpendicular offset (paired control)")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
    W = H = args.size
    levels = np.round(np.linspace(-args.dmax, args.dmax, args.steps), 4)
    variants = sample_variants(args.variants, rng, skip=args.skip)
    if args.cross_perp:  # same objects, colours, sizes and background on both sides
        crossed = []
        for v in variants:
            for sign in (1, -1):
                crossed.append({**v, "base_variant": v["variant"], "perp_sign": sign,
                                "variant": 2 * v["variant"] + (0 if sign == 1 else 1)})
        variants = crossed
    else:
        for v in variants:
            v["base_variant"] = v["variant"]

    rows, max_err = [], 0.0
    for axis in args.axes.split(","):
        for v in variants:
            for d in levels:
                rx, ry = v["ref_x"] * W, v["ref_y"] * H
                off = v["perp_sign"] * args.perp_offset
                if axis == "horizontal":
                    tx, ty = rx + d * W, ry + off * H
                else:  # vertical: positive d = above = smaller y
                    tx, ty = rx + off * W, ry - d * H
                ts, rs = v["target_size"] * W, v["ref_size"] * W

                img = Image.new("RGB", (W, H), BACKGROUNDS[v["background"]])
                dr = ImageDraw.Draw(img)
                draw_shape(dr, v["ref_shape"], rx, ry, rs, COLORS[v["ref_color"]])
                draw_shape(dr, v["target_shape"], tx, ty, ts, COLORS[v["target_color"]])

                scene_id = f"{axis[0]}_v{v['variant']:02d}_d{d:+.4f}"
                path = os.path.join(args.out, "images", scene_id + ".png")
                img.save(path)
                # geometry check: the rendered target centre must match the metadata
                if v["target_shape"] != "triangle":
                    arr = np.asarray(img).astype(int)
                    mask = (np.abs(arr - np.array(COLORS[v["target_color"]])).sum(-1) < 30)
                    ys, xs = np.nonzero(mask)
                    if len(xs):
                        err = max(abs((xs.min() + xs.max()) / 2 - tx), abs((ys.min() + ys.max()) / 2 - ty))
                        max_err = max(max_err, err)

                inside = (ts / 2 <= tx <= W - ts / 2) and (ts / 2 <= ty <= H - ts / 2)
                rows.append({
                    "scene_id": scene_id, "path": os.path.relpath(path, args.out),
                    "axis": axis, "variant": v["variant"], "base_variant": v["base_variant"],
                    "perp_sign": v["perp_sign"], "d": float(d),
                    "target": f"{v['target_color']} {v['target_shape']}",
                    "reference": f"{v['ref_color']} {v['ref_shape']}",
                    "target_x": round(tx, 2), "target_y": round(ty, 2),
                    "ref_x": round(rx, 2), "ref_y": round(ry, 2),
                    "target_size_px": round(ts, 2), "ref_size_px": round(rs, 2),
                    "background": v["background"],
                    "image_size": W,
                    "ambiguous": bool(abs(d) < 1e-9),  # centres aligned on the tested axis
                    "overlap": boxes_overlap((tx, ty), (rx, ry), ts, rs),
                    "in_frame": inside,
                })

    with open(os.path.join(args.out, "scenes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n_amb = sum(r["ambiguous"] for r in rows)
    n_ov = sum(r["overlap"] for r in rows)
    print(f"Wrote {len(rows)} scenes to {args.out} ({n_amb} ambiguous d=0, {n_ov} with overlap); "
          f"max rendered-vs-metadata centre error {max_err:.1f} px")


if __name__ == "__main__":
    main()
