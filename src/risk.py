"""Translate spatial answers into a robot-level risk curve.

Scenario: a robot receives an instruction such as "pick the object to the left
of the plate" and relies on the VLM to decide which object satisfies the
relation. For every separation |d| between target and reference we estimate
the probability that the VLM reports the wrong relation, averaging over both
directions (+d, -d), both question types and all visual variants.

Two estimates are reported:
    greedy_error   : fraction of wrong greedy answers
    expected_error : mean probability assigned to the wrong answer (from p_yes)

The "minimum safe separation" is the smallest |d| beyond which the expected
error stays below a tolerance (default 5% and 1%). It is also expressed in
pixels and, for a workspace of a given width, in centimetres.

Usage:
    python src/risk.py --results "results/*.csv" --out analysis --workspace-cm 60
"""

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load(patterns):
    files = sorted({f for p in patterns for f in glob.glob(p)})
    res = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if "scene_set" not in res:
        res["scene_set"] = "scenes"
    if "image_size" not in res:
        res["image_size"] = 512
    res["scene_set"] = res["scene_set"].fillna("scenes")
    res["image_size"] = res["image_size"].fillna(512).astype(int)
    res["ambiguous"] = res["ambiguous"].astype(str).str.lower() == "true"
    res = res[(res.condition == "image") & res.qtype.isin(["positive", "negative"]) & ~res.ambiguous].copy()
    res["p_correct"] = np.where(res["gt"] == "yes", res.p_yes, 1 - res.p_yes)
    res["wrong"] = (res.answer != res["gt"]).astype(float)
    res["sep"] = res.d.abs().round(4)
    return res


def safe_separation(curve, col, tol):
    """Smallest separation from which the error stays below `tol` for all larger separations."""
    c = curve.sort_values("sep")
    ok = (c[col] <= tol).values[::-1]
    if not ok[0]:
        return np.nan
    k = np.argmin(ok) if not ok.all() else len(ok)
    return c.sep.values[::-1][k - 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--workspace-cm", type=float, default=60.0,
                    help="physical width covered by the image, to express separations in cm")
    ap.add_argument("--tol", type=float, nargs="+", default=[0.05, 0.01])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    res = load(args.results)

    curves, rows = [], []
    for (model, sset, size, axis), g in res.groupby(["model", "scene_set", "image_size", "axis"]):
        c = g.groupby("sep").agg(expected_error=("p_correct", lambda x: 1 - x.mean()),
                                 greedy_error=("wrong", "mean"), n=("wrong", "size")).reset_index()
        c[["model", "scene_set", "image_size", "axis"]] = model, sset, size, axis
        curves.append(c)
        row = {"model": model, "scene_set": sset, "image_size": size, "axis": axis}
        for tol in args.tol:
            s = safe_separation(c, "expected_error", tol)
            row[f"safe_sep_{int(tol * 100)}pct"] = s
            row[f"safe_sep_{int(tol * 100)}pct_px"] = s * size if not np.isnan(s) else np.nan
            row[f"safe_sep_{int(tol * 100)}pct_cm"] = s * args.workspace_cm if not np.isnan(s) else np.nan
        rows.append(row)

    curves = pd.concat(curves, ignore_index=True)
    curves.to_csv(os.path.join(args.out, "risk_curves.csv"), index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(args.out, "risk_summary.csv"), index=False)

    for sset, gs in curves.groupby("scene_set"):
        fig, ax = plt.subplots(figsize=(3.5, 2.4))
        for (model, size, axis), g in gs.groupby(["model", "image_size", "axis"]):
            label = f"{str(model).split('/')[-1]} ({axis[:4]}.)"
            if gs.image_size.nunique() > 1:
                label += f" {size}px"
            ax.plot(g.sep, g.expected_error, marker="o", ms=2.5, lw=1, label=label)
        for tol in args.tol:
            ax.axhline(tol, color="gray", ls=":", lw=0.8)
        ax.set_xlabel("Separation $|d|$ (fraction of image width)", fontsize=8)
        ax.set_ylabel("P(wrong relation)")
        top = ax.secondary_xaxis("top", functions=(lambda x: x * args.workspace_cm,
                                                   lambda x: x / args.workspace_cm))
        top.set_xlabel(f"Separation in a {args.workspace_cm:.0f} cm workspace (cm)", fontsize=7)
        ax.set_ylim(0, 0.55)
        ax.legend(fontsize=5.5)
        fig.tight_layout()
        name = "risk" if sset == "scenes" else f"risk_{sset}"
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(args.out, f"{name}.{ext}"), dpi=300)
        plt.close(fig)

    pd.set_option("display.width", 200)
    print(summary.round(3).to_string(index=False))
    print(f"\nWrote risk curves, summary and figures to {args.out}/")


if __name__ == "__main__":
    main()
