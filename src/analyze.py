"""Analyse VLM spatial answers: transition curves and reliability metrics.

Reads one or more result CSV files produced by run_vlm.py and writes:
    <out>/metrics.csv             one row per model x axis x question type
    <out>/metrics_table.tex       LaTeX table ready for the paper
    <out>/curves_<axis>.pdf/.png  transition curves (mean p_yes vs displacement)

Transition model (fitted to the continuous p_yes values):
    P(yes | d) = 1 / (1 + exp(-k (d - b)))
    b      : decision boundary (point of subjective equality); ideal value 0
    k      : sensitivity (slope); larger = sharper transition
    width  : 4.394 / k = displacement range between 10% and 90% of the transition
    g, l   : floor (P(yes) when the relation is clearly false) and lapse
             (1 - P(yes) when it is clearly true); the fitted curve is
             g + (1 - g - l) / (1 + exp(-k (d - b)))
Confidence intervals come from a bootstrap over visual variants.
For the negative question (left/below), d is mirrored so that every curve
should rise from "no" to "yes" as the queried relation becomes true.

Usage:
    python src/analyze.py --results results/*.csv --out analysis
"""

import argparse
import glob
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

warnings.filterwarnings("ignore", category=RuntimeWarning)
K_MAX = 500.0  # upper bound on the slope; fits that hit it are reported as "step-like"


def logistic(d, b, k, g=0.0, l=0.0):
    """Psychometric curve with floor g (guess rate) and lapse l: g + (1-g-l) / (1 + exp(-k (d - b)))."""
    return g + (1.0 - g - l) / (1.0 + np.exp(-k * (d - b)))


def fit_curve(d, p, full=False):
    """Weighted least-squares fit of the 4-parameter psychometric curve to the mean
    P(yes) at each displacement (works for model probabilities and for 0/1 human answers).
    Returns (b, k) or, with full=True, (b, k, g, l); NaNs if the fit fails."""
    df = pd.DataFrame({"d": d, "p": p}).groupby("d").p.agg(["mean", "size"]).reset_index()
    try:
        params, _ = curve_fit(logistic, df.d.values, df["mean"].values, p0=[0.0, 20.0, 0.02, 0.02],
                              sigma=1 / np.sqrt(df["size"].values),
                              bounds=([-0.5, 0.0, 0.0, 0.0], [0.5, K_MAX, 0.5, 0.5]), maxfev=4000)
        return tuple(params) if full else tuple(params[:2])
    except Exception:
        return (np.nan,) * (4 if full else 2)


def bootstrap_fit(df, n_boot=500, seed=0):
    """Bootstrap over variants: resample whole variants with replacement."""
    rng = np.random.default_rng(seed)
    variants = df.variant.unique()
    groups = {v: g for v, g in df.groupby("variant")}
    bs, ks = [], []
    for _ in range(n_boot):
        sample = pd.concat([groups[v] for v in rng.choice(variants, len(variants))])
        b, k = fit_curve(sample.d_eff.values, sample.p_yes.values)
        bs.append(b)
        ks.append(k)
    return np.array(bs), np.array(ks)


def ci(x):
    x = x[~np.isnan(x)]
    if len(x) < 10:
        return (np.nan, np.nan)
    return tuple(np.percentile(x, [2.5, 97.5]))


def monotonicity_violations(g):
    """Fraction of adjacent displacement steps (within a variant) where the greedy
    answer goes from 'yes' back to 'no' although the relation becomes more true."""
    viol, total = 0, 0
    for _, v in g.sort_values("d_eff").groupby("variant"):
        a = (v.answer == "yes").astype(int).values
        diffs = np.diff(a)
        viol += int((diffs < 0).sum())
        total += len(diffs)
    return viol / total if total else np.nan


def mirror_metrics(g):
    """Pairs (variant, +d, -d): does the answer flip, and are both answers correct?"""
    g = g[~g.ambiguous]
    flips, both_ok, n = 0, 0, 0
    for (_, ad), pair in g.assign(ad=g.d.abs().round(4)).groupby(["variant", "ad"]):
        if len(pair) != 2:
            continue
        n += 1
        flips += int(pair.answer.iloc[0] != pair.answer.iloc[1])
        both_ok += int((pair.answer == pair["gt"]).all())
    return (flips / n if n else np.nan, both_ok / n if n else np.nan)


def analyse(res, out, n_boot):
    os.makedirs(out, exist_ok=True)
    res = res.copy()
    res["ambiguous"] = res["ambiguous"].astype(str).str.lower() == "true"
    res["overlap"] = res["overlap"].astype(str).str.lower() == "true"
    # older result files have no scene_set / image_size columns
    if "scene_set" not in res:
        res["scene_set"] = "scenes"
    if "image_size" not in res:
        res["image_size"] = 512
    res["scene_set"] = res["scene_set"].fillna("scenes")
    res["image_size"] = res["image_size"].fillna(512).astype(int)
    img = res[res.condition == "image"]
    spatial = img[img.qtype.isin(["positive", "negative"])].copy()
    # mirror d for the negative question so all curves increase with "truth"
    spatial["d_eff"] = np.where(spatial.qtype == "positive", spatial.d, -spatial.d)

    rows = []
    keys = ["model", "scene_set", "image_size", "axis", "qtype"]
    for (model, sset, size, axis, qtype), g in spatial.groupby(keys):
        valid = g[~g.ambiguous]
        acc = (valid.answer == valid["gt"]).mean()
        near = valid[valid.d.abs() <= 0.105]
        far = valid[valid.d.abs() > 0.21]
        b, k, gamma, lam = fit_curve(g.d_eff.values, g.p_yes.values, full=True)
        bs, ks = bootstrap_fit(g, n_boot=n_boot)
        flip, both_ok = mirror_metrics(g)
        blind = res[(res.model == model) & (res.condition == "blind") & (res.scene_set == sset) &
                    (res.axis == axis) & (res.qtype == qtype)]
        width = 4.394 / k if k and k >= 1.0 else np.nan  # k < 1: no transition within the tested range
        rows.append({
            "model": model, "scene_set": sset, "image_size": size,
            "axis": axis, "qtype": qtype, "n": len(valid),
            "accuracy": acc,
            "acc_near": (near.answer == near["gt"]).mean() if len(near) else np.nan,
            "acc_far": (far.answer == far["gt"]).mean() if len(far) else np.nan,
            "invalid_rate": (g.answer == "invalid").mean(),
            "boundary_b": b, "b_lo": ci(bs)[0], "b_hi": ci(bs)[1],
            "slope_k": k, "k_lo": ci(ks)[0], "k_hi": ci(ks)[1],
            "width_10_90": width,
            "width_px": width * size, "boundary_px": b * size,
            "floor_gamma": gamma, "lapse_lambda": lam,
            "step_like": bool(k >= K_MAX * 0.99) if not np.isnan(k) else False,
            "mirror_flip": flip, "mirror_both_correct": both_ok,
            "monotonicity_viol": monotonicity_violations(g),
            "blind_yes_rate": (blind.answer == "yes").mean() if len(blind) else np.nan,
            "blind_mean_p_yes": blind.p_yes.mean() if len(blind) else np.nan,
        })

    # contradiction: positive and negative questions answered the same way
    for r in rows:
        g = spatial[(spatial.model == r["model"]) & (spatial.scene_set == r["scene_set"]) &
                    (spatial.image_size == r["image_size"]) & (spatial.axis == r["axis"]) & (~spatial.ambiguous)]
        piv = g.pivot_table(index="scene_id", columns="qtype", values="answer", aggfunc="first")
        if {"positive", "negative"} <= set(piv.columns):
            r["contradiction_rate"] = (piv.positive == piv.negative).mean()

    # recognition check
    rec = img[img.qtype.str.startswith("recog")]
    rec_rate = rec.groupby("model").apply(lambda g: (g.answer == "yes").mean()).to_dict()
    for r in rows:
        r["recognition_rate"] = rec_rate.get(r["model"], np.nan)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(os.path.join(out, "metrics.csv"), index=False)
    write_latex(metrics, os.path.join(out, "metrics_table.tex"))
    plot_curves(spatial, metrics, out)
    return metrics


def fmt(x, nd=2):
    return "N/A" if pd.isna(x) else f"{x:.{nd}f}"


def write_latex(m, path):
    lines = [r"\begin{tabular}{l l l c c c c c c}", r"\toprule",
             r"Model & Axis & Q & Acc. & Acc.\ near & $b$ [95\% CI] & Width & Mirror & Blind yes \\",
             r"\midrule"]
    for _, r in m.iterrows():
        name = str(r.model).split("/")[-1]
        width = "step" if r.step_like else fmt(r.width_10_90, 3)
        lines.append(
            f"{name} & {r.axis[:4]}. & {r.qtype[:3]}. & {fmt(r.accuracy)} & {fmt(r.acc_near)} & "
            f"{fmt(r.boundary_b, 3)} [{fmt(r.b_lo, 3)}, {fmt(r.b_hi, 3)}] & {width} & "
            f"{fmt(r.mirror_both_correct)} & {fmt(r.blind_yes_rate)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def plot_curves(spatial, metrics, out):
    for (sset, axis), ga in spatial.groupby(["scene_set", "axis"]):
        xs = np.linspace(ga.d_eff.min(), ga.d_eff.max(), 300)
        several_sizes = ga.image_size.nunique() > 1
        fig, ax = plt.subplots(figsize=(3.5, 2.6))  # IEEE single-column width
        for (model, size, qtype), g in ga.groupby(["model", "image_size", "qtype"]):
            stats = g.groupby("d_eff").p_yes.agg(["mean", "sem"]).reset_index()
            label = f"{str(model).split('/')[-1]} ({qtype[:3]}.)"
            if several_sizes:
                label += f" {size}px"
            line = ax.errorbar(stats.d_eff, stats["mean"], yerr=stats["sem"], fmt="o", ms=2.5,
                               capsize=1.5, label=label)
            r = metrics[(metrics.model == model) & (metrics.scene_set == sset) & (metrics.image_size == size)
                        & (metrics.axis == axis) & (metrics.qtype == qtype)]
            if len(r) and not np.isnan(r.boundary_b.iloc[0]):
                ax.plot(xs, logistic(xs, r.boundary_b.iloc[0], r.slope_k.iloc[0],
                                     r.floor_gamma.iloc[0], r.lapse_lambda.iloc[0]),
                        color=line[0].get_color(), lw=1)
        ax.axvline(0, color="gray", ls=":", lw=0.8)
        ax.axhline(0.5, color="gray", ls=":", lw=0.8)
        ax.set_xlabel("Signed displacement $d$ (true for $d>0$)", fontsize=8)
        ax.set_ylabel("P(yes)")
        ax.set_title(f"{axis.capitalize()} relations ({sset})", fontsize=9)
        ax.set_ylim(-0.03, 1.03)
        ax.legend(fontsize=5.5, loc="lower right")
        fig.tight_layout()
        name = f"curves_{axis}" if sset == "scenes" else f"curves_{sset}_{axis}"
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", required=True, help="result CSV files (globs allowed)")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--n-boot", type=int, default=300)
    args = ap.parse_args()
    files = sorted({f for pat in args.results for f in glob.glob(pat)})
    res = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    m = analyse(res, args.out, args.n_boot)
    pd.set_option("display.width", 200)
    print(m[["model", "scene_set", "image_size", "axis", "qtype", "accuracy", "acc_near",
             "boundary_b", "width_10_90", "width_px", "floor_gamma", "lapse_lambda", "mirror_both_correct", "contradiction_rate", "blind_yes_rate"]].round(3).to_string(index=False))
    print(f"\nWrote metrics, LaTeX table and figures to {args.out}/")


if __name__ == "__main__":
    main()
