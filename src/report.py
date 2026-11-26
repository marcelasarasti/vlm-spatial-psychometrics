"""Full analysis for the paper: models (pilot + held-out confirmation set), controls and humans.

Reads every result CSV, applies the pre-defined human exclusion rules and writes
<out>/*.csv tables and the figures used in the paper.

Human exclusion rules (fixed before looking at the near-boundary data):
  * images displayed smaller than 512 px (phones, small windows)  -> excluded;
  * accuracy below 90% on easy trials (|d| >= 0.21)               -> excluded (task not understood).

Usage:
    python src/report.py --results results --out analysis_v3
"""

import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from analyze import fit_curve, logistic  # noqa: E402

NAMES = {"Qwen/Qwen2.5-VL-3B-Instruct": "Qwen2.5-VL-3B", "Qwen/Qwen2.5-VL-7B-Instruct": "Qwen2.5-VL-7B",
         "HuggingFaceTB/SmolVLM2-2.2B-Instruct": "SmolVLM2-2.2B", "human": "Human"}
SHORT = {"Qwen2.5-VL-3B": "Qwen-3B", "Qwen2.5-VL-7B": "Qwen-7B", "SmolVLM2-2.2B": "SmolVLM2", "Human": "Human"}
REL = {("horizontal", "positive"): "right", ("horizontal", "negative"): "left",
       ("vertical", "positive"): "above", ("vertical", "negative"): "below"}
NEAR, FAR = 0.105, 0.21
RNG = np.random.default_rng(0)


# ----------------------------------------------------------------------------- loading
def load(results_dir):
    files = [f for f in glob.glob(os.path.join(results_dir, "*.csv")) if not os.path.basename(f).startswith("tokens")]
    m = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    for c, v in (("scene_set", "scenes"), ("image_size", 512)):
        m[c] = m[c].fillna(v) if c in m else v
    m["base_variant"] = m["base_variant"].fillna(m["variant"]) if "base_variant" in m else m["variant"]
    m["unit"] = m["base_variant"].astype(int).astype(str)
    hfiles = sorted(glob.glob(os.path.join(results_dir, "human", "*.csv")))
    h = pd.concat([pd.read_csv(f) for f in hfiles], ignore_index=True).drop_duplicates(
        ["session_id", "scene_set", "scene_id", "qtype"])
    h["unit"] = h["session_id"]
    for df in (m, h):
        df["ambiguous"] = df["ambiguous"].astype(str).str.lower() == "true"
        df["image_size"] = df["image_size"].astype(int)
        df["model"] = df["model"].map(lambda x: NAMES.get(x, x))
    return m, h


def human_quality(h):
    rows = []
    for sid, g in h.groupby("session_id"):
        v = g[~g.ambiguous]
        far = v[v.d.abs() >= FAR]
        rows.append({"session_id": sid, "n": len(g), "displayed_px": int(g.displayed_px.median()),
                     "viewport": g.viewport.iloc[0], "acc": (v.answer == v["gt"]).mean(),
                     "acc_easy": (far.answer == far["gt"]).mean(), "yes_rate": (g.answer == "yes").mean(),
                     "rt_median_ms": g.rt_ms.median()})
    q = pd.DataFrame(rows)
    q["status"] = np.where(q.acc_easy < 0.90, "excluded_easy_trials",
                           np.where(q.displayed_px < 512, "small_display", "included"))
    return q


# ----------------------------------------------------------------------------- metrics
def d50(b, k, g, l):
    """Displacement at which the fitted curve crosses P(yes)=0.5 (NaN if it never does)."""
    if any(np.isnan([b, k, g, l])) or k <= 0 or g >= 0.5 or l >= 0.5:
        return np.nan
    return b + np.log((0.5 - g) / (0.5 - l)) / k


def curve_params(g):
    b, k, gam, lam = fit_curve(g.d_eff.values, g.p_yes.values, full=True)
    width = 4.394 / k if k >= 1 else np.nan
    return {"b": b, "k": k, "gamma": gam, "lambda": lam, "width": width, "d50": d50(b, k, gam, lam)}


def boot(g, fn, n=300):
    """Cluster bootstrap: resample whole units (base variants for models, participants for humans)."""
    units = g.unit.unique()
    groups = {u: x for u, x in g.groupby("unit")}
    out = []
    for _ in range(n):
        out.append(fn(pd.concat([groups[u] for u in RNG.choice(units, len(units))])))
    return pd.DataFrame(out)


def q(x, p):
    x = pd.Series(x).dropna()
    return np.nan if len(x) < 30 else np.percentile(x, p)


def spatial(df, cond="image"):
    s = df[(df.condition == cond) & df.qtype.isin(["positive", "negative"])].copy()
    s["d_eff"] = np.where(s.qtype == "positive", s.d, -s.d)
    s["correct"] = (s.answer == s["gt"]).astype(float)
    s["p_correct"] = np.where(s["gt"] == "yes", s.p_yes, 1 - s.p_yes)
    return s


def summarise(s, n_boot):
    rows = []
    for (model, sset, size, axis, qt), g in s.groupby(["model", "scene_set", "image_size", "axis", "qtype"]):
        v = g[~g.ambiguous]
        p = curve_params(g)
        bs = boot(g, curve_params, n_boot)
        near, far = v[v.d.abs() <= NEAR], v[v.d.abs() > FAR]
        is_h = model == "Human"
        row = {"model": model, "scene_set": sset, "image_size": size, "axis": axis, "relation": REL[(axis, qt)],
               "n_units": g.unit.nunique(), "acc": v.correct.mean(), "acc_near": near.correct.mean(),
               "acc_far": far.correct.mean() if len(far) else np.nan,
               "wrong_mass": np.nan if is_h else 1 - v.p_correct.mean(),
               "wrong_mass_far": np.nan if (is_h or not len(far)) else 1 - far.p_correct.mean(),
               "invalid": (g.answer == "invalid").mean(), **p,
               "d50_lo": q(bs.d50, 2.5), "d50_hi": q(bs.d50, 97.5), "d50_defined": bs.d50.notna().mean(),
               "width_lo": q(bs.width, 2.5), "width_hi": q(bs.width, 97.5),
               "gamma_lo": q(bs.gamma, 2.5), "gamma_hi": q(bs.gamma, 97.5),
               "width_px": p["width"] * size, "d50_px": p["d50"] * size}
        if not is_h:  # complementary questions are asked on the same scene only to models
            both = s[(s.model == model) & (s.scene_set == sset) & (s.image_size == size) & (s.axis == axis) & ~s.ambiguous]
            vv = both.pivot_table(index="scene_id", columns="qtype", values="answer", aggfunc="first")
            row["contradiction"] = (vv["positive"] == vv["negative"]).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def per_unit_mean(g, col):
    return g.groupby("unit")[col].mean()


def ci_mean_units(vals):
    vals = np.asarray(vals)
    bs = [RNG.choice(vals, len(vals)).mean() for _ in range(2000)]
    return vals.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


# ----------------------------------------------------------------------------- planned comparisons
def confirmatory(s):
    """H1 near vs far accuracy; H2 'below' vs 'above' yes-probability when false and evident;
    per model on the held-out set, with cluster-bootstrap CIs over base variants."""
    rows = []
    c = s[(s.scene_set == "conf") & ~s.ambiguous]
    for model, g in c.groupby("model"):
        for axis, ga in g.groupby("axis"):
            u = ga.groupby("unit").apply(lambda x: x[x.d.abs() <= NEAR].correct.mean() - x[x.d.abs() > FAR].correct.mean())
            mu, lo, hi = ci_mean_units(u.values)
            rows.append({"model": model, "test": f"H1 acc_near - acc_far ({axis})", "estimate": mu, "lo": lo, "hi": hi})
        gv = g[(g.axis == "vertical") & (g.d.abs() > FAR) & (g["gt"] == "no")]
        u = gv.groupby("unit").apply(lambda x: x[x.qtype == "negative"].p_yes.mean() - x[x.qtype == "positive"].p_yes.mean())
        mu, lo, hi = ci_mean_units(u.values)
        rows.append({"model": model, "test": "H2 P(yes|false) below - above", "estimate": mu, "lo": lo, "hi": hi})
        # side of the perpendicular offset, paired within base variant ('below', vertical axis)
        gb = g[(g.axis == "vertical") & (g.qtype == "negative")]
        u = gb.groupby("unit").apply(lambda x: x[x.perp_sign == -1].correct.mean() - x[x.perp_sign == 1].correct.mean())
        mu, lo, hi = ci_mean_units(u.values)
        rows.append({"model": model, "test": "below acc: target left - right of reference", "estimate": mu, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def resolution(s, n_boot):
    """H3: paired difference of transition width between 512 and 1024 px (same 8 variants)."""
    f = s[s.scene_set.str.startswith("fine") & (s.model == "Qwen2.5-VL-3B")]
    rows = []
    units = f.unit.unique()
    for qt, g in f.groupby("qtype"):
        by = {(u, sz): x for (u, sz), x in g.groupby(["unit", "image_size"])}

        def widths(sample_units):
            out = {}
            for sz in (256, 512, 1024):
                out[sz] = curve_params(pd.concat([by[(u, sz)] for u in sample_units]))["width"]
            return out
        point = widths(units)
        bs = pd.DataFrame([widths(RNG.choice(units, len(units))) for _ in range(n_boot)])
        for a, b in ((1024, 512), (256, 512)):
            d = bs[a] - bs[b]
            rows.append({"relation": REL[("horizontal", qt)], "comparison": f"width {a} - {b}",
                         "estimate": point[a] - point[b], "lo": np.nanpercentile(d, 2.5), "hi": np.nanpercentile(d, 97.5),
                         "w_a": point[a], "w_b": point[b]})
    return pd.DataFrame(rows)


def controls(m):
    c = m[m.scene_set == "conf"]
    rows = []
    for model, g in c.groupby("model"):
        rec = g[g.qtype.str.startswith("recog")]
        pos, neg = rec[rec["gt"] == "yes"], rec[rec["gt"] == "no"]
        sens, spec = (pos.answer == "yes").mean(), (neg.answer == "no").mean()
        row = {"model": model, "recog_sensitivity": sens, "recog_specificity": spec,
               "recog_balanced_acc": (sens + spec) / 2, "recog_n_pos": len(pos), "recog_n_neg": len(neg)}
        for t in ("recog_absent", "recog_colorswap", "recog_shapeswap"):
            row[f"{t}_yes_rate"] = (rec[rec.qtype == t].answer == "yes").mean()
        for cond in ("blind", "uniform"):
            for qt in ("positive", "negative"):
                for axis in ("horizontal", "vertical"):
                    x = g[(g.condition == cond) & (g.qtype == qt) & (g.axis == axis)]
                    row[f"{cond}_{REL[(axis, qt)]}_yes"] = (x.answer == "yes").mean()
        # wording controls, on exactly the same scenes as the paraphrases
        para_ids = set(g[g.condition == "para"].scene_id)
        for cond in ("image", "para", "geom"):
            x = spatial(g[g.scene_id.isin(para_ids)], cond)
            x = x[~x.ambiguous]
            row[f"{cond}_acc"] = x.correct.mean()
            row[f"{cond}_acc_near"] = x[x.d.abs() <= 0.035 + 1e-9].correct.mean()
            row[f"{cond}_acc_below"] = x[(x.axis == "vertical") & (x.qtype == "negative")].correct.mean()
            vv = x.pivot_table(index="scene_id", columns="qtype", values="answer", aggfunc="first")
            row[f"{cond}_contradiction"] = ((vv["positive"] == vv["negative"]).mean()
                                            if {"positive", "negative"} <= set(vv.columns) else np.nan)
        row["mass_yes_no_min"] = g.mass_yes_no.min()
        row["mass_yes_no_median"] = g.mass_yes_no.median()
        rows.append(row)
    return pd.DataFrame(rows).set_index("model").T


def human_vs_model(s, h_inc):
    """Accuracy by |d| on exactly the (scene, question) pairs that humans answered."""
    hs = spatial(h_inc)
    keys = hs[["scene_set", "scene_id", "qtype"]].drop_duplicates()
    ms = s[s.scene_set.isin(["scenes", "fine_512"])].merge(keys, on=["scene_set", "scene_id", "qtype"])
    both = pd.concat([hs, ms])
    both = both[~both.ambiguous]
    both["sep"] = both.d.abs().round(4)
    t = both.groupby(["scene_set", "sep", "model"]).correct.mean().unstack()
    return t


# ----------------------------------------------------------------------------- figures
COL = {"Qwen2.5-VL-3B": "#c0392b", "Qwen2.5-VL-7B": "#e67e22", "SmolVLM2-2.2B": "#2471a3", "Human": "#1e8449"}


def fig_curves(s, summ, out):
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.25))
    panels = [("(a) Horizontal, fine sweep (512 px)", "fine_512", "horizontal", ["Qwen2.5-VL-3B", "Human"]),
              ("(b) Horizontal, held-out set", "conf", "horizontal", ["Qwen2.5-VL-3B", "Qwen2.5-VL-7B", "SmolVLM2-2.2B"]),
              ("(c) Vertical, held-out set", "conf", "vertical", ["Qwen2.5-VL-3B", "Qwen2.5-VL-7B", "SmolVLM2-2.2B"])]
    for ax, (title, sset, axis, models) in zip(axs, panels):
        for model in models:
            for qt, ls, mk in (("positive", "-", "o"), ("negative", "--", "s")):
                g = s[(s.model == model) & (s.scene_set == sset) & (s.axis == axis) & (s.qtype == qt)]
                if not len(g):
                    continue
                st = g.groupby("d_eff").p_yes.mean()
                ax.plot(st.index, st.values, mk, ms=2, color=COL[model], alpha=.8, mfc="white" if qt == "negative" else COL[model])
                r = summ[(summ.model == model) & (summ.scene_set == sset) & (summ.axis == axis) & (summ.relation == REL[(axis, qt)])].iloc[0]
                xs = np.linspace(st.index.min(), st.index.max(), 300)
                ax.plot(xs, logistic(xs, r.b, r.k, r.gamma, r["lambda"]), ls, color=COL[model], lw=1,
                        label=f"{SHORT[model]} ({REL[(axis, qt)]})")
        ax.axhline(.5, color="gray", lw=.6, ls=":"); ax.axvline(0, color="gray", lw=.6, ls=":")
        ax.set_title(title, fontsize=7.5); ax.tick_params(labelsize=6.5); ax.set_ylim(-.03, 1.03)
        ax.set_xlabel("Displacement $d$ (relation true for $d>0$)", fontsize=6.5)
        ax.legend(fontsize=5, loc="upper left" if sset.startswith("fine") else "lower right", frameon=False)
    axs[0].set_ylabel("P(yes)", fontsize=7)
    fig.tight_layout(pad=.4)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_curves.{ext}"), dpi=300)
    plt.close(fig)


def fig_resolution_human(s, hvm, out):
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.1))
    f = s[s.scene_set.str.startswith("fine") & (s.model == "Qwen2.5-VL-3B") & ~s.ambiguous].copy()
    f["sep"] = f.d.abs().round(4)
    for size, c in ((256, "#7fb3d5"), (512, "#c0392b"), (1024, "#6c3483")):
        e = 1 - f[f.image_size == size].groupby("sep").correct.mean()
        axs[0].plot(e.index, e.values, "-o", ms=2, lw=1, color=c, label=f"Qwen, {size} px")
    axs[0].set_title("(a) Error vs. separation at three resolutions", fontsize=7.5)
    axs[0].set_xlabel("Horizontal separation $|d|$ (fraction of image width)", fontsize=6.5)
    axs[0].set_ylabel("Error rate (greedy)", fontsize=7)
    # (b) transition width per unit: each participant vs each Qwen variant, in pixels of a 512-px image
    groups = [("Humans\n512 px", s[(s.model == "Human") & (s.scene_set == "fine_512")], "Human")]
    for size in (256, 512, 1024):
        groups.append((f"Qwen\n{size} px", s[(s.model == "Qwen2.5-VL-3B") & (s.scene_set == f"fine_{size}")], "Qwen2.5-VL-3B"))
    widths = {}
    for k, (lab, g, model) in enumerate(groups):
        w = [curve_params(x)["width"] * 512 for _, x in g.groupby("unit")]
        widths[lab.replace("\n", " ")] = w
        jitter = np.linspace(-.12, .12, len(w))
        axs[1].plot(k + jitter, w, "o", ms=3, color=COL[model], alpha=.8)
        axs[1].plot([k - .2, k + .2], [np.median(w)] * 2, "-", color="k", lw=1)
    axs[1].set_xticks(range(len(groups))); axs[1].set_xticklabels([g[0] for g in groups], fontsize=6.5)
    axs[1].set_yscale("log"); axs[1].set_ylabel("Transition width (px at 512)", fontsize=7)
    axs[1].set_title("(b) Transition width per participant / variant", fontsize=7.5)
    pd.DataFrame({k: pd.Series(v) for k, v in widths.items()}).to_csv(os.path.join(out, "widths_per_unit.csv"), index=False)
    axs[0].axhline(.05, color="gray", lw=.6, ls=":"); axs[0].set_ylim(0, .6); axs[0].legend(fontsize=5.5, frameon=False)
    for ax in axs:
        ax.tick_params(labelsize=6.5)
    fig.tight_layout(pad=.4)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_resolution_human.{ext}"), dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="analysis_v3")
    ap.add_argument("--n-boot", type=int, default=300)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)

    m, h = load(args.results)
    hq = human_quality(h)
    hq.to_csv(os.path.join(args.out, "human_quality.csv"), index=False)
    inc = h[h.session_id.isin(hq[hq.status == "included"].session_id)]
    print(hq.round(3).to_string(index=False), "\n")

    s = pd.concat([spatial(m), spatial(inc)], ignore_index=True)
    summ = summarise(s, args.n_boot)
    summ.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    print(summ[["model", "scene_set", "image_size", "relation", "n_units", "acc", "acc_near", "acc_far", "wrong_mass",
                "gamma", "lambda", "width", "width_px", "d50", "d50_lo", "d50_hi", "contradiction"]].round(3).to_string(index=False), "\n")

    conf = confirmatory(s)
    conf.to_csv(os.path.join(args.out, "confirmatory.csv"), index=False)
    print(conf.round(3).to_string(index=False), "\n")
    res = resolution(s, args.n_boot)
    res.to_csv(os.path.join(args.out, "resolution.csv"), index=False)
    print(res.round(4).to_string(index=False), "\n")
    ctl = controls(m)
    ctl.to_csv(os.path.join(args.out, "controls.csv"))
    print(ctl.round(3).to_string(), "\n")
    hvm = human_vs_model(s, inc)
    hvm.to_csv(os.path.join(args.out, "human_vs_model.csv"))
    print(hvm.round(3).to_string(), "\n")

    fig_curves(s, summ, args.out)
    fig_resolution_human(s, hvm, args.out)
    print(f"Wrote tables and figures to {args.out}/")


if __name__ == "__main__":
    main()
