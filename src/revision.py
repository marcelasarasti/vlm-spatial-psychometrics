"""Analyses added after the internal review (all on stored outputs, no new model runs except
the Spanish-prompt and 4-bit 3B controls, which are just other result files).

  A. human vs model on the SAME measure: binary decisions on the trials humans answered
  B. sensitivity of the probability-based width to logit temperature
  C. fit diagnostics for every psychometric fit (bounds, crossing in range, RMSE)
  D. quantization control: Qwen-3B bf16 vs NF4 on the held-out set (paired)
  E. language control: Qwen-3B English vs Spanish prompts on the human trials
  F. CPS decision experiment: accept / abstain policies with selective risk and coverage,
     thresholds chosen on one half of the base variants and evaluated on the other half,
     plus a colour-centroid geometric baseline used as the verification step

Usage:
    python src/revision.py --results results --scenes data/conf --out analysis_v4
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from analyze import K_MAX  # noqa: E402
from report import REL, curve_params, human_quality, load, spatial  # noqa: E402

RNG = np.random.default_rng(0)
COLORS = {"red": (220, 40, 40), "blue": (40, 90, 220), "green": (40, 160, 70), "orange": (245, 140, 20),
          "purple": (140, 60, 180), "yellow": (235, 200, 30)}
EXTRA = {"Qwen/Qwen2.5-VL-3B-Instruct-NF4": "Qwen2.5-VL-3B-NF4", "Qwen/Qwen2.5-VL-3B-Instruct-ES": "Qwen2.5-VL-3B-ES"}


def binary_fit(g):
    g = g.copy()
    g["p_yes"] = (g.answer == "yes").astype(float)
    return curve_params(g)


def boot_width(g, fn, n=300):
    units = g.unit.unique()
    by = {u: x for u, x in g.groupby("unit")}
    w = [fn(pd.concat([by[u] for u in RNG.choice(units, len(units))]))["width"] for _ in range(n)]
    return np.nanpercentile(w, [2.5, 50, 97.5])


# ----------------------------------------------------------------------------- A, B, E
def human_model_binary(s, out):
    rows = []
    hum = s[(s.model == "Human") & s.scene_set.isin(["fine_512", "scenes"])]
    keys = hum[["scene_set", "scene_id", "qtype"]].drop_duplicates()
    for model in ["Human", "Qwen2.5-VL-3B", "Qwen2.5-VL-3B-ES", "Qwen2.5-VL-7B", "SmolVLM2-2.2B"]:
        g = s[(s.model == model) & s.scene_set.isin(["fine_512", "scenes"])]
        if model != "Human":
            g = g.merge(keys, on=["scene_set", "scene_id", "qtype"])
        if not len(g):
            continue
        v = g[~g.ambiguous].copy()
        v["sep"] = v.d.abs()
        for sset in ["fine_512", "scenes"]:
            vs = v[v.scene_set == sset]
            row = {"model": model, "scene_set": sset, "n_trials": len(vs)}
            bins = ([(0, .0101), (.0101, .0351), (.0351, .0701), (.0701, .11)] if sset == "fine_512"
                    else [(0, .036), (.036, .106), (.106, .4)])
            for lo, hi in bins:
                b = vs[(vs.sep > lo) & (vs.sep <= hi)]
                row[f"acc_{lo:.3f}-{hi:.3f}"] = (b.answer == b["gt"]).mean()
            if sset == "fine_512":
                for qt in ("positive", "negative"):
                    gq = g[(g.scene_set == sset) & (g.qtype == qt)]
                    if not len(gq):
                        continue
                    p = binary_fit(gq)
                    lo, med, hi = boot_width(gq, binary_fit, 200)
                    row[f"binwidth_px_{REL[('horizontal', qt)]}"] = p["width"] * 512
                    row[f"binwidth_px_{REL[('horizontal', qt)]}_ci"] = f"[{lo * 512:.1f}, {hi * 512:.1f}]"
                    row[f"k_at_bound_{REL[('horizontal', qt)]}"] = p["k"] >= K_MAX * 0.99
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "A_human_model_binary.csv"), index=False)

    # B: temperature sensitivity of probability-based widths (Qwen-3B, fine 512, all variants)
    q = s[(s.model == "Qwen2.5-VL-3B") & (s.scene_set == "fine_512")].copy()
    rb = []
    for T in (0.5, 1.0, 2.0):
        q["p_yes"] = 1 / (1 + np.exp(-q.logit_margin / T))
        for qt in ("positive", "negative"):
            p = curve_params(q[q.qtype == qt])
            rb.append({"T": T, "relation": REL[("horizontal", qt)], "width_px": p["width"] * 512,
                       "greedy_acc": (q[q.qtype == qt].answer == q[q.qtype == qt]["gt"]).mean()})
    pd.DataFrame(rb).to_csv(os.path.join(out, "B_temperature.csv"), index=False)
    return t, pd.DataFrame(rb)


# ----------------------------------------------------------------------------- C
def fit_diagnostics(s, out):
    rows = []
    for (model, sset, size, axis, qt), g in s.groupby(["model", "scene_set", "image_size", "axis", "qtype"]):
        p = curve_params(g)
        mean = g.groupby("d_eff").p_yes.mean()
        from analyze import logistic
        pred = logistic(mean.index.values, p["b"], p["k"], p["gamma"], p["lambda"])
        dmax = g.d.abs().max()
        rows.append({"model": model, "scene_set": sset, "image_size": size, "relation": REL[(axis, qt)],
                     **{k: p[k] for k in ("b", "k", "gamma", "lambda", "width", "d50")},
                     "rmse": float(np.sqrt(np.mean((mean.values - pred) ** 2))),
                     "k_at_upper_bound": p["k"] >= K_MAX * 0.99,
                     "gamma_at_bound": p["gamma"] >= 0.499, "lambda_at_bound": p["lambda"] >= 0.499,
                     "width_exceeds_range": p["width"] > 2 * dmax if not np.isnan(p["width"]) else True,
                     "d50_in_range": (not np.isnan(p["d50"])) and abs(p["d50"]) <= dmax})
    t = pd.DataFrame(rows)
    t["identifiable"] = ~(t.gamma_at_bound | t.lambda_at_bound | t.width_exceeds_range) & t.d50_in_range
    t.to_csv(os.path.join(out, "C_fit_diagnostics.csv"), index=False)
    return t


# ----------------------------------------------------------------------------- D
def quantization(s, m, out):
    c = s[s.scene_set == "conf"]
    rows = []
    units = c.unit.unique()
    for (axis, qt), g in c.groupby(["axis", "qtype"]):
        by = {(u, mo): x for (u, mo), x in g.groupby(["unit", "model"])}
        if not any(k[1] == "Qwen2.5-VL-3B-NF4" for k in by):
            continue

        def w(us, mo):
            return curve_params(pd.concat([by[(u, mo)] for u in us]))

        pa, pb = w(units, "Qwen2.5-VL-3B-NF4"), w(units, "Qwen2.5-VL-3B")
        bs = []
        for _ in range(300):
            us = RNG.choice(units, len(units))
            bs.append(w(us, "Qwen2.5-VL-3B-NF4")["width"] - w(us, "Qwen2.5-VL-3B")["width"])
        va = g[(g.model == "Qwen2.5-VL-3B-NF4") & ~g.ambiguous]
        vb = g[(g.model == "Qwen2.5-VL-3B") & ~g.ambiguous]
        rows.append({"relation": REL[(axis, qt)], "acc_bf16": (vb.answer == vb["gt"]).mean(),
                     "acc_nf4": (va.answer == va["gt"]).mean(), "width_bf16": pb["width"], "width_nf4": pa["width"],
                     "dwidth": pa["width"] - pb["width"], "dwidth_lo": np.nanpercentile(bs, 2.5),
                     "dwidth_hi": np.nanpercentile(bs, 97.5), "gamma_bf16": pb["gamma"], "gamma_nf4": pa["gamma"],
                     "agreement_greedy": (va.set_index(["scene_id"]).answer == vb.set_index(["scene_id"]).answer).mean()})
    t = pd.DataFrame(rows)
    # contradictions and controls
    for mo in ("Qwen2.5-VL-3B", "Qwen2.5-VL-3B-NF4"):
        x = c[(c.model == mo) & ~c.ambiguous]
        for axis in ("horizontal", "vertical"):
            pv = x[x.axis == axis].pivot_table(index="scene_id", columns="qtype", values="answer", aggfunc="first")
            t.loc[t.relation.isin([REL[(axis, "positive")], REL[(axis, "negative")]]), f"contr_{mo[-4:]}"] = \
                (pv["positive"] == pv["negative"]).mean()
    t.to_csv(os.path.join(out, "D_quantization.csv"), index=False)
    return t


# ----------------------------------------------------------------------------- F
def geometric_baseline(scene_dir):
    """Locate each object by its colour and compare bounding-box centres (the ground-truth definition)."""
    sc = pd.read_csv(os.path.join(scene_dir, "scenes.csv"))
    out = []
    for r in sc.to_dict("records"):
        arr = np.asarray(Image.open(os.path.join(scene_dir, r["path"])).convert("RGB")).astype(int)

        def centre(colour):
            mask = np.abs(arr - np.array(COLORS[colour])).sum(-1) < 40
            ys, xs = np.nonzero(mask)
            return ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2) if len(xs) else (np.nan, np.nan)

        (tx, ty), (rx, ry) = centre(r["target"].split()[0]), centre(r["reference"].split()[0])
        dhat = (tx - rx) if r["axis"] == "horizontal" else (ry - ty)
        out.append({"scene_id": r["scene_id"], "geo_positive": "yes" if dhat > 0 else "no", "geo_dhat_px": dhat})
    return pd.DataFrame(out)


def decision_experiment(m, scene_dir, out):
    """Task: decide whether the queried relation holds (e.g. 'is A left of B?') to act on it.
    Policies (each scene = one decision on the positive relation):
      accept-all  : act on the greedy answer to one question
      consistency : ask the question and its complement, act only if the two answers agree logically
      confidence  : act only if |logit margin| >= tau (tau chosen on the other half of base variants
                    as the smallest value giving <= 2% error on accepted decisions)
      both        : consistency and confidence
    Abstentions are sent to the geometric check; we report coverage, selective risk and the
    final error of the hybrid system."""
    geo = geometric_baseline(scene_dir)
    c = m[(m.scene_set == "conf") & (m.condition == "image") & m.qtype.isin(["positive", "negative"]) & ~m.ambiguous]
    rows = []
    for model, g in c.groupby("model"):
        pv = g.pivot_table(index=["scene_id", "unit", "d", "axis"], columns="qtype",
                           values=["answer", "logit_margin"], aggfunc="first").reset_index()
        pv.columns = ["_".join([x for x in col if x]) for col in pv.columns]
        pv["truth"] = np.where(pv.d > 0, "yes", "no")
        pv["vlm"] = pv.answer_positive
        pv["consistent"] = pv.answer_positive != pv.answer_negative
        pv["conf"] = np.minimum(pv.logit_margin_positive.abs(), pv.logit_margin_negative.abs())
        pv = pv.merge(geo, on="scene_id")
        units = np.array(sorted(pv.unit.unique()))
        folds = [units[::2], units[1::2]]
        for name in ("accept-all", "consistency", "confidence", "both"):
            acc_all = []
            for k in (0, 1):
                cal, ev = pv[pv.unit.isin(folds[k])], pv[pv.unit.isin(folds[1 - k])]
                tau = 0.0
                if name in ("confidence", "both"):
                    base_cal = cal[cal.consistent] if name == "both" else cal
                    for t in np.unique(np.round(base_cal.conf, 3)):
                        a = base_cal[base_cal.conf >= t]
                        if len(a) and (a.vlm != a.truth).mean() <= 0.02:
                            tau = t
                            break
                    else:
                        tau = np.inf
                accept = np.ones(len(ev), bool)
                if name in ("consistency", "both"):
                    accept &= ev.consistent.values
                if name in ("confidence", "both"):
                    accept &= (ev.conf >= tau).values
                e = ev.assign(accept=accept, tau=tau)
                acc_all.append(e)
            e = pd.concat(acc_all)
            acc = e[e.accept]
            final = np.where(e.accept, e.vlm, e.geo_positive)
            near = e.d.abs() <= 0.105
            rows.append({"model": model, "policy": name, "coverage": e.accept.mean(),
                         "coverage_near": e[near].accept.mean(), "coverage_far": e[~near].accept.mean(),
                         "selective_risk": (acc.vlm != acc.truth).mean() if len(acc) else np.nan,
                         "errors_per_1000_decisions": 1000 * ((e.accept) & (e.vlm != e.truth)).mean(),
                         "hybrid_error": (final != e.truth).mean(),
                         "tau_mean": e.tau.replace(np.inf, np.nan).mean()})
    t = pd.DataFrame(rows)
    gacc = (geo.merge(pd.read_csv(os.path.join(scene_dir, "scenes.csv"))[["scene_id", "d"]], on="scene_id")
            .query("d != 0"))
    t.attrs["geometric_accuracy"] = (gacc.geo_positive == np.where(gacc.d > 0, "yes", "no")).mean()
    t.to_csv(os.path.join(out, "F_decision.csv"), index=False)
    return t


def fig_decision(t, out):
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    marks = {"accept-all": "o", "consistency": "s", "confidence": "^", "both": "D"}
    cols = {"Qwen2.5-VL-3B": "#c0392b", "Qwen2.5-VL-7B": "#e67e22", "SmolVLM2-2.2B": "#2471a3",
            "Qwen2.5-VL-3B-NF4": "#d98880"}
    for model in ("Qwen2.5-VL-3B", "Qwen2.5-VL-7B", "SmolVLM2-2.2B"):
        g = t[t.model == model]
        ax.plot(g.coverage, g.selective_risk, "-", color=cols[model], lw=.8, alpha=.6)
        for _, r in g.iterrows():
            ax.plot(r.coverage, r.selective_risk, marks[r.policy], color=cols[model], ms=4,
                    label=f"{model.split('-')[0].replace('Qwen2.5', 'Qwen')}{'-' + model.split('-')[2] if 'Qwen' in model else ''}"
                    if r.policy == "accept-all" else None)
    for p, mk in marks.items():
        ax.plot([], [], mk, color="gray", ms=4, label=p)
    ax.axhline(.02, color="gray", ls=":", lw=.6)
    ax.set_xlabel("Coverage (fraction of decisions taken)", fontsize=7)
    ax.set_ylabel("Error among taken decisions", fontsize=7)
    ax.tick_params(labelsize=6.5)
    ax.legend(fontsize=5.2, frameon=False, ncol=2, loc="upper left")
    fig.tight_layout(pad=.3)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_decision.{ext}"), dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--scenes", default="data/conf")
    ap.add_argument("--out", default="analysis_v4")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    m, h = load(args.results)
    m["model"] = m["model"].replace(EXTRA)
    hq = human_quality(h)
    inc = h[h.session_id.isin(hq[hq.status == "included"].session_id)]
    s = pd.concat([spatial(m), spatial(inc)], ignore_index=True)

    a, b = human_model_binary(s, args.out)
    print("A. binary decisions on human trials\n", a.round(3).to_string(index=False), "\n")
    print("B. temperature\n", b.round(2).to_string(index=False), "\n")
    c = fit_diagnostics(s, args.out)
    print("C. fits not identifiable\n", c[~c.identifiable][["model", "scene_set", "relation", "gamma", "lambda", "width", "d50", "rmse"]].round(3).to_string(index=False), "\n")
    print("C. k at upper bound\n", c[c.k_at_upper_bound][["model", "scene_set", "relation"]].to_string(index=False), "\n")
    d = quantization(s, m, args.out)
    print("D. quantization\n", d.round(3).to_string(index=False), "\n")
    f = decision_experiment(m, args.scenes, args.out)
    print("F. decision policies (geometric baseline accuracy = %.4f)\n" % f.attrs["geometric_accuracy"],
          f.round(3).to_string(index=False))
    fig_decision(f, args.out)
    print("F2. decision experiment, both primaries\n", decision_v2(m, args.scenes, args.out))
    g, biased = human_sensitivity(args.out)
    print("G. human fits (LS vs MLE; without", biased, ")\n", g.round(3).to_string(index=False))
    fig_resolution_binary(args.results, args.out)



def fig_resolution_binary(results="results", out="analysis_v4"):
    """(a) Qwen-3B greedy error vs separation at three resolutions; (b) accuracy vs separation on the
    trials answered by humans, binary decisions for everybody (humans, Qwen-3B English and Spanish)."""
    m, h = load(results)
    m["model"] = m["model"].replace(EXTRA)
    hq = human_quality(h)
    inc = h[h.session_id.isin(hq[hq.status == "included"].session_id)]
    s = pd.concat([spatial(m), spatial(inc)], ignore_index=True)
    s = s[~s.ambiguous]
    s["sep"] = s.d.abs().round(4)
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.1))
    f = s[s.scene_set.str.startswith("fine") & (s.model == "Qwen2.5-VL-3B")]
    for size, c in ((256, "#7fb3d5"), (512, "#c0392b"), (1024, "#6c3483")):
        e = 1 - f[f.image_size == size].groupby("sep").correct.mean()
        axs[0].plot(e.index, e.values, "-o", ms=2, lw=1, color=c, label=f"Qwen-3B, {size} px")
    axs[0].set_title("(a) Error vs. separation at three resolutions", fontsize=7.5)
    axs[0].set_xlabel("Horizontal separation $|d|$ (fraction of image width)", fontsize=6.5)
    axs[0].set_ylabel("Error rate (greedy answers)", fontsize=7)
    axs[0].axhline(.05, color="gray", lw=.6, ls=":"); axs[0].set_ylim(0, .6)
    fine = s[s.scene_set == "fine_512"]
    keys = fine[fine.model == "Human"][["scene_id", "qtype"]].drop_duplicates()
    bins = [0, .0101, .0201, .0351, .0501, .0701, .11]
    centers = []
    for model, c, mk in (("Human", "#1e8449", "o"), ("Qwen2.5-VL-3B", "#c0392b", "s"), ("Qwen2.5-VL-3B-ES", "#e6b0aa", "^")):
        g = fine[fine.model == model]
        if model != "Human":
            g = g.merge(keys, on=["scene_id", "qtype"])
        g = g.assign(bin=pd.cut(g.sep, bins))
        acc = g.groupby("bin", observed=True).correct.mean()
        # CI: bootstrap over participants (humans) or variants (models)
        units = g.unit.unique()
        bs = []
        for _ in range(500):
            us = RNG.choice(units, len(units))
            bs.append(pd.concat([g[g.unit == u] for u in us]).groupby("bin", observed=True).correct.mean())
        bs = pd.concat(bs, axis=1)
        x = [(iv.left + iv.right) / 2 * 512 for iv in acc.index]
        lab = {"Human": f"Humans (N={inc.session_id.nunique()})", "Qwen2.5-VL-3B": "Qwen-3B, English", "Qwen2.5-VL-3B-ES": "Qwen-3B, Spanish"}[model]
        axs[1].errorbar(x, acc.values, yerr=[acc.values - bs.quantile(.025, axis=1).values, bs.quantile(.975, axis=1).values - acc.values],
                        fmt="-" + mk, ms=3, lw=1, capsize=2, color=c, label=lab)
    axs[1].set_title("(b) Same trials, binary answers (512 px)", fontsize=7.5)
    axs[1].set_xlabel("Horizontal separation (pixels)", fontsize=6.5)
    axs[1].set_ylabel("Accuracy", fontsize=7); axs[1].set_ylim(.35, 1.03)
    axs[1].axhline(.5, color="gray", lw=.6, ls=":")
    for ax in axs:
        ax.tick_params(labelsize=6.5); ax.legend(fontsize=5.5, frameon=False, loc="best")
    fig.tight_layout(pad=.4)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_resolution_human.{ext}"), dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------------- review round 2
def decision_v2(m, scene_dir, out, n_boot=2000):
    """Each scene yields TWO decisions, one with each question as the primary (right/above and
    left/below), so all four relations are covered. Consistency = the question and its complement
    receive different answers. Reports coverage, selective risk (errors / accepted decisions),
    errors per 1000 decisions (errors / all decisions) and hybrid error, with 95% intervals from a
    cluster bootstrap over base variants. Also tests whether the psychometric fit predicts WHERE the
    errors fall: the transition band [d50 - W/2, d50 + W/2] is fitted on one half of the base
    variants and the share of accept-all errors inside it is measured on the other half."""
    geo = geometric_baseline(scene_dir)
    c = m[(m.scene_set == "conf") & (m.condition == "image") & m.qtype.isin(["positive", "negative"]) & ~m.ambiguous]
    rows, band_rows = [], []
    for model, g in c.groupby("model"):
        pv = g.pivot_table(index=["scene_id", "unit", "d", "axis"], columns="qtype", values="answer",
                           aggfunc="first").reset_index()
        pv = pv.merge(geo, on="scene_id")
        consistent = pv.positive != pv.negative
        dec = []
        for prim, truth in (("positive", np.where(pv.d > 0, "yes", "no")), ("negative", np.where(pv.d > 0, "no", "yes"))):
            geo_ans = pv.geo_positive if prim == "positive" else np.where(pv.geo_positive == "yes", "no", "yes")
            dec.append(pd.DataFrame({"unit": pv.unit, "d": pv.d, "axis": pv.axis, "primary": prim,
                                     "vlm": pv[prim], "truth": truth, "geo": geo_ans, "consistent": consistent}))
        dec = pd.concat(dec, ignore_index=True)
        dec["err"] = dec.vlm != dec.truth

        def stats(x, policy):
            acc = np.ones(len(x), bool) if policy == "accept-all" else x.consistent.values
            final_err = np.where(acc, x.err, x.geo != x.truth)
            return {"coverage": acc.mean(), "selective_risk": x.err[acc].mean() if acc.any() else np.nan,
                    "errors_per_1000": 1000 * (x.err & acc).mean(), "hybrid_error": final_err.mean(),
                    "coverage_near": acc[(x.d.abs() <= 0.105).values].mean()}

        units = dec.unit.unique()
        by = {u: x for u, x in dec.groupby("unit")}
        for policy in ("accept-all", "consistency"):
            pt = stats(dec, policy)
            bs = pd.DataFrame([stats(pd.concat([by[u] for u in RNG.choice(units, len(units))]), policy)
                               for _ in range(n_boot)])
            row = {"model": model, "policy": policy, **pt}
            for k in ("coverage", "selective_risk", "errors_per_1000"):
                row[f"{k}_lo"], row[f"{k}_hi"] = np.nanpercentile(bs[k], [2.5, 97.5])
            for prim in ("positive", "negative"):
                row[f"errors_per_1000_primary_{prim}"] = stats(dec[dec.primary == prim], policy)["errors_per_1000"]
            rows.append(row)

        # psychometric band, cross-fitted over halves of the base variants
        su = np.array(sorted(units))
        folds = [su[::2], su[1::2]]
        gs = spatial(g)
        n_err_in = n_err = n_in = n_all = 0
        for k in (0, 1):
            cal, ev = gs[gs.unit.isin(folds[k])], dec[dec.unit.isin(folds[1 - k])]
            for (axis, qt), gc in cal.groupby(["axis", "qtype"]):
                p = curve_params(gc)
                if np.isnan(p["width"]) or np.isnan(p["d50"]):
                    lo_b, hi_b = -np.inf, np.inf
                else:
                    lo_b, hi_b = p["d50"] - p["width"] / 2, p["d50"] + p["width"] / 2
                e = ev[(ev.axis == axis) & (ev.primary == qt)]
                d_eff = e.d if qt == "positive" else -e.d
                inside = (d_eff >= lo_b) & (d_eff <= hi_b)
                n_err_in += int((e.err & inside).sum()); n_err += int(e.err.sum())
                n_in += int(inside.sum()); n_all += len(e)
        band_rows.append({"model": model, "share_of_decisions_in_band": n_in / n_all,
                          "share_of_errors_in_band": n_err_in / n_err if n_err else np.nan, "n_errors": n_err})
    t, b = pd.DataFrame(rows), pd.DataFrame(band_rows)
    t.to_csv(os.path.join(out, "F2_decision_all_relations.csv"), index=False)
    b.to_csv(os.path.join(out, "F2_band.csv"), index=False)
    return t, b


def human_sensitivity(out):
    """Human fits on the fine set: least squares vs binomial maximum likelihood, and with/without
    the two participants with a strong 'no' bias."""
    from scipy.optimize import minimize
    from analyze import logistic
    m, h = load("results")
    hq = human_quality(h)
    inc = h[h.session_id.isin(hq[hq.status == "included"].session_id)]
    s = spatial(inc)
    s = s[s.scene_set == "fine_512"]
    biased = hq[(hq.status == "included")].sort_values("yes_rate").session_id.head(2).tolist()

    def mle(g):
        d, y = g.d_eff.values, (g.answer == "yes").astype(float).values

        def nll(th):
            b, lk, gam, lam = th
            p = np.clip(logistic(d, b, np.exp(lk), gam, lam), 1e-6, 1 - 1e-6)
            return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
        best = None
        for k0 in (20, 80, 200):
            r = minimize(nll, [0.0, np.log(k0), 0.02, 0.02], method="L-BFGS-B",
                         bounds=[(-0.5, 0.5), (0, np.log(500)), (0, 0.5), (0, 0.5)])
            best = r if best is None or r.fun < best.fun else best
        b, lk, gam, lam = best.x
        return 4.394 / np.exp(lk) * 512, gam, lam

    rows = []
    for label, sub in ((f"all {s.session_id.nunique()}", s), ("without 2 'no'-biased", s[~s.session_id.isin(biased)])):
        for qt in ("positive", "negative"):
            g = sub[sub.qtype == qt]
            ls = curve_params(g)
            w_mle, gam, lam = mle(g)
            v = g[~g.ambiguous]
            rows.append({"sample": label, "relation": REL[("horizontal", qt)], "width_px_LS": ls["width"] * 512,
                         "width_px_MLE": w_mle, "lambda_LS": ls["lambda"], "lambda_MLE": lam,
                         "acc_5_18px": v[(v.d.abs() > .0101) & (v.d.abs() <= .0351)].correct.mean()})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "G_human_sensitivity.csv"), index=False)
    return t, biased


def fig_short(results="results", out="analysis_v4"):
    """Main figure of the short paper: (a) humans vs Qwen-3B on the same trials, binary answers;
    (b) Qwen-3B error vs separation at three resolutions; (c) vertical held-out curves, 3B vs 7B."""
    from analyze import logistic
    m, h = load(results)
    m["model"] = m["model"].replace(EXTRA)
    hq = human_quality(h)
    inc = h[h.session_id.isin(hq[hq.status == "included"].session_id)]
    s = pd.concat([spatial(m), spatial(inc)], ignore_index=True)
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.05))
    # (a)
    v = s[~s.ambiguous].copy(); v["sep"] = v.d.abs().round(4)
    fine = v[v.scene_set == "fine_512"]
    keys = fine[fine.model == "Human"][["scene_id", "qtype"]].drop_duplicates()
    bins = [0, .0101, .0201, .0351, .0501, .0701, .11]
    for model, c, mk, lab in (("Human", "#1e8449", "o", "Humans"), ("Qwen2.5-VL-3B", "#c0392b", "s", "Qwen-3B, English"),
                              ("Qwen2.5-VL-3B-ES", "#e6b0aa", "^", "Qwen-3B, Spanish")):
        g = fine[fine.model == model]
        if model != "Human":
            g = g.merge(keys, on=["scene_id", "qtype"])
        g = g.assign(bin=pd.cut(g.sep, bins))
        acc = g.groupby("bin", observed=True).correct.mean()
        units = g.unit.unique()
        bs = pd.concat([pd.concat([g[g.unit == u] for u in RNG.choice(units, len(units))])
                        .groupby("bin", observed=True).correct.mean() for _ in range(1000)], axis=1)
        x = [(iv.left + iv.right) / 2 * 512 for iv in acc.index]
        axs[0].errorbar(x, acc.values, yerr=[acc.values - bs.quantile(.025, axis=1).values,
                                             bs.quantile(.975, axis=1).values - acc.values],
                        fmt="-" + mk, ms=3, lw=1, capsize=1.5, color=c, label=lab)
    axs[0].axhline(.5, color="gray", lw=.6, ls=":"); axs[0].set_ylim(.35, 1.03)
    axs[0].set_title("(a) Same trials, binary answers", fontsize=7.5)
    axs[0].set_xlabel("Horizontal separation (px, 512-px image)", fontsize=6.5); axs[0].set_ylabel("Accuracy", fontsize=7)
    axs[0].legend(fontsize=5.3, frameon=False, loc="lower right")
    # (b)
    f = v[v.scene_set.str.startswith("fine") & (v.model == "Qwen2.5-VL-3B")]
    for size, c in ((256, "#7fb3d5"), (512, "#c0392b"), (1024, "#6c3483")):
        e = 1 - f[f.image_size == size].groupby("sep").correct.mean()
        axs[1].plot(e.index, e.values, "-o", ms=1.8, lw=1, color=c, label=f"{size} px input")
    axs[1].axhline(.05, color="gray", lw=.6, ls=":"); axs[1].set_ylim(0, .55)
    axs[1].set_title("(b) Qwen-3B error at three resolutions", fontsize=7.5)
    axs[1].set_xlabel("Separation $|d|$ (fraction of image width)", fontsize=6.5); axs[1].set_ylabel("Error rate", fontsize=7)
    axs[1].legend(fontsize=5.3, frameon=False)
    # (c)
    cs = s[(s.scene_set == "conf") & (s.axis == "vertical")]
    for model, c in (("Qwen2.5-VL-3B", "#c0392b"), ("Qwen2.5-VL-7B", "#e67e22")):
        for qt, ls, mk, rel in (("positive", "-", "o", "above"), ("negative", "--", "s", "below")):
            g = cs[(cs.model == model) & (cs.qtype == qt)]
            st = g.groupby("d_eff").p_yes.mean()
            p = curve_params(g)
            xs = np.linspace(st.index.min(), st.index.max(), 300)
            axs[2].plot(st.index, st.values, mk, ms=1.8, color=c, mfc="white" if qt == "negative" else c)
            axs[2].plot(xs, logistic(xs, p["b"], p["k"], p["gamma"], p["lambda"]), ls, lw=1, color=c,
                        label=f"{model.split('-')[-1]} ({rel})")
    axs[2].axhline(.5, color="gray", lw=.6, ls=":"); axs[2].axvline(0, color="gray", lw=.6, ls=":")
    axs[2].set_title("(c) Vertical relations, held-out set", fontsize=7.5)
    axs[2].set_xlabel("Displacement $d$ (relation true for $d>0$)", fontsize=6.5); axs[2].set_ylabel("$p_{yes}$", fontsize=7)
    axs[2].legend(fontsize=5.3, frameon=False, loc="lower right")
    for ax in axs:
        ax.tick_params(labelsize=6)
    fig.tight_layout(pad=.35)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_short.{ext}"), dpi=300)
    plt.close(fig)
if __name__ == "__main__":
    main()
