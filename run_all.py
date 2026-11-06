"""Reproduces every number/table/figure of the Findings chapter from the raw openLAB Day-2 files.
Usage: python scripts/run_all.py --data data/raw/20250506_openLAB_tests/Data --out results
All randomness is seeded (see SEED and the per-experiment seeds)."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, precision_recall_curve
from openlab_ml import core, evaluate as ev

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", default="results")
a = ap.parse_args()
TAB, FIG = os.path.join(a.out, "tables"), os.path.join(a.out, "figures"); os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
T0 = time.time(); log = lambda m: print("[%4ds] %s" % (time.time() - T0, m), flush=True)
summary = {}

# ---- 1. data, anchors, windows, labels ------------------------------------------------------------
df = core.prepare(a.data); D, files = core.split_files(df)
summary["anchors"] = dict(F_max_kN=float(df.F.max()), u4_max_mm=float(df.LWA_4_c.max()))
assert abs(summary["anchors"]["F_max_kN"] - 396.8) < 0.1 and abs(summary["anchors"]["u4_max_mm"] - 61.65) < 0.05, "validation anchors failed"
summary["outliers_removed"] = {c: int(df[c + "_nbad"].sum()) for c in core.SENS}
wt = core.loading_windows(D, files); k_ref, comp = core.references(D, files, wt)
y = core.label(wt, k_ref, 0.5); g = wt.fi.to_numpy()
summary.update(k_ref_kN_per_mm=k_ref, n_windows=int(len(wt)), n_pos=int(y.sum()), prevalence=float(y.mean()),
               pos_rate_per_file=[float(y[g == f].mean()) for f in range(len(files))])
pool = core.noise_pool(D, files); summary["noise_pool_std_mm"] = {c: float(v.std()) for c, v in pool.items()}
log("windows=%d positives=%d k_ref=%.3f" % (len(wt), y.sum(), k_ref))
pd.concat([wt, pd.Series(y, name="y50")], axis=1).to_csv(os.path.join(TAB, "windows_labels.csv"), index=False)
X0 = core.feature_matrix(D, files, wt, comp)
base = {"thr_LWA4_maxabs": X0["LWA_4_maxabs"].to_numpy(), "load_u_mean": wt.u_mean.to_numpy(), "load_F_mean": wt.F_mean.to_numpy()}

# ---- 2. main comparison (leave-one-file-out) -------------------------------------------------------
rows, O0 = [], {}
for fs, cols in ev.feature_sets(list(X0.columns)).items():
    for m in ["RF", "GB", "LR"]:
        oof, pred = ev.lofo(X0[cols].to_numpy(), y, g, m)
        rows.append(dict(features=fs, model=m, **ev.summarize(y, g, oof, pred)))
        if fs == "fusion_all": O0[m] = oof
for bn, s in base.items():
    oof, pred = ev.baseline(s, y, g); rows.append(dict(features=bn, model="baseline", **ev.summarize(y, g, oof, pred))); O0[bn] = oof
pd.DataFrame(rows).to_csv(os.path.join(TAB, "main_comparison.csv"), index=False); log("main comparison done")

# ---- 3. displacement-only ablation (no load information in the features) ---------------------------
Xu = core.feature_matrix(D, files, wt, comp, mode="uonly")
rows = [dict(model=m, **ev.summarize(y, g, ev.lofo(Xu.to_numpy(), y, g, m, thresholds=False)[0])) for m in ["RF", "GB", "LR"]]
pd.DataFrame(rows).to_csv(os.path.join(TAB, "ablation_displacement_only.csv"), index=False)

# ---- 4. empirical-noise sweep (noise only on measured displacement; labels fixed) ------------------
rows, O1 = [], None
for mult in [0, 1, 2, 4]:
    for rep in ([0] if mult == 0 else [0, 1, 2]):
        nz = None if mult == 0 else core.make_noise(D, files, pool, mult, np.random.default_rng(1000 * mult + rep))
        X = X0 if mult == 0 else core.feature_matrix(D, files, wt, comp, noise=nz)
        for m in ["RF", "GB", "LR"]:
            oof = O0[m] if mult == 0 else ev.lofo(X.to_numpy(), y, g, m, thresholds=False)[0]
            if mult == 1 and rep == 0: O1 = O1 or {}; O1[m] = oof
            rows.append(dict(mult=mult, rep=rep, model=m, **ev.summarize(y, g, oof)))
        for bn, s in [("thr_LWA4_maxabs", X["LWA_4_maxabs"].to_numpy()), ("load_u_mean", base["load_u_mean"]), ("load_F_mean", base["load_F_mean"])]:
            rows.append(dict(mult=mult, rep=rep, model=bn, **ev.summarize(y, g, s)))
            if mult == 1 and rep == 0: O1[bn] = s
    log("noise x%d done" % mult)
nzt = pd.DataFrame(rows); nzt.to_csv(os.path.join(TAB, "noise_sweep.csv"), index=False)
nzt.groupby(["mult", "model"])[["AUC_PR", "ROC_AUC"]].agg(["mean", "std"]).round(4).to_csv(os.path.join(TAB, "noise_sweep_summary.csv"))

# ---- 5. block-bootstrap significance (blocks of 25 consecutive windows, 2000 resamples) ------------
def block_boot(sa, sb, B=2000, L=25, seed=0):
    rng = np.random.default_rng(seed); n = len(y); nb = int(np.ceil(n / L)); d = []
    for _ in range(B):
        idx = np.concatenate([np.arange(s, s + L) for s in rng.integers(0, n - L, nb)])[:n]
        if y[idx].sum() == 0: continue
        d.append(average_precision_score(y[idx], sa[idx]) - average_precision_score(y[idx], sb[idx]))
    d = np.array(d); obs = average_precision_score(y, sa) - average_precision_score(y, sb)
    return obs, np.percentile(d, 2.5), np.percentile(d, 97.5), min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
rows = []
for mult, O in [(0, O0), (1, O1)]:
    for m in ["RF", "GB", "LR"]:
        for bn in ["thr_LWA4_maxabs", "load_F_mean"]:
            o, lo, hi, p = block_boot(O[m], O[bn]); rows.append(dict(noise_mult=mult, model=m, vs=bn, dAUC_PR=o, CI_lo=lo, CI_hi=hi, p_two_sided=p))
pd.DataFrame(rows).to_csv(os.path.join(TAB, "bootstrap_tests.csv"), index=False); log("bootstrap done")

# ---- 6. label-threshold sensitivity ----------------------------------------------------------------
rows = []
for th in [0.3, 0.4, 0.5, 0.6, 0.7]:
    yy = core.label(wt, k_ref, th); r = dict(thr=th, prevalence=yy.mean())
    for bn, s in base.items(): r[bn] = average_precision_score(yy, s)
    for m in ["RF", "GB", "LR"]: r[m] = average_precision_score(yy, ev.lofo(X0.to_numpy(), yy, g, m, thresholds=False)[0])
    rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(TAB, "label_threshold_sensitivity.csv"), index=False); log("sensitivity done")

# ---- 7. validity control: features from the PRECEDING, non-overlapping window ----------------------
sub = wt[wt.i >= core.W].reset_index(drop=True); Xs = core.feature_matrix(D, files, sub, comp)
Xp = core.feature_matrix(D, files, sub, comp, offset=-core.W); keep = ~Xp.isna().any(axis=1).to_numpy()
sub, Xs, Xp = sub[keep].reset_index(drop=True), Xs[keep].reset_index(drop=True), Xp[keep].reset_index(drop=True)
ys = core.label(sub, k_ref, 0.5); gs = sub.fi.to_numpy(); rows = []
for nm, X in [("concurrent", Xs), ("preceding_disjoint", Xp)]:
    for m in ["RF", "GB", "LR"]:
        rows.append(dict(window=nm, model=m, AUC_PR=average_precision_score(ys, ev.lofo(X.to_numpy(), ys, gs, m, thresholds=False)[0])))
    rows.append(dict(window=nm, model="thr_LWA4_maxabs", AUC_PR=average_precision_score(ys, X["LWA_4_maxabs"])))
vt = pd.DataFrame(rows).dropna(); vt["n"] = len(sub); vt.to_csv(os.path.join(TAB, "validity_disjoint_window.csv"), index=False)

# ---- 8. figures -------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 5))
for fn in files: ax.plot(D[fn]["U"]["LWA_4"], D[fn]["F"], color="0.8", lw=0.5)
for lab, c, nm in [(0, "tab:blue", "k >= 0.5 k_ref"), (1, "tab:red", "k < 0.5 k_ref (degraded)")]:
    s = wt[y == lab]; ax.scatter(s.u_mean, s.F_mean, s=6, c=c, label=nm)
ax.set_xlabel("Displacement at x = 24.3 m [mm]"); ax.set_ylabel("Force [kN]"); ax.legend(); ax.grid(alpha=.3)
ax.set_title("Loading-branch windows labelled by local stiffness"); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fu_labels.png"), dpi=200); plt.close(fig)
cols = {"RF": "tab:blue", "GB": "tab:green", "LR": "tab:purple", "thr_LWA4_maxabs": "tab:red", "load_F_mean": "tab:orange"}
fig, ax = plt.subplots(figsize=(7, 5))
for m, c in cols.items():
    p_, r_, _ = precision_recall_curve(y, O0[m]); ax.plot(r_, p_, color=c, label="%s (AP=%.2f)" % (m, average_precision_score(y, O0[m])))
ax.axhline(y.mean(), color="k", ls=":", label="prevalence"); ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.legend(fontsize=8); ax.grid(alpha=.3)
ax.set_title("Leave-one-file-out PR curves (no added noise)"); fig.tight_layout(); fig.savefig(os.path.join(FIG, "pr_curves.png"), dpi=200); plt.close(fig)
fig, ax = plt.subplots(figsize=(7, 5))
for m, c in cols.items():
    s = nzt[nzt.model == m].groupby("mult").AUC_PR.agg(["mean", "std"]).fillna(0)
    ax.errorbar(s.index, s["mean"], yerr=s["std"], marker="o", color=c, label=m, capsize=3)
ax.set_xlabel("Added empirical noise (x plateau-residual amplitude)"); ax.set_ylabel("AUC-PR"); ax.legend(fontsize=8); ax.grid(alpha=.3)
ax.set_title("Performance vs added real sensor noise"); fig.tight_layout(); fig.savefig(os.path.join(FIG, "noise_degradation.png"), dpi=200); plt.close(fig)
json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2); log("ALL DONE")
