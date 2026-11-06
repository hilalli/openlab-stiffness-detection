# Appendix B - Source code of the application

The complete code is organised as a self-contained repository. It uses only the real openLAB Day-2 data (OPARA DOI 10.25532/OPARA-852) and no synthetic or simulated data. Every number, table and figure in Chapter 4 is regenerated from the raw files by one command (`make all`, about five minutes; all random seeds are fixed). Formal feature definitions are given in Section B.0.

Repository: [replace with the GitHub/Zenodo DOI of the archived repository].

## B.0 Formal definitions

These are the definitions implemented in `openlab_ml/core.py`.

**Windows.** Sliding window of W = 50 samples (10 s at 0.2 s), step 10 samples, never straddling files.

**Local stiffness (ground truth).** Within a window, k = OLS slope of force F (sum of both load cells, kN) on displacement u
(laser LWA_4 below the load point, mm). Only *loading-branch* windows (du/dt > 0, dF/dt > 0, u-range >= 0.15 mm,
>= 80 % valid samples) are classified. Reference stiffness k_ref = median window slope of the first test file (virgin loading).
Label y = 1 ("degraded") if k < 0.5 k_ref (sensitivity 0.3-0.7 reported).

**Elastic displacement prediction and deviation.** For sensor s, c_s = OLS slope of u_s on F over file 1 for 5 < F < 80 kN (mm/kN).
Deviation x_s(t) = u_s(t) - c_s F(t) (measured displacement minus the elastic prediction from the controlled load).

**Features per sensor and window (5):** mean(x), std(x), max|x|, linear slope of x versus time, EWMA(x; alpha = 0.35) at window end.
Five laser sensors give 25 features (fusion); `LWA4_only` uses 5; `fusion_noslope` drops the slope features.

**Empirical noise.** Plateau windows (u-range < 0.15 mm) give 50-sample blocks of detrended sensor residuals (the same block index
for all sensors). Blocks are drawn at random, tiled along each file, scaled by 0, 1, 2 or 4 and added to the *measured displacement only*.
Labels never change.

**Evaluation.** Leave-one-file-out over the 7 files; decision thresholds are chosen by inner grouped CV on training files only.
Metrics: AUC-PR (primary), ROC-AUC, balanced accuracy, F1, accuracy. Baselines: threshold on max|x| of LWA_4, and load-level-only scores
(window mean displacement, window mean force) which indicate how much of the label is explained by "how loaded the girder is".

## B.1 `openlab_ml/catman.py`

Parsing of the CatMan files, sentinel handling and the laser outlier rule.

```python
"""Parsing of the CatMan files of OPARA-852 (openLAB PE 2.1 load test, 6 May 2025). Real data only.
Recipe: cp1252, tab-separated, decimal comma, skiprows=36. Missing-value sentinel: -1000000
(the force sum F_total shows -2000000 when both load cells are missing)."""
import glob, os, re, datetime
import numpy as np, pandas as pd

COLS = ["Time_1", "DMS_1", "Time_2", "Force_N", "Force_A", "IWA", "Temp_Bridge", "Temp_Ambient",
        "Time_3", "LWA_1", "LWA_2", "LWA_3", "Time_4", "LWA_4", "LWA_5", "NMA_5", "F_total", "Comment"]
LWA = ["LWA_1", "LWA_2", "LWA_3", "LWA_4", "LWA_5"]

def read_catman(path):
    with open(path, encoding="cp1252") as f:
        header = [next(f) for _ in range(36)]
    m = re.search(r"T0\s*=\s*(\d{2})\.(\d{2})\.(\d{4})\s+(\d{2}):(\d{2}):(\d{2})", header[12])
    t0 = datetime.datetime(int(m.group(3)), int(m.group(2)), int(m.group(1)),
                           int(m.group(4)), int(m.group(5)), int(m.group(6)))
    df = pd.read_csv(path, sep="\t", decimal=",", encoding="cp1252", skiprows=36, header=None, on_bad_lines="skip")
    df = df.iloc[:, :18]; df.columns = COLS
    num = COLS[:-1]
    for c in num: df[c] = pd.to_numeric(df[c], errors="coerce")
    df[num] = df[num].where(df[num] > -999999, np.nan)          # sentinel -1e6 and -2e6 -> missing
    df["file"] = os.path.basename(path)
    df["time"] = pd.to_datetime(t0) + pd.to_timedelta(df["Time_1"], unit="s")
    return df

def load_all(folder):
    files = sorted(glob.glob(os.path.join(folder, "MD_2025_05_06_*.txt")))
    if not files: raise FileNotFoundError(f"No MD_2025_05_06_*.txt files in {folder}")
    return pd.concat([read_catman(f) for f in files], ignore_index=True), files

def clean_outliers(x, max_jump=1.0, max_val=65.0):
    """Remove a point if the jump to the previous sample >= 1 mm OR |value| >= 65 mm
    (README says AND, the published script OR; see transparency log). Returns (cleaned, bad-mask)."""
    x = np.asarray(x, float).copy()
    bad = (np.abs(np.diff(x, prepend=x[0])) >= max_jump) | (np.abs(x) >= max_val) | np.isnan(x)
    out = x.copy(); out[bad] = np.nan
    return out, bad
```

## B.2 `openlab_ml/core.py`

Resampling, window construction, stiffness labels, feature extraction and the empirical noise model.

```python
"""Preprocessing, windows, labels, features, empirical noise. Formal definitions: see FEATURES.md."""
import numpy as np, pandas as pd
from . import catman

W, S, DT = 50, 10, 0.2            # window (samples), step (samples), common sampling interval (s)
PLATEAU_RANGE = 0.15              # mm: plateau (noise pool) / minimum u-range for a defined slope
MIN_COVER = 0.8                   # minimum fraction of valid samples in a window
ALPHA = 0.35                      # EWMA smoothing
SENS = catman.LWA
TT = np.arange(W) * DT
FEATS = ["mean", "std", "maxabs", "slope", "ewma"]

def prepare(folder):
    """Load all files, resample to 0.2 s, clean lasers (jump>=1 mm or |v|>=65 mm), interpolate gaps <= 2 s."""
    df, _ = catman.load_all(folder)
    out = []
    for fn, g in df.groupby("file", sort=True):
        g = g.reset_index(drop=True)
        g = g.iloc[::int(round(DT / np.median(np.diff(g["Time_1"]))))].reset_index(drop=True)
        for c in SENS:
            x = g[c].to_numpy(dtype=float, copy=True)
            bad = (np.abs(np.diff(x, prepend=x[0])) >= 1.0) | (np.abs(x) >= 65.0)
            x[bad] = np.nan; g[c + "_nbad"] = bad
            g[c + "_c"] = pd.Series(x).interpolate(limit=10, limit_area="inside").to_numpy()
        g["F"] = pd.Series(g["F_total"]).interpolate(limit=10, limit_area="inside").to_numpy()
        out.append(g)
    return pd.concat(out, ignore_index=True)

def split_files(df):
    files = sorted(df.file.unique()); D = {}
    for fn in files:
        g = df[df.file == fn].reset_index(drop=True)
        D[fn] = dict(F=g.F.to_numpy(), U={c: g[c + "_c"].to_numpy() for c in SENS})
    return D, files

def loading_windows(D, files):
    """Loading-branch windows with a defined slope: u-range >= 0.15 mm, du/dt>0 and dF/dt>0 (clean signals).
    k = OLS slope of F on u (LWA_4) = local stiffness [kN/mm]."""
    rows = []
    for fi, fn in enumerate(files):
        F, u = D[fn]["F"], D[fn]["U"]["LWA_4"]
        for i in range(0, len(F) - W + 1, S):
            a, b = F[i:i+W], u[i:i+W]; ok = ~np.isnan(a) & ~np.isnan(b)
            if ok.mean() < MIN_COVER or np.ptp(b[ok]) < PLATEAU_RANGE: continue
            if not (np.polyfit(TT[ok], b[ok], 1)[0] > 0 and np.polyfit(TT[ok], a[ok], 1)[0] > 0): continue
            rows.append((fi, i, np.polyfit(b[ok], a[ok], 1)[0], a[ok].mean(), b[ok].mean()))
    return pd.DataFrame(rows, columns=["fi", "i", "k", "F_mean", "u_mean"])

def references(D, files, wt):
    """Elastic references from the virgin loading branch (file 1 only)."""
    k_ref = float(wt[wt.fi == 0].k.median()); F = D[files[0]]["F"]; comp = {}
    for c in SENS:
        u = D[files[0]]["U"][c]; m = ~np.isnan(F) & ~np.isnan(u) & (F > 5) & (F < 80)
        comp[c] = float(np.polyfit(F[m], u[m], 1)[0])            # mm per kN
    return k_ref, comp

def label(wt, k_ref, thr=0.5):
    return (wt.k < thr * k_ref).astype(int).to_numpy()

def _ewma_last(x):
    v = x[0]
    for t in x[1:]: v = ALPHA * t + (1 - ALPHA) * v
    return v

def feature_matrix(D, files, wt, comp, noise=None, mode="resid", offset=0):
    """Features per window and sensor. mode='resid': deviation x = u - comp*F (the load is a controlled input);
    mode='uonly': x = u - u[first valid] (displacement only). offset: shift window start (e.g. -W = preceding window).
    noise (dict file->sensor->array) is added to the measured displacement only."""
    out = []
    for fi, i in zip(wt.fi, wt.i):
        fn = files[fi]; i0 = i + offset; F = D[fn]["F"][i0:i0+W]; row = []
        for c in SENS:
            u = D[fn]["U"][c][i0:i0+W].copy()
            if noise is not None: u = u + noise[fn][c][i0:i0+W]
            x = u - comp[c] * F if mode == "resid" else u - u[~np.isnan(u)][0]
            x = pd.Series(x).interpolate(limit_direction="both").to_numpy()
            row += [x.mean(), x.std(), np.abs(x).max(), np.polyfit(TT, x, 1)[0], _ewma_last(x)]
        out.append(row)
    return pd.DataFrame(out, columns=[f"{c}_{s}" for c in SENS for s in FEATS])

def noise_pool(D, files):
    """Real sensor residuals from loading plateaus (u-range < 0.15 mm): 50-sample blocks, window mean removed.
    All sensors share the block index (cross-sensor correlation preserved)."""
    pools = {c: [] for c in SENS}
    for fn in files:
        U = D[fn]["U"]; n = len(D[fn]["F"])
        for i in range(0, n - W + 1, S):
            w4 = U["LWA_4"][i:i+W]
            if np.isnan(w4).any() or np.ptp(w4) >= PLATEAU_RANGE: continue
            blk = {c: U[c][i:i+W] for c in SENS}
            if any(np.isnan(v).any() for v in blk.values()): continue
            for c in SENS: pools[c].append(blk[c] - blk[c].mean())
    return {c: np.concatenate(v) for c, v in pools.items()}

def make_noise(D, files, pool, mult, rng):
    nchunk = len(pool[SENS[0]]) // W; res = {}
    for fn in files:
        n = len(D[fn]["F"]); idx = rng.integers(0, nchunk, int(np.ceil(n / W)))
        res[fn] = {c: mult * np.concatenate([pool[c][j*W:(j+1)*W] for j in idx])[:n] for c in SENS}
    return res
```

## B.3 `openlab_ml/evaluate.py`

Models, leave-one-file-out evaluation and metrics.

```python
"""Models, leave-one-file-out evaluation (no file is ever in both train and test), metrics."""
import numpy as np, pandas as pd, warnings
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score, balanced_accuracy_score, f1_score, roc_curve
warnings.filterwarnings("ignore")
SEED = 42
def model(name):
    if name == "RF":  return RandomForestClassifier(n_estimators=200, min_samples_leaf=3, class_weight="balanced", random_state=SEED, n_jobs=-1)
    if name == "GB":  return GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, subsample=0.8, random_state=SEED)
    if name == "LR":  return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))
def youden(y, s):
    f, t, th = roc_curve(y, s); return th[np.argmax(t - f)]
def feature_sets(cols):
    return {"fusion_all": cols,
            "LWA4_only": [c for c in cols if c.startswith("LWA_4")],
            "fusion_noslope": [c for c in cols if not c.endswith("_slope")]}
def lofo(X, y, g, name, thresholds=True):
    """Leave-one-file-out. Returns OOF scores/preds. Threshold (Youden) chosen from inner group-CV on training files only."""
    oof = np.zeros(len(y)); pred = np.zeros(len(y), int)
    for f in np.unique(g):
        tr, te = g != f, g == f
        m = model(name).fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
        if thresholds:
            inner = np.zeros(tr.sum()); Xt, yt, gt = X[tr], y[tr], g[tr]
            for a, b in GroupKFold(3).split(Xt, yt, gt):
                inner[b] = model(name).fit(Xt[a], yt[a]).predict_proba(Xt[b])[:, 1]
            pred[te] = (oof[te] >= youden(yt, inner)).astype(int)
    return oof, pred
def baseline(Xs, y, g):
    oof = Xs.copy(); pred = np.zeros(len(y), int)
    for f in np.unique(g):
        tr, te = g != f, g == f
        pred[te] = (Xs[te] >= youden(y[tr], Xs[tr])).astype(int)
    return oof, pred
def summarize(y, g, oof, pred=None):
    r = dict(AUC_PR=average_precision_score(y, oof), ROC_AUC=roc_auc_score(y, oof),
             prev=y.mean(),
             AUC_PR_file_mean=np.mean([average_precision_score(y[g==f], oof[g==f]) for f in np.unique(g) if y[g==f].sum() > 0]))
    if pred is not None:
        r.update(BalAcc=balanced_accuracy_score(y, pred), F1=f1_score(y, pred), Acc=(y == pred).mean())
    return r
```

## B.4 `scripts/run_all.py`

Experiment driver: reproduces every table and figure of Chapter 4.

```python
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
```

## B.5 `scripts/download_data.py`

Checksum verification and extraction of the OPARA-852 data (the data is not redistributed).

```python
"""Fetch/verify the openLAB Day-2 data (OPARA-852, CC-BY-SA 4.0). The data is NOT redistributed here.
1) Download the ZIP from the record page (DOI 10.25532/OPARA-852, https://doi.org/10.25532/OPARA-852)
   or pass a direct file URL with --url; 2) this script verifies its SHA-256 and extracts only Data/.
NOTE: the checksum below was computed from the ZIP the author used; the automatic download path is untested."""
import argparse, hashlib, os, sys, urllib.request, zipfile
SHA256 = "3bfc240a8c3491dfb0ed9acd80c7cd75406a392583ebef9903ccc17ae1e6b532"
DOI = "https://doi.org/10.25532/OPARA-852"
ap = argparse.ArgumentParser(); ap.add_argument("--zip", default="data/20250506_openLAB_tests.zip"); ap.add_argument("--url"); ap.add_argument("--dest", default="data/raw")
a = ap.parse_args()
if not os.path.exists(a.zip):
    if not a.url: sys.exit(f"ZIP not found at {a.zip}. Download it from {DOI} (or pass --url) and re-run.")
    os.makedirs(os.path.dirname(a.zip) or ".", exist_ok=True); urllib.request.urlretrieve(a.url, a.zip)
h = hashlib.sha256(open(a.zip, "rb").read()).hexdigest()
if h != SHA256: sys.exit(f"SHA-256 mismatch: {h} != {SHA256}. Wrong or modified file.")
with zipfile.ZipFile(a.zip) as z:
    z.extractall(a.dest, [n for n in z.namelist() if "/Data/" in n and n.endswith(".txt")])
print("OK: extracted to", os.path.join(a.dest, "20250506_openLAB_tests", "Data"))
```

## B.6 `tests/conftest.py`

Test fixtures (tests run on the real data only).

```python
import os, sys, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
DATA = os.environ.get("OPENLAB_DATA", "data/raw/20250506_openLAB_tests/Data")

@pytest.fixture(scope="session")
def data_dir():
    if not os.path.isdir(DATA): pytest.skip(f"real data not found at {DATA} (run scripts/download_data.py or set OPENLAB_DATA)")
    return DATA

@pytest.fixture(scope="session")
def pipeline(data_dir):
    from openlab_ml import core
    df = core.prepare(data_dir); D, files = core.split_files(df)
    wt = core.loading_windows(D, files); k_ref, comp = core.references(D, files, wt)
    return dict(df=df, D=D, files=files, wt=wt, k_ref=k_ref, comp=comp)
```

## B.7 `tests/test_data_and_pipeline.py`

Regression tests: validation anchors, window and label counts, no train/test file overlap, noise model.

```python
"""Regression tests on the REAL openLAB data (no synthetic data anywhere)."""
import numpy as np
from openlab_ml import catman, core, evaluate as ev

def test_parse_rows_and_sentinel(data_dir):
    df, files = catman.load_all(data_dir)
    assert len(files) == 7 and len(df) == 129980
    cols = [c for c in catman.COLS[:-1] if c != "NMA_5"]
    assert (df[cols].min() > -999999).all()                        # no sentinel survives
    assert df["NMA_5"].isna().all()                                 # unused channel is entirely sentinel

def test_validation_anchors(pipeline):                              # values documented with the data set
    assert abs(pipeline["df"].F.max() - 396.8) < 0.1
    assert abs(pipeline["df"].LWA_4_c.max() - 61.65) < 0.05

def test_outlier_rule_count_on_raw_lwa4(data_dir):
    df, _ = catman.load_all(data_dir)
    _, bad = catman.clean_outliers(df["LWA_4"].to_numpy())
    assert int(bad.sum()) == 1710

def test_common_sampling_interval(pipeline):
    for fn in pipeline["files"]:
        t = np.arange(len(pipeline["D"][fn]["F"])) * core.DT       # prepare() resamples every file to 0.2 s
        assert len(t) > core.W

def test_windows_and_labels(pipeline):
    wt, k_ref = pipeline["wt"], pipeline["k_ref"]
    assert len(wt) == 1136 and abs(k_ref - 12.739) < 0.01
    y = core.label(wt, k_ref, 0.5)
    assert int(y.sum()) == 309
    assert (np.diff(wt.fi.to_numpy()) >= 0).all()                  # windows never straddle files

def test_leave_one_file_out_has_no_file_overlap(monkeypatch):
    seen = []
    class Rec:
        def fit(self, X, y): self.tr = set(X[:, 0]); return self
        def predict_proba(self, X):
            seen.append((self.tr, set(X[:, 0]))); return np.tile([0.5, 0.5], (len(X), 1))
    monkeypatch.setattr(ev, "model", lambda name: Rec())
    g = np.repeat(np.arange(7), 12); X = np.c_[g, np.arange(len(g))].astype(float); y = (np.arange(len(g)) % 3 == 0).astype(int)
    ev.lofo(X, y, g, "RF", thresholds=False)
    assert len(seen) == 7 and all(tr.isdisjoint(te) for tr, te in seen)

def test_zero_noise_equals_clean_features(pipeline):
    p = pipeline; sub = p["wt"].iloc[:40]
    pool = core.noise_pool(p["D"], p["files"])
    nz = core.make_noise(p["D"], p["files"], pool, 0, np.random.default_rng(0))
    a = core.feature_matrix(p["D"], p["files"], sub, p["comp"]); b = core.feature_matrix(p["D"], p["files"], sub, p["comp"], noise=nz)
    assert np.allclose(a.to_numpy(), b.to_numpy())

def test_noise_pool_is_real_and_seeded(pipeline):
    p = pipeline; pool = core.noise_pool(p["D"], p["files"])
    assert 0.005 < pool["LWA_4"].std() < 0.05                         # sensor-level noise, mm
    n1 = core.make_noise(p["D"], p["files"], pool, 1, np.random.default_rng(5)); n2 = core.make_noise(p["D"], p["files"], pool, 1, np.random.default_rng(5))
    assert all(np.array_equal(n1[f]["LWA_4"], n2[f]["LWA_4"]) for f in p["files"])
```

## B.8 `Makefile` and `requirements.txt`

```make
DATA ?= data/raw/20250506_openLAB_tests/Data
data:
	python scripts/download_data.py
test:
	OPENLAB_DATA=$(DATA) python -m pytest -q tests
all: test
	python scripts/run_all.py --data $(DATA) --out results
```

```text
numpy==2.4.4
pandas==3.0.2
scikit-learn==1.8.0
scipy==1.17.1
matplotlib==3.10.8
pytest
```

## B.9 `scripts/run_extensions.py`

Window-length sensitivity and the extended noise sweep (Sections 4.5 and 4.7); run with `make extensions`.

```python
"""Extensions to run_all.py: (A) window-length sensitivity, (B) noise sweep beyond x4.
Usage: python scripts/run_extensions.py --data <Data folder> --out results
All numbers come from the real openLAB Day-2 files; seeds as in run_all.py."""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
from openlab_ml import core, evaluate as ev

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", default="results"); ap.add_argument("--part", default="AB")
a = ap.parse_args(); TAB = os.path.join(a.out, "tables"); os.makedirs(TAB, exist_ok=True)
T0 = time.time(); log = lambda m: print("[%4ds] %s" % (time.time() - T0, m), flush=True)
df = core.prepare(a.data); D, files = core.split_files(df)

def setup(W):
    core.W = W; core.TT = np.arange(W) * core.DT       # step stays 10 samples (2 s)
    wt = core.loading_windows(D, files); k_ref, comp = core.references(D, files, wt)
    y = core.label(wt, k_ref, 0.5); g = wt.fi.to_numpy(); return wt, k_ref, comp, y, g

if "A" in a.part:
    rows = []
    for W in [25, 50, 75, 100]:
        wt, k_ref, comp, y, g = setup(W); X = core.feature_matrix(D, files, wt, comp)
        r0 = dict(W=W, seconds=W * core.DT, n_windows=len(wt), n_pos=int(y.sum()), prevalence=y.mean(), k_ref=k_ref, pos_file1=y[g == 0].mean())
        for bn, s in [("thr_LWA4_maxabs", X["LWA_4_maxabs"].to_numpy()), ("load_F_mean", wt.F_mean.to_numpy())]:
            rows.append(dict(r0, model=bn, **ev.summarize(y, g, s)))
        for m in ["RF", "GB", "LR"]:
            oof, pred = ev.lofo(X.to_numpy(), y, g, m); rows.append(dict(r0, model=m, **ev.summarize(y, g, oof, pred)))
        log("W=%d done (n=%d, prev=%.3f)" % (W, len(wt), y.mean()))
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "window_length_sensitivity.csv"), index=False)

if "B" in a.part:
    wt, k_ref, comp, y, g = setup(50); X0 = core.feature_matrix(D, files, wt, comp); pool = core.noise_pool(D, files)
    rows = []
    for mult in [8, 16, 32, 64]:
        for rep in [0, 1, 2]:
            nz = core.make_noise(D, files, pool, mult, np.random.default_rng(1000 * mult + rep)); X = core.feature_matrix(D, files, wt, comp, noise=nz)
            for m in ["RF", "GB", "LR"]:
                rows.append(dict(mult=mult, rep=rep, model=m, **ev.summarize(y, g, ev.lofo(X.to_numpy(), y, g, m, thresholds=False)[0])))
            for bn, s in [("thr_LWA4_maxabs", X["LWA_4_maxabs"].to_numpy()), ("load_F_mean", wt.F_mean.to_numpy())]:
                rows.append(dict(mult=mult, rep=rep, model=bn, **ev.summarize(y, g, s)))
        log("noise x%d done" % mult)
    t = pd.DataFrame(rows); t.to_csv(os.path.join(TAB, "noise_sweep_extended.csv"), index=False)
    t.groupby(["mult", "model"])[["AUC_PR", "ROC_AUC"]].agg(["mean", "std"]).round(4).to_csv(os.path.join(TAB, "noise_sweep_extended_summary.csv"))
log("DONE")
```
