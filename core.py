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
