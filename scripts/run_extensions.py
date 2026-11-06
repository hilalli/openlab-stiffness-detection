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
