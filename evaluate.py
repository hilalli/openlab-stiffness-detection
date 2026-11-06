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
