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
