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
