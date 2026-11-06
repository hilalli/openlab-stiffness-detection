"""Fetch/verify the openLAB Day-2 data (OPARA-852; CC BY 4.0 per the OPARA record, the README inside the ZIP states CC BY-SA 4.0). The data is NOT redistributed here.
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
