# Noise-grounded ML detection of stiffness degradation — openLAB PE 2.1 (Day 2)

Reproduces all Findings tables and figures from the **real** openLAB load-test data
(Herbers, Richter, Walker, Marx, TU Dresden; OPARA DOI [10.25532/OPARA-852](https://doi.org/10.25532/OPARA-852), CC BY 4.0 according to the OPARA record; the README inside the data ZIP states CC BY-SA 4.0).
No synthetic or simulated data is used anywhere; the raw data is not redistributed.

## Run
```bash
pip install -r requirements.txt
python scripts/download_data.py          # verifies the SHA-256 of the OPARA ZIP you downloaded, extracts Data/ only
make test                                # regression tests on the real data (anchors 396.8 kN / 61.65 mm, counts, no train/test file overlap)
make all                                 # tests + full pipeline (~5 min) -> results/tables, results/figures, results/summary.json
```
`download_data.py` expects the ZIP at `data/20250506_openLAB_tests.zip` (manual download from the DOI page; the automatic `--url` path is untested).
Randomness is seeded; rerunning gives identical numbers (verified: two independent runs agree).

## Contents
`openlab_ml/` parsing, windows, labels, features, noise, evaluation · `scripts/run_all.py` the whole experiment ·
`FEATURES.md` formal definitions · `tests/` · `TRANSPARENCY_LOG.md` every methodological decision and error.

## Headline results (leave-one-file-out, 1136 loading-branch windows, 27.2 % degraded)
| Score / model | AUC-PR | Balanced acc. |
|---|---|---|
| Gradient Boosting (5 sensors) | 0.781 | 0.828 |
| Logistic Regression | 0.704 | 0.785 |
| Random Forest | 0.670 | 0.802 |
| Load-level only (window mean force, no ML) | 0.691 | 0.785 |
| Simple threshold on max abs deviation (LWA_4) | 0.648 | 0.752 |

Read these together with the limits stated in `TRANSPARENCY_LOG.md`: seven files from one girder; a load-level-only score is already
competitive; the gradient-boosting advantage over it is marginal (p = 0.047), disappears with added real sensor noise (x1: p = 0.47) and does not
survive when features come from a disjoint preceding window.
