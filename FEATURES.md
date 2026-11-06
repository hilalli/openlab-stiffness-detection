# Formal definitions (Application chapter)

The thesis Method text gives no formal feature definitions; these are the definitions used in the code
(`openlab_ml/core.py`) and should be copied into Method 3.x so thesis and code agree.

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
