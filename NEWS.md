# emeansR 0.1.0

* Initial CRAN release.
* Implemented `emeans()`, a C++ (`RcppArmadillo`) mini-batch k-means clustering
  engine using exponential moving average (EMA) centroid updates, subsampled
  `k-means++` initialization, cosine step-size decay, and optional dead-cluster
  revival.
* Automatic `batch_size` and `alpha0` now follow the fitted scaling laws of
  Bessa et al. (2026) with Faiss constants —
  `B = round(c_B * k^0.13 * n^0.88 * T^0.81)` clipped to `[1, n]` and
  `alpha0 = min(0.824 * k^-0.46 * B^0.90 * n^-0.45 * T^-0.11, 1)` evaluated at
  the effective batch size — replacing the previous hand-rolled heuristics.
  `n_epochs` now participates in hyperparameter selection.
* Dead-cluster revival (opt-in via `revival_threshold`) splits the donor
  cluster along its leading variance direction, separated by the donor's
  projected spread, with a scale-aware isotropic fallback; the split no longer
  uses a fixed-magnitude perturbation.
