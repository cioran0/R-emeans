# emeans 0.1.0

* Initial CRAN release.
* Implemented `emeans()`, a C++ (`RcppArmadillo`) mini-batch k-means clustering
  engine using exponential moving average (EMA) centroid updates, subsampled
  `k-means++` initialization, cosine step-size decay, and optional dead-cluster
  revival.
