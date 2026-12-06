# emeans
# Additional line
Exponential Moving Average K-Means (`emeans`) for R, backed by `RcppArmadillo` and `RhpcBLASctl`.

```r
library(emeans)
X <- matrix(rnorm(10000 * 16), ncol = 16)
fit <- emeans(X, n_clusters = 8, n_epochs = 3, random_state = 42)
print(fit)
```
