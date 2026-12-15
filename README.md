# emeansR

**Exponential Moving Average K-Means for R** — a CPU implementation of
[e-means](https://e-means.github.io/) (Bessa et al., 2026), backed by
`RcppArmadillo` and `RhpcBLASctl`.

Mini-batch EMA centroid updates with cosine step-size annealing, fitted
scaling laws that pick `batch_size` and `alpha0` for you, optional
dead-cluster revival, and an exact last-pass finalization — Lloyd-quality
clustering in a fraction of the epochs, with outlier-safe defaults for
real-world data.

## Installation

```r
# install.packages("remotes")
remotes::install_github("cioran0/R-emeans")
```

Requires a C++17 toolchain (Rtools on Windows). Compiled once at install; no
GPU, no Faiss, no Python.

## Quickstart

```r
library(emeansR)

# Any numeric matrix or data.frame; must not contain NA/NaN/Inf
X <- matrix(rnorm(10000 * 16), ncol = 16)

fit <- emeans(X, n_clusters = 8, n_epochs = 3, random_state = 42)
print(fit)
#> e-means clustering with 8 clusters (d = 16)
#>   Inertia: ... | Steps: ... | Batch size: ... | alpha0: ... | Splits: 0

fit$labels           # integer vector, 1-based cluster of each row
fit$cluster_centers  # (k x d) matrix of final centroids
fit$inertia          # total within-cluster sum of squared distances

# Classify new data against the fitted centroids
new <- matrix(rnorm(100 * 16), ncol = 16)
predict(fit, new)
```

That is the whole API. Scaling laws choose the mini-batch size and step size
automatically from `(n, k, n_epochs)` — nothing to tune for typical use.

## Reproducibility

`random_state` seeds the fit deterministically, and your session's
`.Random.seed` is restored on exit — `emeans()` calls never perturb
downstream random numbers.

## Parameters you might actually change

| Parameter | Default | Meaning |
|---|---|---|
| `n_clusters` | `8L` | Number of centroids (k) |
| `n_epochs` | `3.0` | Passes over the data; fractional values (e.g. `1.5`) work |
| `init` | `"k-means++"` | `"k-means++"` (on a subsample of `max(10000, 20k)` rows), `"random"`, or your own `(k x d)` matrix |
| `batch_law` | `"auto"` | Fitted scaling law for `batch_size`/`alpha0`; `"auto"` picks quality when `ncol(x) <= 16`, else throughput |
| `batch_size`, `alpha0` | `NULL` | Manual overrides of the laws |
| `revival_threshold` | `0.0` | Dead-cluster revival **off** by default (outlier protection); `NULL` = paper/Faiss rule (0.1 of mean mass); a number = custom fraction |
| `n_threads` | `1L` | BLAS/OpenMP threads; raise it for large `k`/`d`, keep at 1 for small mini-batches |

## The paper recipe, one argument away

The defaults above deviate from the paper on purpose: k-means++ subsample
seeding and revival-off protect against the outlier failure mode and bad
seeds documented in independent CPU testing. For the paper/Faiss behavior:

```r
fit <- emeans(X, n_clusters = k, init = "random", revival_threshold = NULL)
```

## When it helps

Speed grows with total assignment work `n x k x d`. On small problems
(`n·k·d < 10^8`) the benefit is robustness and reproducibility rather than
time; from roughly `10^9` upward, expect multi-x speedups versus
multi-start `stats::kmeans` at within about 1–2% of its loss. See
`vignettes/emeans-intro.Rmd` for a worked outlier-resistance example.

**Algorithm deep-dive**: [emeans-vs-kmeans.pdf](https://github.com/cioran0/miscdocs/blob/main/emeans-vs-kmeans.pdf) — Lloyd vs. Hartigan–Wong vs. e-means vs. this package.

**Add'l comparison benchmarks/visualizations** (reference algorithm implementation, differs mildly): [Enrique Toledo (`toledom`) - e-means implementations compared on MNIST ](https://toledoem.github.io/emeansR/articles/impl-benchmark.html) These are quite a bit nicer to look at than my note and probably explain things more succinctly.

## Crediting

The algorithm and scaling laws are from:

> Bessa, S., Mazaré, P.-E., Szilvasy, G., Touvron, H., Picard, D., Douze, M.,
> and Jégou, H. (2026). "e-means: outperforming k-means (in one-tenth the
> epochs)." arXiv:2611.09501.

The CPU-oriented default design adapts ideas from Samanvya Tripathi's
independent Python port (`sacredvoid/emeans`), which contributed no code to
this package. Maintained by Michael Murdoch
([cioran0](https://github.com/cioran0)).
