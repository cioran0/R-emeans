library(testthat)

make_blobs <- function(n_per_cluster = 400L, centers_mat) {
  k <- nrow(centers_mat)
  d <- ncol(centers_mat)
  X_list <- vector("list", k)
  for (j in seq_len(k)) {
    pts <- matrix(rnorm(n_per_cluster * d, sd = 0.4), nrow = n_per_cluster, ncol = d)
    X_list[[j]] <- sweep(pts, 2, centers_mat[j, ], "+")
  }
  do.call(rbind, X_list)
}

test_that("default emeans recovers well-separated clusters and matches Lloyd inertia", {
  set.seed(101)
  true_centers <- rbind(c(0,0,0,0), c(8,8,8,8), c(-8,8,-8,8), c(8,-8,8,-8))
  X <- make_blobs(500L, true_centers)

  fit <- emeans(X, n_clusters = 4L, n_epochs = 3, random_state = 42)
  km  <- stats::kmeans(X, centers = 4L, nstart = 5)

  expect_s3_class(fit, "emeans")
  expect_equal(dim(fit$cluster_centers), c(4L, 4L))
  expect_length(fit$labels, nrow(X))
  expect_true(all(fit$labels %in% 1:4))
  expect_equal(fit$n_splits, 0L)
  expect_lt(fit$inertia, km$tot.withinss * 1.025)
})

test_that("outlier protection: default revival_threshold = 0 avoids orphan tail explosion", {
  set.seed(202)
  X <- rbind(
    matrix(rnorm(1000 * 5, mean = 0, sd = 0.5), ncol = 5),
    matrix(rnorm(1000 * 5, mean = 10, sd = 0.5), ncol = 5),
    matrix(rnorm(5 * 5, mean = 100, sd = 0.1), ncol = 5)
  )

  fit_safe  <- emeans(X, n_clusters = 3L, n_epochs = 3, random_state = 7)
  fit_paper <- emeans(X, n_clusters = 3L, n_epochs = 3, init = "random",
                      revival_threshold = NULL, random_state = 7)
  expect_equal(fit_safe$n_splits, 0L)
  expect_gt(fit_paper$inertia, fit_safe$inertia * 5)
})

test_that("random_state (including >32-bit seeds) is deterministic and restores .Random.seed", {
  set.seed(999)
  X <- matrix(rnorm(600 * 6), ncol = 6)
  runif(5)
  seed_before <- .Random.seed

  fit1 <- emeans(X, n_clusters = 4L, random_state = 12345678901)
  expect_identical(seed_before, .Random.seed)

  fit2 <- emeans(X, n_clusters = 4L, random_state = 12345678901)
  expect_equal(fit1$cluster_centers, fit2$cluster_centers)
  expect_identical(fit1$labels, fit2$labels)
})

test_that("batch_law routing, fractional epochs, and custom init work", {
  set.seed(303)
  X_low  <- matrix(rnorm(1000 * 8), ncol = 8)
  X_high <- matrix(rnorm(1000 * 32), ncol = 32)

  expect_equal(emeans(X_low, batch_law = "auto", random_state = 1)$batch_size,
               emeans(X_low, batch_law = "quality", random_state = 1)$batch_size)
  expect_equal(emeans(X_high, batch_law = "auto", random_state = 1)$batch_size,
               emeans(X_high, batch_law = "throughput", random_state = 1)$batch_size)
  expect_equal(emeans(X_low, n_clusters = 4L, n_epochs = 0.5, batch_size = 100L, random_state = 1)$n_iter, 5L)

  init_mat <- X_low[1:3, , drop = FALSE]
  fit_mat  <- emeans(X_low, n_clusters = 3L, init = init_mat, random_state = 1)
  expect_equal(dim(fit_mat$cluster_centers), c(3L, 8L))
})

test_that("edge cases, S3 methods, and RhpcBLASctl thread restoration work", {
  set.seed(606)
  X <- matrix(rnorm(60 * 4), ncol = 4)
  fit_k1 <- emeans(X, n_clusters = 1L, random_state = 1)
  expect_equal(as.numeric(fit_k1$cluster_centers), colMeans(X), tolerance = 1e-10)

  fit_k3 <- emeans(X, n_clusters = 3L, random_state = 1)
  expect_identical(predict(fit_k3, X), fit_k3$labels)
  expect_invisible(print(fit_k3))

  skip_if_not_installed("RhpcBLASctl")
  orig_blas <- RhpcBLASctl::blas_get_num_procs()
  orig_omp  <- RhpcBLASctl::omp_get_max_threads()
  emeans(X, n_clusters = 3L, n_threads = 1L, random_state = 1)
  expect_identical(RhpcBLASctl::blas_get_num_procs(), orig_blas)
  expect_identical(RhpcBLASctl::omp_get_max_threads(), orig_omp)
})
