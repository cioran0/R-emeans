#' Exponential Moving Average K-Means (e-means)
#'
#' Fast mini-batch k-means clustering using exponential moving average (EMA)
#' centroid updates, subsampled \code{k-means++} seeding, cosine step-size
#' decay, and optional dead-cluster revival.
#'
#' @param x Numeric matrix or \code{data.frame} of shape \code{(n_samples, n_features)}.
#' @param n_clusters Integer number of centroids (default: \code{8L}).
#' @param n_epochs Numeric number of passes over the dataset; fractional values
#'   (such as \code{1.5}) are supported (default: \code{3.0}).
#' @param init Initialization method: \code{"k-means++"} (on a subsample of
#'   \code{max(10000, 20 * k)} rows), \code{"random"}, or a numeric matrix of
#'   shape \code{(n_clusters, ncol(x))} (default: \code{"k-means++"}).
#' @param batch_size Optional integer override for mini-batch size.
#' @param alpha0 Optional numeric override for peak EMA step size in \code{(0, 1]}.
#' @param batch_law Scaling law for automatic \code{batch_size} and \code{alpha0}:
#'   \code{"auto"} (selects \code{"quality"} when \code{ncol(x) <= 16}, else
#'   \code{"throughput"}), \code{"quality"}, or \code{"throughput"}.
#' @param revival_threshold Numeric threshold as a fraction of mean cluster
#'   mass below which a cluster is split/revived. Default \code{0.0} disables
#'   revival; \code{NULL} applies the paper/Faiss rule (\code{0.1} of mean mass).
#' @param random_state Optional numeric/integer RNG seed. Restores the caller's
#'   \code{.Random.seed} on exit.
#' @param n_threads Integer number of BLAS/OpenMP threads to use during fitting
#'   via \code{RhpcBLASctl} (default: \code{1L} to prevent thread-sync overhead on
#'   small mini-batches; \code{NULL} leaves the session's current BLAS settings
#'   untouched).
#'
#' @return An object of class \code{"emeans"} containing:
#' \describe{
#'   \item{cluster_centers}{Numeric matrix of final centroids with dimensions \code{(n_clusters, ncol(x))}.}
#'   \item{labels}{Integer vector of 1-based cluster assignments of length \code{nrow(x)}.}
#'   \item{inertia}{Total within-cluster sum of squared Euclidean distances.}
#'   \item{n_iter}{Total number of mini-batch EMA steps executed.}
#'   \item{batch_size}{Effective mini-batch size used.}
#'   \item{alpha0}{Effective initial EMA step size used.}
#'   \item{n_splits}{Number of dead-cluster splits performed during training.}
#' }
#' @export
emeans <- function(x,
                   n_clusters = 8L,
                   n_epochs = 3.0,
                   init = "k-means++",
                   batch_size = NULL,
                   alpha0 = NULL,
                   batch_law = c("auto", "quality", "throughput"),
                   revival_threshold = 0.0,
                   random_state = NULL,
                   n_threads = 1L) {
  if (is.data.frame(x)) {
    x <- as.matrix(x)
  }
  if (!is.matrix(x) || !is.numeric(x)) {
    stop("`x` must be a numeric matrix or data.frame.", call. = FALSE)
  }
  if (!is.double(x)) {
    storage.mode(x) <- "double"
  }
  if (anyNA(x) || any(!is.finite(x))) {
    stop("`x` must not contain NA, NaN, or Inf values.", call. = FALSE)
  }

  n <- nrow(x)
  d <- ncol(x)
  if (n < 1L || d < 1L) {
    stop("`x` must have at least 1 row and 1 column.", call. = FALSE)
  }

  k <- as.integer(n_clusters)
  if (length(k) != 1L || is.na(k) || k < 1L || k > n) {
    stop("`n_clusters` must be an integer between 1 and nrow(x).", call. = FALSE)
  }
  if (!is.numeric(n_epochs) || length(n_epochs) != 1L || is.na(n_epochs) || n_epochs <= 0) {
    stop("`n_epochs` must be a positive number.", call. = FALSE)
  }

  batch_law <- match.arg(batch_law)
  if (batch_law == "auto") {
    batch_law <- if (d <= 16L) "quality" else "throughput"
  }

  if (is.null(batch_size)) {
    if (batch_law == "quality") {
      raw_bs <- round(max(128, min(n, 16 * k)))
    } else {
      raw_bs <- round(max(256, min(n, 64 * k, sqrt(n) * 4)))
    }
    batch_size <- as.integer(max(1L, min(n, raw_bs)))
  } else {
    if (!is.numeric(batch_size) || length(batch_size) != 1L || is.na(batch_size) || batch_size < 1) {
      stop("`batch_size` must be a positive integer.", call. = FALSE)
    }
    batch_size <- as.integer(max(1L, min(n, batch_size)))
  }

  if (is.null(alpha0)) {
    n_batches_per_epoch <- max(1.0, n / batch_size)
    if (batch_law == "quality") {
      alpha0 <- min(0.5, max(0.02, 2.0 / sqrt(n_batches_per_epoch)))
    } else {
      alpha0 <- min(0.8, max(0.05, 4.0 / sqrt(n_batches_per_epoch)))
    }
  } else {
    alpha0 <- as.numeric(alpha0)
    if (length(alpha0) != 1L || is.na(alpha0) || alpha0 <= 0 || alpha0 > 1) {
      stop("`alpha0` must be in (0, 1].", call. = FALSE)
    }
  }

  if (is.null(revival_threshold)) {
    rev_thresh <- 0.1
  } else {
    rev_thresh <- as.numeric(revival_threshold)
    if (length(rev_thresh) != 1L || is.na(rev_thresh) || rev_thresh < 0) {
      stop("`revival_threshold` must be NULL or a non-negative number.", call. = FALSE)
    }
  }

  init_centers <- matrix(0.0, nrow = 1L, ncol = 1L)
  if (is.matrix(init)) {
    if (!is.numeric(init) || nrow(init) != k || ncol(init) != d) {
      stop("Custom `init` matrix must have dimensions (n_clusters, ncol(x)).", call. = FALSE)
    }
    if (anyNA(init) || any(!is.finite(init))) {
      stop("Custom `init` matrix must not contain NA, NaN, or Inf values.", call. = FALSE)
    }
    init_mode <- "matrix"
    init_centers <- init
    storage.mode(init_centers) <- "double"
  } else if (is.character(init) && length(init) == 1L && init %in% c("k-means++", "random")) {
    init_mode <- init
  } else {
    stop("`init` must be \"k-means++\", \"random\", or a numeric matrix.", call. = FALSE)
  }

  if (!is.null(n_threads)) {
    if (!is.numeric(n_threads) || length(n_threads) != 1L || is.na(n_threads) || n_threads < 1) {
      stop("`n_threads` must be NULL or a positive integer.", call. = FALSE)
    }
    n_threads <- as.integer(n_threads)
    if (requireNamespace("RhpcBLASctl", quietly = TRUE)) {
      old_blas_threads <- RhpcBLASctl::blas_get_num_procs()
      old_omp_threads  <- RhpcBLASctl::omp_get_max_threads()

      on.exit({
        if (!is.null(old_blas_threads) && !is.na(old_blas_threads) && old_blas_threads > 0L) {
          RhpcBLASctl::blas_set_num_threads(old_blas_threads)
        }
        if (!is.null(old_omp_threads) && !is.na(old_omp_threads) && old_omp_threads > 0L) {
          RhpcBLASctl::omp_set_num_threads(old_omp_threads)
        }
      }, add = TRUE)

      RhpcBLASctl::blas_set_num_threads(n_threads)
      RhpcBLASctl::omp_set_num_threads(n_threads)
    }
  }

  if (!is.null(random_state)) {
    if (!is.numeric(random_state) || length(random_state) != 1L || is.na(random_state) || !is.finite(random_state)) {
      stop("`random_state` must be NULL or a single finite integer.", call. = FALSE)
    }
    safe_seed <- as.integer(abs(random_state) %% 2147483647)

    has_seed <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
    if (has_seed) {
      old_seed <- get(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
    }
    on.exit({
      if (has_seed) {
        assign(".Random.seed", old_seed, envir = .GlobalEnv)
      } else if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
        rm(".Random.seed", envir = .GlobalEnv)
      }
    }, add = TRUE)
    set.seed(safe_seed)
  }

  fit <- emeans_cpp(
    X = x,
    k = k,
    n_epochs = as.numeric(n_epochs),
    init_mode = init_mode,
    init_centers = init_centers,
    batch_size = batch_size,
    alpha0 = alpha0,
    revival_threshold = rev_thresh
  )

  structure(
    list(
      cluster_centers = fit$cluster_centers,
      labels          = as.integer(fit$labels),
      inertia         = fit$inertia,
      n_iter          = as.integer(fit$n_iter),
      batch_size      = batch_size,
      alpha0          = alpha0,
      n_splits        = as.integer(fit$n_splits)
    ),
    class = "emeans"
  )
}

#' Predict Nearest Cluster for New Data
#'
#' @param object A fitted \code{"emeans"} object.
#' @param newdata Numeric matrix or \code{data.frame} with \code{ncol(cluster_centers)} columns.
#' @param ... Unused.
#' @return Integer vector of 1-based cluster indices.
#' @export
predict.emeans <- function(object, newdata, ...) {
  if (is.data.frame(newdata)) {
    newdata <- as.matrix(newdata)
  }
  if (!is.matrix(newdata) || !is.numeric(newdata) || ncol(newdata) != ncol(object$cluster_centers)) {
    stop("`newdata` must be a numeric matrix with the same number of columns as training data.", call. = FALSE)
  }
  if (anyNA(newdata) || any(!is.finite(newdata))) {
    stop("`newdata` must not contain NA, NaN, or Inf values.", call. = FALSE)
  }
  if (!is.double(newdata)) {
    storage.mode(newdata) <- "double"
  }

  C <- object$cluster_centers
  x_norms <- rowSums(newdata^2)
  c_norms <- rowSums(C^2)
  dists <- outer(x_norms, c_norms, "+") - 2 * tcrossprod(newdata, C)
  max.col(-dists, ties.method = "first")
}

#' Print Summary of an emeans Fit
#'
#' @param x A fitted \code{"emeans"} object.
#' @param ... Unused.
#' @return The input object \code{x}, invisibly.
#' @export
print.emeans <- function(x, ...) {
  cat(sprintf(
    "e-means clustering with %d clusters (d = %d)\n",
    nrow(x$cluster_centers), ncol(x$cluster_centers)
  ))
  cat(sprintf(
    "  Inertia: %.4f | Steps: %d | Batch size: %d | alpha0: %.4f | Splits: %d\n",
    x$inertia, x$n_iter, x$batch_size, x$alpha0, x$n_splits
  ))
  invisible(x)
}
