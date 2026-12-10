#' @references
#' Bessa, S., Mazaré, P.-E., Szilvasy, G., Touvron, H., Picard, D., Douze, M.,
#' and Jégou, H. (2026). "e-means: outperforming k-means (in one-tenth the
#' epochs)." arXiv:2611.09501. This package is a modification of that algorithm.
#'
#' The CPU-oriented default design — subsampled `k-means++` seeding with
#' dead-cluster revival off by default for outlier protection — adapts design
#' ideas from Samanvya Tripathi's independent Python implementation
#' (`sacredvoid/emeans`), which contributed no code to this package.
#' @keywords internal
"_PACKAGE"

## usethis namespace: start
#' @useDynLib emeansR, .registration = TRUE
#' @importFrom Rcpp sourceCpp
## usethis namespace: end
NULL
