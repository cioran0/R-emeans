// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include <cmath>
#include <algorithm>
#include <vector>

using namespace Rcpp;

arma::uvec r_randperm(int n, int m = -1) {
  if (m < 0 || m > n) m = n;
  std::vector<arma::uword> idx(n);
  for (int i = 0; i < n; ++i) {
    idx[i] = static_cast<arma::uword>(i);
  }
  for (int i = 0; i < m; ++i) {
    int j = i + static_cast<int>(std::floor(R::runif(0.0, static_cast<double>(n - i))));
    if (j >= n) j = n - 1;
    std::swap(idx[i], idx[j]);
  }
  arma::uvec out(m);
  for (int i = 0; i < m; ++i) {
    out(i) = idx[i];
  }
  return out;
}

arma::mat init_kmeans_pp(const arma::mat& X, int k) {
  int n = X.n_rows;
  int d = X.n_cols;
  int m = std::min(n, std::max(10000, 20 * k));

  arma::uvec pool = r_randperm(n, m);
  arma::mat X_sub = X.rows(pool);
  arma::vec x_sub_norms = arma::sum(arma::square(X_sub), 1);

  arma::mat centers(k, d, arma::fill::zeros);
  int first_idx = static_cast<int>(std::floor(R::runif(0.0, static_cast<double>(m))));
  if (first_idx >= m) first_idx = m - 1;
  centers.row(0) = X_sub.row(first_idx);

  arma::vec min_dist_sq(m);
  for (int i = 0; i < m; ++i) {
    double dist = arma::accu(arma::square(X_sub.row(i) - centers.row(0)));
    min_dist_sq(i) = std::max(0.0, dist);
  }

  for (int c = 1; c < k; ++c) {
    double total_dist = arma::accu(min_dist_sq);
    int next_idx = 0;

    if (total_dist <= 1e-12) {
      next_idx = static_cast<int>(std::floor(R::runif(0.0, static_cast<double>(m))));
      if (next_idx >= m) next_idx = m - 1;
    } else {
      double target = R::runif(0.0, total_dist);
      double cumsum = 0.0;
      next_idx = m - 1;
      for (int i = 0; i < m; ++i) {
        cumsum += min_dist_sq(i);
        if (cumsum >= target) {
          next_idx = i;
          break;
        }
      }
    }

    centers.row(c) = X_sub.row(next_idx);

    if (c < k - 1) {
      arma::rowvec new_c = centers.row(c);
      double new_c_norm = arma::accu(arma::square(new_c));
      arma::vec dots = X_sub * new_c.t();
      for (int i = 0; i < m; ++i) {
        double dist = std::max(0.0, x_sub_norms(i) + new_c_norm - 2.0 * dots(i));
        if (dist < min_dist_sq(i)) {
          min_dist_sq(i) = dist;
        }
      }
    }
  }

  return centers;
}

arma::uvec assign_batch(const arma::mat& X_b,
                        const arma::vec& x_b_norms,
                        const arma::mat& C,
                        const arma::vec& c_norms,
                        arma::vec* out_min_dists = nullptr) {
  int B = X_b.n_rows;

  arma::mat dists = -2.0 * (X_b * C.t());
  dists.each_col() += x_b_norms;
  dists.each_row() += c_norms.t();

  arma::uvec labels(B);
  if (out_min_dists != nullptr) {
    out_min_dists->set_size(B);
  }

  for (int i = 0; i < B; ++i) {
    arma::uword min_idx = dists.row(i).index_min();
    double min_val = dists(i, min_idx);
    labels(i) = min_idx;
    if (out_min_dists != nullptr) {
      (*out_min_dists)(i) = std::max(0.0, min_val);
    }
  }

  return labels;
}

// [[Rcpp::export]]
List emeans_cpp(const arma::mat& X,
                int k,
                double n_epochs,
                std::string init_mode,
                arma::mat init_centers,
                int batch_size,
                double alpha0,
                double revival_threshold) {
  Rcpp::RNGScope rng_scope;

  int n = X.n_rows;
  int d = X.n_cols;

  arma::vec x_norms = arma::sum(arma::square(X), 1);

  arma::mat C(k, d, arma::fill::zeros);
  if (init_mode == "matrix") {
    C = init_centers;
  } else if (init_mode == "random") {
    arma::uvec idx = r_randperm(n, k);
    C = X.rows(idx);
  } else {
    C = init_kmeans_pp(X, k);
  }

  arma::vec N(k, arma::fill::value(static_cast<double>(batch_size) / static_cast<double>(k)));
  arma::mat S = C.each_col() % N;

  int total_steps = std::max(1, static_cast<int>(std::ceil((n_epochs * static_cast<double>(n)) / static_cast<double>(batch_size))));
  int step = 0;
  int n_splits = 0;
  const double pi = std::acos(-1.0);

  arma::uvec perm = arma::regspace<arma::uvec>(0, n - 1);

  while (step < total_steps) {
    for (int i = 0; i < n - 1; ++i) {
      int j = i + static_cast<int>(std::floor(R::runif(0.0, static_cast<double>(n - i))));
      if (j >= n) j = n - 1;
      std::swap(perm(i), perm(j));
    }

    for (int start = 0; start < n && step < total_steps; start += batch_size) {
      int end = std::min(n - 1, start + batch_size - 1);
      arma::uvec batch_idx = perm.subvec(start, end);
      int B = batch_idx.n_elem;

      arma::mat X_b = X.rows(batch_idx);
      arma::vec x_b_norms = x_norms.elem(batch_idx);
      arma::vec c_norms = arma::sum(arma::square(C), 1);

      arma::uvec labels = assign_batch(X_b, x_b_norms, C, c_norms, nullptr);

      arma::vec batch_counts(k, arma::fill::zeros);
      arma::mat batch_sums(k, d, arma::fill::zeros);
      for (int i = 0; i < B; ++i) {
        arma::uword j = labels(i);
        batch_counts(j) += 1.0;
        batch_sums.row(j) += X_b.row(i);
      }

      double progress = static_cast<double>(step) / static_cast<double>(std::max(1, total_steps - 1));
      double alpha = 0.1 * alpha0 + 0.5 * (alpha0 - 0.1 * alpha0) * (1.0 + std::cos(pi * progress));
      double gamma = 1.0 - alpha;

      N = gamma * N + alpha * batch_counts;
      S = gamma * S + alpha * batch_sums;

      for (int j = 0; j < k; ++j) {
        if (N(j) > 1e-12) {
          C.row(j) = S.row(j) / N(j);
        }
      }

      if (revival_threshold > 0.0 && ((step + 1) % 5 == 0) && (progress < 0.85)) {
        double mean_mass = arma::mean(N);
        double cutoff = revival_threshold * mean_mass;

        for (int j = 0; j < k; ++j) {
          if (N(j) < cutoff) {
            arma::uword donor = N.index_max();
            if (donor != static_cast<arma::uword>(j) && N(donor) > 2.0 * cutoff) {
              arma::rowvec donor_c = C.row(donor);

              // Gather the points of the current batch assigned to the donor
              // (labels were computed at the start of this step). The split is
              // oriented along the donor's leading variance direction, with
              // separation set to the RMS projection of its points.
              std::vector<arma::uword> donor_rows;
              donor_rows.reserve(static_cast<size_t>(B));
              for (int i = 0; i < B; ++i) {
                if (labels(i) == donor) {
                  donor_rows.push_back(static_cast<arma::uword>(i));
                }
              }

              bool split_ok = false;
              arma::rowvec direction(d, arma::fill::zeros);
              double delta = 0.0;

              const int m_donor = static_cast<int>(donor_rows.size());
              if (m_donor >= 2) {
                arma::mat Xd(m_donor, d);
                for (int r = 0; r < m_donor; ++r) {
                  Xd.row(r) = X_b.row(donor_rows[static_cast<size_t>(r)]);
                }
                Xd.each_row() -= donor_c;

                // Power iteration for the top eigenvector of Xd' * Xd without
                // forming the d x d scatter matrix explicitly.
                arma::vec v(d);
                for (int col = 0; col < d; ++col) {
                  v(col) = R::rnorm(0.0, 1.0);
                }
                double v_norm = arma::norm(v);
                if (!(v_norm > 0.0)) {
                  v.zeros();
                  v(0) = 1.0;
                } else {
                  v /= v_norm;
                }
                for (int it = 0; it < 20; ++it) {
                  arma::vec Av = Xd.t() * (Xd * v);
                  double av_norm = arma::norm(Av);
                  if (!(av_norm > 0.0) || !std::isfinite(av_norm)) {
                    break;
                  }
                  v = Av / av_norm;
                }

                arma::vec proj = Xd * v;
                double rms = std::sqrt(std::max(0.0, arma::dot(proj, proj) / static_cast<double>(m_donor)));
                if (rms > 0.0 && std::isfinite(rms) && v.is_finite()) {
                  direction = v.t();
                  delta = rms;
                  split_ok = true;
                }
              }

              if (!split_ok) {
                // Fallback: isotropic perturbation scaled by the RMS centroid
                // radius so the magnitude adapts to the scale of the data.
                double rms_radius = std::sqrt(std::max(0.0, arma::mean(arma::sum(arma::square(C), 1))));
                double sigma = 0.01 * rms_radius;
                if (!(sigma > 0.0) || !std::isfinite(sigma)) {
                  sigma = 1e-3;
                }
                for (int col = 0; col < d; ++col) {
                  direction(col) = R::rnorm(0.0, sigma);
                }
                delta = 1.0;
              }

              arma::rowvec offset = delta * direction;
              C.row(donor) = donor_c + offset;
              C.row(j)     = donor_c - offset;

              double half_mass = 0.5 * N(donor);
              N(donor) = half_mass;
              N(j)     = half_mass;
              S.row(donor) = half_mass * C.row(donor);
              S.row(j)     = half_mass * C.row(j);
              n_splits += 1;
            }
          }
        }
      }

      step += 1;
    }
  }

  int eval_chunk = std::min(n, 65536);
  arma::uvec final_labels(n);
  arma::vec final_counts(k, arma::fill::zeros);
  arma::mat final_sums(k, d, arma::fill::zeros);
  double inertia = 0.0;

  arma::vec c_norms = arma::sum(arma::square(C), 1);
  for (int start = 0; start < n; start += eval_chunk) {
    int end = std::min(n - 1, start + eval_chunk - 1);
    arma::mat X_chunk = X.rows(start, end);
    arma::vec x_chunk_norms = x_norms.subvec(start, end);
    arma::vec min_dists;

    arma::uvec chunk_labels = assign_batch(X_chunk, x_chunk_norms, C, c_norms, &min_dists);
    final_labels.subvec(start, end) = chunk_labels;
    inertia += arma::accu(min_dists);

    for (arma::uword i = 0; i < chunk_labels.n_elem; ++i) {
      arma::uword j = chunk_labels(i);
      final_counts(j) += 1.0;
      final_sums.row(j) += X_chunk.row(i);
    }
  }

  for (int j = 0; j < k; ++j) {
    if (final_counts(j) > 0.0) {
      C.row(j) = final_sums.row(j) / final_counts(j);
    }
  }

  c_norms = arma::sum(arma::square(C), 1);
  inertia = 0.0;
  for (int start = 0; start < n; start += eval_chunk) {
    int end = std::min(n - 1, start + eval_chunk - 1);
    arma::mat X_chunk = X.rows(start, end);
    arma::vec x_chunk_norms = x_norms.subvec(start, end);
    arma::vec min_dists;

    final_labels.subvec(start, end) = assign_batch(X_chunk, x_chunk_norms, C, c_norms, &min_dists);
    inertia += arma::accu(min_dists);
  }

  arma::ivec r_labels = arma::conv_to<arma::ivec>::from(final_labels) + 1;

  return List::create(
    Named("cluster_centers") = C,
    Named("labels")          = r_labels,
    Named("inertia")         = inertia,
    Named("n_iter")          = step,
    Named("n_splits")        = n_splits
  );
}
