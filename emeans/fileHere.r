setwd("C:/src_/R-emeans/emeans")

# 1. Fix Makevars / Makevars.win (explicit space via empty variable avoids -fopenmp-LC: concatenation)
makevars_fixed <- c(
  "CXX_STD = CXX17",
  "SPACE =",
  "PKG_CXXFLAGS = $(SHLIB_OPENMP_CXXFLAGS)",
  "PKG_LIBS = $(SHLIB_OPENMP_CXXFLAGS)$(SPACE) $(LAPACK_LIBS)$(SPACE) $(BLAS_LIBS)$(SPACE) $(FLIBS)"
)
writeLines(makevars_fixed, "src/Makevars")
writeLines(makevars_fixed, "src/Makevars.win")

# 2. Update deprecated dists.row(i).min(min_idx) -> index_min() in src/emeans.cpp
cpp <- readLines("src/emeans.cpp")
cpp <- sub("arma::uword min_idx = 0;", "arma::uword min_idx = dists.row(i).index_min();", cpp, fixed = TRUE)
cpp <- sub("double min_val = dists.row(i).min(min_idx);", "double min_val = dists(i, min_idx);", cpp, fixed = TRUE)
writeLines(cpp, "src/emeans.cpp")

# 3. Clean stale object files, recompile DLL, generate Rd docs, and run unit tests
unlink(c("src/emeans.o", "src/RcppExports.o", "src/emeans.dll"))
Rcpp::compileAttributes()
pkgbuild::compile_dll(quiet = FALSE)
roxygen2::roxygenise(load_code = pkgload::load_all)
print(testthat::test_local(reporter = "summary"))