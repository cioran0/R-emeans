setwd("C:/src_/R-emeans/emeans")

makevars_clean <- c(
  "PKG_LIBS = $(LAPACK_LIBS) $(BLAS_LIBS) $(FLIBS)"
)
writeLines(makevars_clean, "src/Makevars")
writeLines(makevars_clean, "src/Makevars.win")