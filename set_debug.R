#setwd("emeans")
#pkgbuild::check_build_tools(debug = TRUE)
#pkgbuild::compile_dll()
# 1. Confirm src/emeans.dll actually exists and loads into R
#pkgload::load_all()

# 2. Run roxygenise using the current R process (bypasses callr traceback hiding)
#roxygen2::roxygenise(load_code = pkgload::load_all)
#setwd("C:/src_/R-emeans/emeans")

# 1. Generate RcppExports and compile src/emeans.cpp -> src/emeans.dll
#Rcpp::compileAttributes()
#pkgbuild::compile_dll()

# 2. Generate man/*.Rd help files and NAMESPACE
#roxygen2::roxygenise(load_code = pkgload::load_all)

# 3. Run your testthat suite to verify everything works
#devtools::test()
# 1. Confirm the compiled Windows DLL exists
file.exists("src/emeans.dll")

# 2. Confirm man/*.Rd files were generated
list.files("man")

# 3. Run testthat with an explicit progress reporter so results print even in Rscript
testthat::test_local(reporter = "progress")