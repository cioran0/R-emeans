Rcpp::compileAttributes()
roxygen2::roxygenise()
bad_urls <- urlchecker::url_check()
if (nrow(bad_urls) > 0L) stop("Broken URLs found.", call. = FALSE)
print(spelling::spell_check_package())
chk <- rcmdcheck::rcmdcheck(args = c("--no-manual", "--as-cran"),
                            build_args = c("--no-manual"),
                            error_on = "warning")
print(chk)
