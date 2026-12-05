# Skip B-spline tests where SimpleITK (with Elastix) is not available. tests/testthat.R
# installs it when it can, but SimpleITK has no binary on every platform / R version.
skip_if_no_simpleitk <- function() {
  testthat::skip_if_not_installed("SimpleITK")
  testthat::skip_if(inherits(try(.check_simpleitk(), silent = TRUE), "try-error"),
                    "SimpleITK without Elastix")
}
