skip_if_torch_unsupported <- function() {
  testthat::skip_if(
    R.version$arch == "aarch64" && Sys.info()[["sysname"]] != "Darwin",
    "LibTorch is not available for this platform"
  )
}
