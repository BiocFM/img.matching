library(testthat)

# Skip non-Darwin aarch64 builds in R-universe tests
torch_supported <- !(R.version$arch == "aarch64" && Sys.info()[["sysname"]] != "Darwin")
if (identical(Sys.getenv("CI"), "true") &&
    torch_supported &&
    nzchar(system.file(package = "torch"))) {
  system2(
    file.path(R.home("bin"), "Rscript"),
    c("-e", shQuote("if (!torch::torch_is_installed()) torch::install_torch()"))
  )
}

library(img.matching)
test_check("img.matching")
