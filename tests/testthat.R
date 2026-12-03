library(testthat)

# On CI (e.g. R-universe), download LibTorch before torch is loaded in this session
if (nzchar(system.file(package = "torch"))) {
  system2(
    file.path(R.home("bin"), "Rscript"),
    c("-e", shQuote("if (!torch::torch_is_installed()) torch::install_torch()"))
  )
}

library(img.matching)
test_check("img.matching")
