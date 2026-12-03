# Download LibTorch on CI builds (e.g. R-universe) if it's missing
if (!torch::torch_is_installed())
  try(torch::install_torch(), silent = TRUE)
