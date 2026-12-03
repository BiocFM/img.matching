.state <- new.env(parent = emptyenv())
.state$lantern_ready <- FALSE

ensure_lantern <- function() {
  if (.state$lantern_ready) return(invisible(TRUE))
  if (!torch::torch_is_installed())
    stop("LibTorch is not installed. Run torch::install_torch() first.", call. = FALSE)
  lib_path <- file.path(torch::torch_install_path(), "lib")
  lantern_init_cpp(normalizePath(lib_path, winslash = "/", mustWork = TRUE))
  .state$lantern_ready <- TRUE
  invisible(TRUE)
}

.onLoad <- function(libname, pkgname) {
  if (torch::torch_is_installed()) try(ensure_lantern(), silent = TRUE)
}

.onAttach <- function(libname, pkgname) {
  if (!torch::torch_is_installed())
    packageStartupMessage("LibTorch is not installed: run torch::install_torch()")
}
