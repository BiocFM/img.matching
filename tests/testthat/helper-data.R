# Shared fixtures: the bundled nuclei image, and a copy rotated by 45 degrees.
nuclei_path <- function() {
  system.file("extdata", "nuclei.tif", package = "img.matching")
}

nuclei_image <- function() {
  EBImage::readImage(nuclei_path())
}

# Rotation angle (degrees) encoded in the linear part of a 2x3 transformation.
rotation_degrees <- function(A) {
  atan2(A[2, 1], A[1, 1]) * 180 / pi
}

# # Skip (rather than fail) when the default HuggingFace models can't be fetched,
# # e.g. offline CI. register_images() is then called WITHOUT model_path so its
# # own default-download path is what gets exercised.
# skip_if_no_hf_model <- function(file) {
#   testthat::skip_on_cran()
#   testthat::skip_if_not(torch::torch_is_installed(), "LibTorch is not installed")
#   tryCatch(
#     hfhub::hub_download("biocfm/img.matching", file),
#     error = function(e) testthat::skip(
#       paste0("Could not get '", file, "' from HuggingFace: ", conditionMessage(e))
#     )
#   )
#   invisible(TRUE)
# }
