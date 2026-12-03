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
