#' Apply a registration to another image
#'
#' Applies the transformations found by [register_images()] to a new image, for
#' example another channel of the `moving` image: the coarse `transformation`
#' first, then the B-spline (`bspline_transformation`), which is kept in the
#' registration result as an R object, so no transformation file is needed.
#'
#' @param image The image to transform: anything [register_images()] accepts as
#'   `moving`. It must be on the same pixel grid as the `moving` image the
#'   registration was computed from (same size and orientation).
#' @param registration The result of `register_images(..., fine_alignment =
#'   "b-spline")`, or a copy read back with [readRDS()].
#' @param ... Passed on to the image conversion, e.g. `channel = 2` to transform
#'   the second channel of a multi-channel image.
#'
#' @details
#' Like `fine_alignment = "b-spline"`, this needs the 'SimpleITK' package, see
#' [register_images()]. Applying the registration to the `moving` image itself
#' reproduces the `aligned_image` of the result.
#'
#' @return A numeric matrix with the dimensions of the `fixed` image
#'   (rows = y, columns = x; for 'EBImage' use `EBImage::Image(t(x))`).
#'
#' @export
apply_registration <- function(image, registration, ...) {
  bspline <- registration$bspline_transformation
  if (is.null(registration$transformation) || is.null(bspline)) {
    stop("'registration' needs a `transformation` and a `bspline_transformation`, ",
         "as from register_images(..., fine_alignment = \"b-spline\").", call. = FALSE)
  }
  check_simpleitk()
  # the grid of the fixed image, as (x, y)
  size <- suppressWarnings(as.integer(bspline$Size))
  if (length(size) != 2 || anyNA(size)) {
    stop("'registration$bspline_transformation' has no valid image `Size`.", call. = FALSE)
  }
  coarse <- warpimage_cpp(as_img_matrix(image, ...), registration$transformation,
                          size[2], size[1])
  bspline(coarse, bspline)
}
