#' Convert an image to a gray matrix
#'
#' Internal converter used by [register_images()]. Returns a grayscale
#' (height x width) matrix, indexed `[row, column]`. Colour images (RGB or RGBA,
#' alpha ignored) are converted to luminance, `0.299 R + 0.587 G + 0.114 B`,
#' whatever type of object they come in. Images from other packages (e.g. 'magick')
#' are not supported directly; convert them to an EBImage `Image` first.
#'
#' @param x An image: a matrix (taken to be height x width already), an EBImage
#'   `Image` (stored as width x height, so it is transposed), or the path to a tif
#'   or png file.
#' @param ... Passed to methods (e.g. `channel`).
#'   `channel` (default 1) picks the plane to use from an image with several
#'   gray channels or frames: an EBImage `Image` in `Grayscale` mode with a third
#'   dimension, or a multi-channel or multi-page tif. It is not used for colour
#'   images, which are converted to gray, nor for png files. Values are not
#'   rescaled, so a 16 bit tif keeps its 0-65535 range.
#' @keywords internal

setGeneric("as_gray", function(x, ...) standardGeneric("as_gray"))
