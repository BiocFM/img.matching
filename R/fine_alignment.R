# B-spline fine alignment with SimpleITK (Elastix), as in the VoltRon package:
# the moving image is first warped onto the grid of the fixed image with the
# coarse transformation, then a non-rigid B-spline registration of the warped
# image to the fixed image is run with Elastix.

# Stops with installation instructions unless SimpleITK with Elastix is available.
check_simpleitk <- function() {
  install <- paste0(
    "  install.packages(\"SimpleITK.foyer\", ",
    "repos = \"https://simpleitk.r-universe.dev\", type = \"source\")\n",
    "  SimpleITK.foyer::install_simpleitk()"
  )
  if (!requireNamespace("SimpleITK", quietly = TRUE)) {
    stop("B-spline alignment needs the 'SimpleITK' package (>= 2.5.7). ",
         "Install it from R-universe with:\n", install, call. = FALSE)
  }
  if (!exists("ElastixImageFilter", envir = asNamespace("SimpleITK"), inherits = FALSE)) {
    stop("B-spline alignment needs 'SimpleITK' built with Elastix (>= 2.5.7). ",
         "Reinstall it with:\n",
         sub("install_simpleitk()", "install_simpleitk(force = TRUE)", install, fixed = TRUE),
         call. = FALSE)
  }
  invisible(TRUE)
}

# SimpleITK indexes images as (x, y): the transpose of our (rows = y, columns = x) matrices.
matrix_to_sitk <- function(x) {
  SimpleITK::Cast(SimpleITK::as.image(x), "sitkFloat32")
}

sitk_to_matrix <- function(img) {
  SimpleITK::as.array(img)
}

#' @importFrom EBImage affine channel
#' @noRd
.bspline_alignment <- function(moving, fixed, transformation, verbose = FALSE) {

  # check SimpleITK
  check_simpleitk()

  # Elastix needs single-channel images
  moving <- EBImage::channel(moving, "gray")
  fixed <- EBImage::channel(fixed, "gray")

  # coarse: warp the moving image onto the grid of the fixed image
  coarse <- EBImage::affine(x = moving,
                            m = t(transformation),
                            output.dim = dim(fixed)[1:2],
                            filter = "bilinear")

  # fine: Elastix writes its files to an output directory, so give it a fresh one
  outdir <- tempfile("img_matching_elastix_")
  dir.create(outdir)
  on.exit(unlink(outdir, recursive = TRUE), add = TRUE)
  elx <- SimpleITK::ElastixImageFilter()
  elx$SetOutputDirectory(outdir)
  if(!verbose)
    elx$LogToConsoleOff()
  elx$SetFixedImage(matrix_to_sitk(fixed))
  elx$SetMovingImage(matrix_to_sitk(coarse))
  elx$SetParameterMap(elx$ReadParameterFile(
    system.file("extdata", "bspline_map.txt", package = "img.matching", mustWork = TRUE)
  ))
  aligned <- tryCatch(
    elx$Execute(),
    error = function(e) {
      stop("B-spline fine alignment failed: ", conditionMessage(e), call. = FALSE)
    }
  )

  # keep the fitted transform. GetTransformParameterMap() is a pointer into C++
  # memory that cannot be inspected or serialised from R, so read it from the file
  # Elastix writes to its (temporary) output directory and keep it as a list.
  tp_file <- file.path(outdir, "TransformParameters.0.txt")
  if (!file.exists(tp_file)) {
    stop("B-spline fine alignment ran, but Elastix wrote no transform parameters.",
         call. = FALSE)
  }
  list(image = EBImage::Image(sitk_to_matrix(aligned)),
       transformation = .parse_elastix_parameters(readLines(tp_file)))
}

# Elastix parameter file lines -> named list of character vectors, one per
# "(Key value1 value2 ...)" line; quotes are dropped and values are kept as the
# strings Elastix wrote, so no precision is lost. Comment lines are ignored.
.parse_elastix_parameters <- function(lines) {
  lines <- trimws(lines[grepl("^\\s*\\(", lines)])
  body <- sub("\\)\\s*$", "", sub("^\\(", "", lines))
  key <- sub("\\s.*$", "", body)
  value <- trimws(sub("^\\S+\\s*", "", body))
  values <- lapply(value, function(v) {
    gsub("\"", "", regmatches(v, gregexpr("\"[^\"]*\"|[^ ]+", v))[[1]])
  })
  stats::setNames(values, key)
}

# Applies a B-spline transform (an Elastix parameter map as a list, see
# bspline_alignment()) to an image on the grid of fixed, i.e. after the coarse warp.
# Needs no parameter file: Transformix refuses an empty map, so it is seeded with an
# in-memory default map and every entry of the saved transform is set on top of it
# (the leftover defaults are registration settings, which Transformix ignores).
# image: an EBImage Image or a numeric matrix with the dimensions of fixed, i.e. one
# channel, or an Image with several channels / frames (e.g. colour), which is
# transformed channel by channel. Returns an Image with the dimensions and colour
# mode of the input. As the transform was fitted on the coarse-warped image, a
# moving image must be warped onto the fixed grid first, see .bspline_alignment().
bspline <- function(image, parameters, verbose = TRUE) {
  check_simpleitk()
  is_image <- methods::is(image, "Image")
  data <- if (is_image) EBImage::imageData(image) else image
  d <- dim(data)
  if (!is.numeric(data) || !length(d) %in% c(2L, 3L)) {
    stop("'image' must be a numeric matrix or an Image with one or several channels.",
         call. = FALSE)
  }
  if (length(d) == 2L) {
    return(EBImage::Image(.bspline_channel(data, parameters, verbose)))
  }
  channels <- lapply(seq_len(d[3]), function(i) {
    .bspline_channel(data[, , i], parameters, verbose)
  })
  EBImage::Image(array(unlist(channels, use.names = FALSE), dim = d),
                 colormode = if (is_image) EBImage::colorMode(image) else EBImage::Grayscale)
}

# One channel: numeric matrix (rows = y, columns = x) -> numeric matrix.
.bspline_channel <- function(image, parameters, verbose) {
  outdir <- tempfile("img_matching_transformix_")
  dir.create(outdir)
  on.exit(unlink(outdir, recursive = TRUE), add = TRUE)

  tfx <- SimpleITK::TransformixImageFilter()
  tfx$SetOutputDirectory(outdir)
  if(!verbose)
    tfx$LogToConsoleOff()
  tfx$SetMovingImage(matrix_to_sitk(image))
  tfx$SetTransformParameterMap(SimpleITK::ElastixImageFilter()$GetDefaultParameterMap("bspline"))
  for (key in names(parameters)) tfx$SetTransformParameter(key, parameters[[key]])
  sitk_to_matrix(tfx$Execute())
}
