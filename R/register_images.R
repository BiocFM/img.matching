#' Register two images
#'
#' Detects keypoints (SIFT or SuperPoint), matches them with FLANN and
#' Lowe's ratio test, and estimates a transform mapping `moving` onto `fixed`.
#' Optionally, the alignment is refined with a non-rigid B-spline registration
#' (see `fine_alignment`).
#'
#' @param moving,fixed (image1 and image 2).
#' @param detector Keypoint detector: `"sift"`, `"superpoint"` or `"roma"`.
#' @param transformation Coarse transformation estimated from the matches:
#'   `"affine"` or `"homography"`.
#' @param fine_alignment Fine alignment after the coarse transformation:
#'   `"none"` (default) or `"b-spline"`, a non-rigid B-spline registration of
#'   the coarse-aligned `moving` image to `fixed` with Elastix (multi-resolution,
#'   mutual information), as in the VoltRon package. Needs the 'SimpleITK'
#'   package, see Details.
#' @param max_keypoints the number of keypoints for SIFT
#' @param model_path the path to the scripted model, if not provided, the default model will be used.
#' @param device device
#' @param verbose verbose
#'
#' @details
#' `fine_alignment = "b-spline"` uses the 'SimpleITK' package (>= 2.5.7, which
#' includes Elastix). It is not on CRAN; install it from R-universe with
#' ```
#' install.packages("SimpleITK.foyer",
#'                  repos = "https://simpleitk.r-universe.dev", type = "source")
#' SimpleITK.foyer::install_simpleitk()
#' ```
#' The Elastix parameters are in
#' `system.file("extdata", "bspline_map.txt", package = "img.matching")`.
#'
#' @importFrom hfhub hub_download
#'
#' @return A list with the `transformation` (2 x 3 affine or 3 x 3 homography
#'   matrix mapping `moving` onto `fixed` pixel coordinates), `keypoints1`,
#'   `keypoints2`, `matches` and `stats`. With `fine_alignment = "b-spline"`,
#'   also `aligned_image`: `moving` aligned onto `fixed` by the coarse
#'   transformation and the B-spline, a numeric matrix with the dimensions of
#'   `fixed` (rows = y, columns = x; for 'EBImage' use
#'   `EBImage::Image(t(aligned_image))`), and `bspline_transformation`: the
#'   fitted B-spline transform, an Elastix parameter map as a named list of
#'   character vectors (e.g. `GridSize`, `GridSpacing` and `TransformParameters`,
#'   the control-point coefficients). It maps the coarse-aligned `moving` image
#'   onto `fixed`, so it is applied after `transformation`.
#'
#' @export
register_images <- function(moving, fixed,
                            detector = c("sift", "superpoint", "roma"),
                            transformation = c("affine", "homography"),
                            fine_alignment = c("none", "b-spline"),
                            max_keypoints = 20000,
                            model_path = NULL,
                            device = "cpu",
                            verbose = FALSE){

  detector <- match.arg(detector)
  transformation <- match.arg(transformation)
  fine_alignment <- match.arg(fine_alignment)
  # fail before the (possibly slow) coarse registration
  if (fine_alignment == "b-spline") check_simpleitk()
  imgm <- as_img_matrix(moving)
  imgf <- as_img_matrix(fixed)

  show_result <- function(name, res) {
    cat("\n=====", name, "=====\n")
    print(unlist(res$stats))
    cat("\n ===== Transformation =====\n")
    cat("Transformation:\n")
    print(res$transformation)
  }

  # check lantern
  ensure_lantern()

  if (detector == "sift"){
    res <- registerimages_cpp(image1 = imgm,
                              image2 = imgf,
                              parameters = list(detection = "SIFT",
                                                transformation = transformation))
    show_result("SIFT", res)
  } else if(detector == "superpoint"){
    if(is.null(model_path)){
      message("Using default SuperPoint model from 'biocfm/img.matching' at HuggingFace!")
      model_path <- hub_download("biocfm/img.matching", "superpoint_scripted.pt")
    }
    res <- registerimages_cpp(
      image1 = imgm,
      image2 = imgf,
      parameters = list(detection  = "SuperPoint",
                        model_path = model_path,
                        device = device))
    show_result("SuperPoint", res)
  } else if(detector == "roma"){
    if(is.null(model_path)){
      message("Using default RoMa model from 'biocfm/img.matching' at HuggingFace!")
      model_path <- hub_download("biocfm/img.matching", "roma_outdoor_traced_cpu.pt")
    }
    if(!device=="cpu")
      stop("The RoMa matcher can only be used with 'cpu' device!")
    res <- registerimages_cpp(
      image1 = imgm,
      image2 = imgf,
      parameters = list(detection  = "RoMa",
                        model_path = model_path,
                        device = device))
    show_result("RoMa", res)
  } else{
    stop("Detector is invalid. Choose either superpoint or sift")
  }

  if (fine_alignment == "b-spline") {
    message("Running B-spline fine alignment with SimpleITK (Elastix) ...")
    bspline_transformation <- .bspline_alignment(moving = moving,
                                                 fixed = fixed,
                                                 transformation = res$transformation,
                                                 verbose = verbose)
    res$aligned = bspline_transformation$image
    res$bspline_transformation <- bspline_transformation$transformation
  }
  invisible(res)
}
