#' Register two images
#'
#' Detects keypoints with SIFT, SuperPoint or RoMa methods. SIFT and SuperPoint
#' keypoints are matched with the FLANN method. An optional refinement of
#' alignment can be performed using a non-rigid B-spline registration
#' (see `fine_alignment`).
#'
#' @param moving,fixed an object of Image class
#' @param detector Keypoint detector: `"sift"`, `"superpoint"` or `"roma"`.
#' @param transformation Coarse transformation estimated from the matches:
#'   `"affine"` or `"homography"`. A `"homography"` cannot be combined with
#'   `fine_alignment = "b-spline"`.
#' @param fine_alignment Fine alignment after the coarse transformation:
#'   `"none"` (default) or `"b-spline"`, a non-rigid B-spline registration of
#'   the coarse-aligned `moving` image to `fixed` with Elastix (multi-resolution,
#'   mutual information). Needs the 'SimpleITK' package, see Details.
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
#'
#' @importFrom hfhub hub_download
#'
#' @return A list with the transformations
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

  # arguments
  detector <- match.arg(detector)
  transformation <- match.arg(transformation)
  fine_alignment <- match.arg(fine_alignment)

  # check coarse-to-fine transformations
  if (fine_alignment == "b-spline") {
    # the coarse warp of the B-spline step is an affine (2 x 3) transformation
    if (transformation == "homography") {
      stop("fine_alignment = \"b-spline\" needs an affine coarse transformation, ",
           "not a homography. Use transformation = \"affine\".", call. = FALSE)
    }

    # check SimpleITK
    .check_simpleitk()
  }

  # convert to grayscale
  imgm <- as_gray(moving)
  imgf <- as_gray(fixed)

  # show method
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
    coarse <- EBImage::affine(x = EBImage::Image(t(imgm)),
                              m = t(res$transformation),
                              output.dim = rev(dim(imgf)), filter = "bilinear")

    message("Running B-spline fine alignment with SimpleITK (Elastix) ...")
    bspline_transformation <- .bspline_alignment(moving = coarse,
                                                 fixed = EBImage::Image(t(imgf)),
                                                 verbose = verbose)
    res$bspline_transformation <- bspline_transformation$transformation
  }
  invisible(res)
}
