#' Register two images
#'
#' Detects keypoints (SIFT or SuperPoint), matches them with FLANN and
#' Lowe's ratio test, and estimates a transform mapping `moving` onto `fixed`.
#'
#' @param moving,fixed (image1 and image 2).
#' @param detector Keypoint detector: `"sift"`, `"superpoint"` or "roma"``
#' @param transformation Keypoint detector: `"sift"`, `"superpoint"` or "roma"``
#' @param max_keypoints the number of keypoints for SIFT
#' @param model_path the path to the scripted model, if not provided, the default model will be used.
#' @param device device
#'
#' @importFrom hfhub hub_download
#'
#' @return An `img_registration` object.
#'
#' @export
register_images <- function(moving, fixed,
                            detector = c("sift", "superpoint", "roma"),
                            transformation = c("affine", "homography"),
                            max_keypoints = 20000,
                            model_path = NULL,
                            device = "cpu"){

  # check lantern
  ensure_lantern()

  detector <- match.arg(detector)
  transformation <- match.arg(transformation)
  imgm <- as_img_matrix(moving)
  imgf <- as_img_matrix(fixed)

  show_result <- function(name, res) {
    cat("\n=====", name, "=====\n")
    print(unlist(res$stats))
    cat("\n ===== Transformation =====\n")
    cat("Transformation:\n")
    print(res$transformation)
  }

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
  invisible(res)
}
