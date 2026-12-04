# Skip if torch is not supported for a build
skip_if_torch_unsupported()

test_that("invalid fine_alignment is rejected", {
  m <- matrix(runif(64), 8, 8)
  expect_error(register_images(m, m, fine_alignment = "foo"), "should be one of")
})

test_that("b-spline without SimpleITK fails early with installation instructions", {
  skip_if(requireNamespace("SimpleITK", quietly = TRUE), "SimpleITK is installed")
  m <- matrix(runif(64), 8, 8)
  expect_error(register_images(m, m, fine_alignment = "b-spline"), "SimpleITK.foyer")
})

test_that("warpimage_cpp applies affine and homography transformations", {
  m <- matrix(0, 40, 50)
  m[10, 20] <- 1                                   # row (y) 10, column (x) 20
  # shift by x = 5, y = 3, in the convention of register_images()$transformation
  A <- rbind(c(1, 0, 5), c(0, 1, 3))
  w <- warpimage_cpp(m, A, 45, 60)
  expect_equal(dim(w), c(45, 60))
  expect_equal(which(w == max(w), arr.ind = TRUE, useNames = FALSE), matrix(c(13, 25), 1))
  expect_equal(warpimage_cpp(m, rbind(A, c(0, 0, 1)), 45, 60), w)   # as a homography
  expect_equal(warpimage_cpp(m, diag(3)[1:2, ], 40, 50), m)         # identity
  expect_error(warpimage_cpp(m, diag(2), 40, 50), "2 x 3")
})

test_that("parse_elastix_parameters reads Elastix parameter file lines", {
  p <- parse_elastix_parameters(c(
    "// a comment", "(GridSize 7 7)", "(Transform \"BSplineTransform\")",
    "(TransformParameters -1.5 2e-3 0.1234567890123456)", "(ResultImageFormat \"a b\" \"c\")", ""
  ))
  expect_equal(p, list(GridSize = c("7", "7"), Transform = "BSplineTransform",
                       TransformParameters = c("-1.5", "2e-3", "0.1234567890123456"),
                       ResultImageFormat = c("a b", "c")))
})

test_that("apply_registration needs a b-spline registration", {
  m <- matrix(runif(64), 8, 8)
  expect_error(apply_registration(m, list(transformation = rbind(c(1, 0, 0), c(0, 1, 0)))),
               "bspline_transformation")
  expect_error(apply_registration(m, list()), "bspline_transformation")
})

test_that("b-spline fine alignment recovers a non-rigid deformation", {
  skip_if_not_installed("SimpleITK")
  skip_if_not(exists("ElastixImageFilter", envir = asNamespace("SimpleITK")),
              "SimpleITK was built without Elastix")
  # non-square, so that transposed images would be caught
  moving <- as_img_matrix(nuclei_image())[1:400, 1:320]
  # fixed: moving rotated (undone by the coarse affine) and smoothly deformed
  # (only undone by the B-spline)
  fixed <- deform_image(as_img_matrix(EBImage::rotate(EBImage::Image(t(moving)), angle = 30)))
  reg <- suppressMessages(
    register_images(moving, fixed, detector = "sift", fine_alignment = "b-spline")
  )
  expect_named(reg, c("transformation", "keypoints1", "keypoints2", "matches", "stats",
                      "aligned_image", "bspline_transformation"))
  expect_equal(dim(reg$aligned_image), dim(fixed))
  expect_true(all(is.finite(reg$aligned_image)))
  coarse <- warpimage_cpp(moving, reg$transformation, nrow(fixed), ncol(fixed))

  # the B-spline transform is kept as a plain R list, with the grid of fixed
  bs <- reg$bspline_transformation
  expect_type(bs, "list")
  expect_equal(bs$Transform, "BSplineTransform")
  expect_equal(as.integer(bs$Size), rev(dim(fixed)))        # (x, y) = (columns, rows)
  expect_length(bs$TransformParameters, 2 * prod(as.integer(bs$GridSize)))

  # it is complete: after a serialisation round trip, apply_registration() needs
  # nothing else and reproduces the aligned image ...
  rds <- tempfile(fileext = ".rds")
  on.exit(unlink(rds), add = TRUE)
  saveRDS(reg, rds)
  reg_saved <- readRDS(rds)
  expect_equal(apply_registration(moving, reg_saved), reg$aligned_image, tolerance = 1e-4)
  # ... and transforms a new image on the pixel grid of moving (the warps are
  # linear in the intensities, so a rescaled image gives a rescaled result)
  expect_equal(apply_registration(3 * moving, reg_saved), 3 * reg$aligned_image,
               tolerance = 1e-4)

  cor_coarse <- cor(as.vector(coarse), as.vector(fixed))
  cor_fine <- cor(as.vector(reg$aligned_image), as.vector(fixed))
  expect_gt(cor_fine, 0.9)
  expect_gt(cor_fine, cor_coarse + 0.2)
})
