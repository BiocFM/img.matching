# Skip if torch is not supported for a build
skip_if_torch_unsupported()

test_that("invalid fine_alignment is rejected", {
  m <- matrix(runif(64), 8, 8)
  expect_error(register_images(m, m, fine_alignment = "foo"), "should be one of")
})

test_that("b-spline cannot follow a homography", {
  m <- matrix(runif(64), 8, 8)
  # rejected before SimpleITK is even looked for, so no skip_if_no_simpleitk()
  expect_error(register_images(m, m, transformation = "homography",
                               fine_alignment = "b-spline"),
               "affine coarse transformation")
})

test_that("b-spline without SimpleITK fails early with installation instructions", {
  skip_if(requireNamespace("SimpleITK", quietly = TRUE), "SimpleITK is installed")
  m <- matrix(runif(64), 8, 8)
  expect_error(register_images(m, m, fine_alignment = "b-spline"), "SimpleITK.foyer")
})

# images
img <- nuclei_image()
ref <- EBImage::rotate(img, angle = 45)

test_that("SIFT+B-spline alignment", {
  skip_if_no_simpleitk()
  reg <- register_images(moving = img, fixed = ref, detector = "sift",
                         fine_alignment = "b-spline")
  expect_s4_class(reg$aligned, "Image")
  expect_equal(dim(reg$aligned), dim(ref))
  expect_type(reg$bspline_transformation, "list")
})
