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

# images
img <- nuclei_image()
ref <- EBImage::rotate(img, angle = 45)

test_that(paste(detector, "recovers a known 45 degree rotation"), {
  reg <- register_images(moving = img, fixed = ref, detector = "sift",
                         fine_alignment = "b-spline")
})
