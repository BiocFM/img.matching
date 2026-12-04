skip_if_not_installed("SimpleITK")
skip_if(inherits(try(check_simpleitk(), silent = TRUE), "try-error"),
        "SimpleITK without Elastix")

# A small gray image, a smoothly deformed copy of it, and the B-spline fitted to
# bring the copy back (identity coarse transformation, so the copy is already on
# the grid of the fixed image).
fixed <- EBImage::resize(nuclei_image(), w = 200, h = 200)
moving <- EBImage::Image(deform_image(EBImage::imageData(fixed), amplitude = 4, period = 200))
fit <- .bspline_alignment(moving, fixed, cbind(diag(2), 0))

# RGB version of the moving image: the gray moving image is the first channel
rgb_from <- function(g) {
  d <- EBImage::imageData(g)
  EBImage::Image(array(c(d, d^2, 1 - d), dim = c(dim(d), 3)), colormode = EBImage::Color)
}
moving_rgb <- rgb_from(moving)

test_that("bspline transforms a single-channel matrix and image", {
  from_matrix <- bspline(EBImage::imageData(moving), fit$transformation, verbose = FALSE)
  from_image <- bspline(moving, fit$transformation, verbose = FALSE)
  expect_s4_class(from_matrix, "Image")
  expect_equal(dim(from_matrix), dim(fixed))
  expect_equal(from_matrix, from_image)
  # same transform as the one applied by the registration itself
  expect_equal(EBImage::imageData(from_image), EBImage::imageData(fit$image),
               tolerance = 1e-5)
})

test_that("bspline transforms an RGB image channel by channel", {
  out <- bspline(moving_rgb, fit$transformation, verbose = FALSE)
  expect_s4_class(out, "Image")
  expect_equal(dim(out), c(dim(fixed), 3L))
  expect_equal(EBImage::colorMode(out), EBImage::colorMode(moving_rgb))

  # every channel is what the single-channel transform gives for it
  for (i in 1:3) {
    ch <- bspline(EBImage::imageData(moving_rgb)[, , i], fit$transformation, verbose = FALSE)
    expect_equal(EBImage::imageData(out)[, , i], EBImage::imageData(ch))
  }
  # channel 1 is the image the B-spline was fitted on
  expect_equal(EBImage::imageData(out)[, , 1], EBImage::imageData(fit$image),
               tolerance = 1e-5)
  # the channels are transformed independently, not mixed up
  expect_gt(max(abs(EBImage::imageData(out)[, , 1] - EBImage::imageData(out)[, , 3])), 0.1)
})

test_that("bspline rejects other inputs", {
  expect_error(bspline(letters, fit$transformation), "numeric matrix")
  expect_error(bspline(array(0, c(8, 8, 3, 2)), fit$transformation), "numeric matrix")
})
