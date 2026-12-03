test_that("invalid detector or transformation is rejected", {
  m <- matrix(runif(64), 8, 8)
  expect_error(register_images(m, m, detector = "foo"), "should be one of")
  expect_error(register_images(m, m, transformation = "foo"), "should be one of")
})

# detectors
detectors <- list(
  sift       = list(model_file = NULL),
  superpoint = list(model_file = "superpoint_scripted.pt"),
  roma       = list(model_file = "roma_outdoor_traced_cpu.pt")
)

# images
img <- nuclei_image()
ref <- EBImage::rotate(img, angle = 45)

for (detector in names(detectors)) {
  local({
    detector <- detector
    cfg <- detectors[[detector]]

    test_that(paste(detector, "recovers a known 45 degree rotation"), {

      # Skip if torch is not supported for a build
      skip_if_torch_unsupported()

      # if (!is.null(cfg$model_file)) skip_if_no_hf_model(cfg$model_file)

      reg <- register_images(moving = img, fixed = ref, detector = detector,
                             device = "cpu")

      expect_named(reg, c("transformation", "keypoints1", "keypoints2", "matches", "stats"))
      expect_equal(dim(reg$transformation), c(2, 3))
      expect_gt(reg$stats$n_inliers, 10)

      A <- reg$transformation
      expect_equal(abs(rotation_degrees(A)), 45, tolerance = 0.03)
      expect_equal(det(A[, 1:2]), 1, tolerance = 0.03)   # pure rotation: no scaling/shear
    })
  })
}

test_that("RoMa refuses non-cpu devices", {
  m <- matrix(runif(64 * 64), 64, 64)
  expect_error(
    suppressMessages(
      register_images(m, m, detector = "roma", model_path = "unused.pt", device = "mps")
    ),
    "only be used with 'cpu'"
  )
})
