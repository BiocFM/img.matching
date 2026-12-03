test_that("matrices pass through unchanged", {
  m <- matrix(runif(64), 8, 8)
  expect_identical(as_img_matrix(m), m)
})

test_that("EBImage images become matrices of matching size", {
  img <- nuclei_image()
  m <- as_img_matrix(img)
  expect_true(is.matrix(m))
  expect_equal(dim(m), dim(img)[1:2])
})

test_that("magick images become (height x width) matrices with values 0-255", {
  skip_if_not_installed("magick")

  # asymmetric 10 x 12 image with a single bright pixel at row 2, column 5
  a <- array(0, dim = c(10, 12, 3))
  a[2, 5, ] <- 1
  m <- as_img_matrix(magick::image_read(a))

  expect_true(is.matrix(m))
  expect_equal(dim(m), c(10, 12))
  expect_equal(which(m == max(m), arr.ind = TRUE, useNames = FALSE), matrix(c(2, 5), 1))
  expect_equal(max(m), 255)
  expect_equal(min(m), 0)
})

test_that("magick and EBImage readers agree on a real image", {
  skip_if_not_installed("magick")

  m_magick <- as_img_matrix(magick::image_read(nuclei_path()))
  m_ebi    <- as_img_matrix(nuclei_image())

  expect_equal(dim(m_magick), dim(m_ebi))
  expect_gt(cor(as.vector(m_magick), as.vector(m_ebi)), 0.99)
})

test_that("file paths are read (tif and png)", {
  skip_if_not_installed("ijtiff")
  m_tif <- as_img_matrix(nuclei_path())
  expect_true(is.matrix(m_tif))

  skip_if_not_installed("png")
  rgb <- array(runif(10 * 12 * 3), dim = c(10, 12, 3))
  f <- tempfile(fileext = ".png")
  on.exit(unlink(f))
  png::writePNG(rgb, f)
  m_png <- as_img_matrix(f)
  expect_equal(dim(m_png), c(10, 12))
})

test_that("bad file paths give clear errors", {
  expect_error(as_img_matrix("does-not-exist.png"), "File not found")

  f <- tempfile(fileext = ".bmp")
  file.create(f)
  on.exit(unlink(f))
  expect_error(as_img_matrix(f), "Unsupported file type")
})
