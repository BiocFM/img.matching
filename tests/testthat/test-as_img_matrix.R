test_that("matrices pass through unchanged", {
  m <- matrix(runif(64), 8, 8)
  expect_identical(as_gray(m), m)
})

test_that("EBImage images become matrices of matching size", {
  img <- nuclei_image()
  m <- as_gray(img)
  expect_true(is.matrix(m))
  expect_equal(dim(m), rev(dim(img)[1:2]))   # (height x width); EBImage is [x, y]
})

test_that("EBImage images become (height x width) matrices, indexed [row, column]", {
  # asymmetric image, 12 wide x 10 high (EBImage is [x, y]), with a single bright
  # pixel at x = 5, y = 2, i.e. row 2, column 5. A square image cannot tell
  # a matrix from its transpose.
  a <- array(0, dim = c(12, 10))
  a[5, 2] <- 1
  m <- as_gray(EBImage::Image(a))
  expect_true(is.matrix(m))
  expect_equal(dim(m), c(10, 12))
  expect_equal(which(m == max(m), arr.ind = TRUE, useNames = FALSE), matrix(c(2, 5), 1))
})

test_that("colour EBImage images are converted to gray", {
  a <- array(0, dim = c(12, 10, 3))
  a[5, 2, ] <- 1
  m <- as_gray(EBImage::Image(a, colormode = "Color"))
  expect_true(is.matrix(m))
  expect_equal(dim(m), c(10, 12))
  expect_equal(which(m == max(m), arr.ind = TRUE, useNames = FALSE), matrix(c(2, 5), 1))
})

test_that("colour is converted with luminance weights, and alpha is ignored", {
  # one pixel of a pure colour each; same weights as OpenCV's COLOR_RGB2GRAY, which
  # pipeline.cpp uses, not the unweighted mean of EBImage's channel(x, "gray")
  weights <- c(0.299, 0.587, 0.114)
  for (k in 1:3) {
    a <- array(0, dim = c(12, 10, 3))
    a[5, 2, k] <- 1
    m <- as_gray(EBImage::Image(a, colormode = "Color"))
    expect_equal(m[2, 5], weights[k])
  }
  # RGBA: the fourth channel does not contribute
  rgba <- array(0, dim = c(12, 10, 4))
  rgba[5, 2, 4] <- 1
  expect_equal(max(as_gray(EBImage::Image(rgba, colormode = "Color"))), 0)
  rgba[5, 2, 1:3] <- 1
  rgba[5, 2, 4] <- 0
  expect_equal(max(as_gray(EBImage::Image(rgba, colormode = "Color"))), 1)
})

test_that("a stack of gray images gives the channel asked for", {
  # 3 gray frames, 12 wide x 10 high, each with its bright pixel somewhere else
  st <- array(0, dim = c(12, 10, 3))
  st[cbind(c(5, 7, 9), c(2, 4, 6), 1:3)] <- 1
  img <- EBImage::Image(st, colormode = "Grayscale")
  for (ch in 1:3) {
    m <- as_gray(img, channel = ch)
    expect_equal(dim(m), c(10, 12))
    expect_equal(which(m == 1, arr.ind = TRUE, useNames = FALSE),
                 matrix(c(c(2, 4, 6)[ch], c(5, 7, 9)[ch]), 1))
  }
  expect_equal(as_gray(img), as_gray(img, channel = 1))   # first one by default
  expect_error(as_gray(img, channel = 4), "only 3 channels")
  expect_error(as_gray(img, channel = 0), "positive whole number")
  expect_error(as_gray(img, channel = 1.5), "positive whole number")
})

test_that("EBImage images that are not 2-d or 3-d are rejected", {
  expect_error(as_gray(EBImage::Image(array(0, dim = c(8, 8, 2, 2)))), "2-d or 3-d")
})

test_that("EBImage and file readers agree on a real image", {
  skip_if_not_installed("ijtiff")
  m_ebi  <- as_gray(nuclei_image())
  m_file <- as_gray(nuclei_path())
  expect_equal(dim(m_ebi), dim(m_file))
  expect_gt(cor(as.vector(m_ebi), as.vector(m_file)), 0.99)
})

test_that("file paths are read (tif and png)", {
  skip_if_not_installed("ijtiff")
  m_tif <- as_gray(nuclei_path())
  expect_true(is.matrix(m_tif))
  skip_if_not_installed("png")
  rgb <- array(runif(10 * 12 * 3), dim = c(10, 12, 3))
  f <- tempfile(fileext = ".png")
  on.exit(unlink(f))
  png::writePNG(rgb, f)
  m_png <- as_gray(f)
  expect_equal(dim(m_png), c(10, 12))
})

test_that("a png and the same pixels as an EBImage give the same gray matrix", {
  skip_if_not_installed("png")
  # 8 bit values, so that the png stores them exactly; 10 rows x 12 columns
  rgb <- array(sample(0:255, 10 * 12 * 3, replace = TRUE) / 255, dim = c(10, 12, 3))
  f <- tempfile(fileext = ".png")
  on.exit(unlink(f))
  png::writePNG(rgb, f)
  img <- EBImage::Image(aperm(rgb, c(2, 1, 3)), colormode = "Color")   # [x, y, colour]
  expect_equal(as_gray(f), as_gray(img), tolerance = 1e-6)
  # and RGBA: the alpha channel does not change the gray
  rgba <- array(c(rgb, sample(0:255, 10 * 12, replace = TRUE) / 255), dim = c(10, 12, 4))
  png::writePNG(rgba, f)
  expect_equal(as_gray(f), as_gray(img), tolerance = 1e-6)
})

test_that("an RGB tif is converted to gray like any other colour image", {
  skip_if_not_installed("ijtiff")
  rgb <- array(sample(0:255, 12 * 10 * 3, replace = TRUE) / 255, dim = c(12, 10, 3))  # [x, y, colour]
  img <- EBImage::Image(rgb, colormode = "Color")
  f <- tempfile(fileext = ".tif")
  on.exit(unlink(f))
  EBImage::writeImage(img, f, bits.per.sample = 8L)
  m <- as_gray(f)
  expect_equal(dim(m), c(10, 12))
  # tif values are the raw 0-255 ones; compare on the same scale. Not just the red
  # channel, which is what the first channel of the file is.
  expect_equal(m, as_gray(img) * 255, tolerance = 1e-6)
  expect_gt(max(abs(m - t(rgb[, , 1]) * 255)), 1)
})

test_that("channel picks the page of a multi-page tif", {
  skip_if_not_installed("ijtiff")
  st <- array(sample(0:255, 12 * 10 * 3, replace = TRUE) / 255, dim = c(12, 10, 3))
  f <- tempfile(fileext = ".tif")
  on.exit(unlink(f))
  EBImage::writeImage(EBImage::Image(st, colormode = "Grayscale"), f, bits.per.sample = 8L)
  for (ch in 1:3) {
    expect_equal(as_gray(f, channel = ch), t(st[, , ch]) * 255, tolerance = 1e-6)
  }
  expect_equal(as_gray(f), as_gray(f, channel = 1))
  expect_error(as_gray(f, channel = 4), "only 3")
})

test_that("bad file paths give clear errors", {
  expect_error(as_gray("does-not-exist.png"), "File not found")
  f <- tempfile(fileext = ".bmp")
  file.create(f)
  on.exit(unlink(f))
  expect_error(as_gray(f), "Unsupported file type")
})
