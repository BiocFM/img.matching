# img.matching

## Introduction

``` r

library(img.matching)
#> LibTorch is not installed: run torch::install_torch()
library(EBImage)
```

``` r

# image
moving <- EBImage::readImage(
  system.file("extdata", "nuclei.tif", package = "img.matching") 
)

# create fixed image
fixed <- EBImage::rotate(moving, angle = 45)
```

## SuperPoint

``` r

reg <- register_images(fixed = fixed, 
                       moving = moving,
                       detector = "sift",
                       device = "cpu")
```

Aligning images with `EBImage`.

``` r

img_reg <- affine(x = moving,
                   m = t(reg$transformation),
                   output.dim = dim(fixed)[1:2], 
                   filter = "bilinear")
plot(img_reg)
```

Using other devices.

``` r

reg <- register_images(fixed = fixed, 
                       moving = moving,
                       detector = "superpoint",
                       device = "mps")
```

## RoMa

``` r

reg <- register_images(fixed = fixed,
                       moving = moving,
                       detector = "roma",
                       device = "cpu")
```

## B-spline fine alignment

The coarse (affine) alignment can be refined with a non-rigid B-spline
registration, run with Elastix through the
[SimpleITK](https://simpleitk.org) package. Since SimpleITK is not on
CRAN; install it from R-universe with:

``` r

install.packages("SimpleITK.foyer",
                 repos = "https://simpleitk.r-universe.dev", type = "source")
SimpleITK.foyer::install_simpleitk()
```

``` r

reg <- register_images(fixed = fixed,
                       moving = moving,
                       detector = "sift",
                       fine_alignment = "b-spline")
```

Apply affine transformation with `EBImage` followed by an b-spline
transformation.

``` r

img_affine <- affine(x = moving,
                     m = t(reg$transformation),
                     output.dim = dim(fixed)[1:2], 
                     filter = "bilinear")
img_bspline <- bspline(img_affine, reg$bspline_transformation, verbose = TRUE)

# visualize
layout(matrix(1:2, nrow = 1))
plot(img_affine)
plot(img_bspline)
```
