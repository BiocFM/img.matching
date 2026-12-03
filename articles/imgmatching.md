# img.matching

## Introduction

``` r

library(img.matching)
#> LibTorch is not installed: run torch::install_torch()
library(EBImage)
```

``` r

# image
img <- EBImage::readImage(
  system.file("extdata", "nuclei.tif", package = "img.matching") 
)
```

## SuperPoint

``` r

ref_img <- EBImage::rotate(img, angle = 45)
reg <- register_images(fixed = ref_img, 
                       moving = img,
                       detector = "sift",
                       device = "cpu")
```

Aligning images with `EBImage`.

``` r

img_reg <- affine(x = img,
                   m = t(reg$transformation),
                   output.dim = dim(ref_img)[1:2], 
                   filter = "bilinear")
plot(img_reg)
```

Using other devices.

``` r

reg <- register_images(fixed = ref_img, 
                       moving = img,
                       detector = "superpoint",
                       device = "mps")
```

## RoMa

``` r

reg <- register_images(fixed = ref_img, 
                       moving = img,
                       detector = "roma",
                       device = "cpu")
```
