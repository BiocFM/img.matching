

<!-- README.md is generated from README.qmd. Please edit that file -->

# img.matching

A deep learning powered image registration tool

## Usage

``` r
library(img.matching)
library(EBImage)
```

``` r
# image
img <- EBImage::readImage(
  system.file("extdata", "nuclei.tif", package = "img.matching") 
)
 
# rotated image as reference
ref_img <- EBImage::rotate(img, angle = 45)
```

``` r
layout(matrix(1:2, nrow = 1))
plot(img)
plot(ref_img)
```

<img src="man/figures/README-visualize-1.png" style="width:100.0%" />

``` r
reg <- register_images(fixed = ref_img, 
                       moving = img,
                       detector = "superpoint",
                       device = "mps")
#> Using default SuperPoint model from 'biocfm/img.matching' at HuggingFace!
#> 
#> ===== SuperPoint =====
#> n_keypoints1 n_keypoints2    n_matches    n_inliers inlier_ratio  runtime_sec 
#>  739.0000000  752.0000000  114.0000000  101.0000000    0.8859649    0.5467256 
#> 
#>  ===== Transformation =====
#> Transformation:
#>           [,1]       [,2]        [,3]
#> [1,] 0.7077890 -0.7076295 282.2893048
#> [2,] 0.7084431  0.7071671  -0.1058145
```

``` r
img_reg <- affine(x = img,
                   m = t(reg$transformation),
                   output.dim = dim(ref_img)[1:2], 
                   filter = "bilinear")
plot(img_reg)
```

<img src="man/figures/README-align-1.png" style="width:100.0%" />

``` r
reg <- register_images(fixed = ref_img, 
                       moving = img,
                       detector = "sift")
#> 
#> ===== SIFT =====
#> n_keypoints1 n_keypoints2    n_matches    n_inliers inlier_ratio  runtime_sec 
#> 1.013000e+03 1.133000e+03 6.000000e+02 5.580000e+02 9.300000e-01 6.478312e-02 
#> 
#>  ===== Transformation =====
#> Transformation:
#>           [,1]       [,2]         [,3]
#> [1,] 0.7072124 -0.7070703 282.56060053
#> [2,] 0.7071213  0.7072372   0.05258045
```
