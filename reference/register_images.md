# Register two images

Detects keypoints with SIFT, SuperPoint or RoMa methods. SIFT and
SuperPoint keypoints are matched with the FLANN method. An optional
refinement of alignment can be performed using a non-rigid B-spline
registration (see `fine_alignment`).

## Usage

``` r
register_images(
  moving,
  fixed,
  detector = c("sift", "superpoint", "roma"),
  transformation = c("affine", "homography"),
  fine_alignment = c("none", "b-spline"),
  max_keypoints = 20000,
  model_path = NULL,
  device = "cpu",
  verbose = FALSE
)
```

## Arguments

- moving, fixed:

  an object of Image class

- detector:

  Keypoint detector: `"sift"`, `"superpoint"` or `"roma"`.

- transformation:

  Coarse transformation estimated from the matches: `"affine"` or
  `"homography"`. A `"homography"` cannot be combined with
  `fine_alignment = "b-spline"`.

- fine_alignment:

  Fine alignment after the coarse transformation: `"none"` (default) or
  `"b-spline"`, a non-rigid B-spline registration of the coarse-aligned
  `moving` image to `fixed` with Elastix (multi-resolution, mutual
  information). Needs the 'SimpleITK' package, see Details.

- max_keypoints:

  the number of keypoints for SIFT

- model_path:

  the path to the scripted model, if not provided, the default model
  will be used.

- device:

  device

- verbose:

  verbose

## Value

A list with the transformations

## Details

`fine_alignment = "b-spline"` uses the 'SimpleITK' package (\>= 2.5.7,
which includes Elastix). It is not on CRAN; install it from R-universe
with

    install.packages("SimpleITK.foyer",
                     repos = "https://simpleitk.r-universe.dev", type = "source")
    SimpleITK.foyer::install_simpleitk()
