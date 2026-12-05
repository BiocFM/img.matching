# bspline

Applies a B-spline transform (an Elastix parameter map as a list

## Usage

``` r
bspline(image, parameters, verbose = TRUE)
```

## Arguments

- image:

  An EBImage `Image`, with one or several channels. A plain numeric
  matrix is taken to be in the layout of an `Image` data, i.e. `[x, y]`
  (width x height), not the (height x width) layout of the matrices that
  [`register_images()`](https://biocfm.github.io/img.matching/reference/register_images.md)
  works on: pass `t(m)` for such a matrix `m`.

- parameters:

  B-spline parameters

- verbose:

  verbose

## Value

An object of Image class
