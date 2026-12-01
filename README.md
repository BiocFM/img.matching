# img.matching

A deep learning powered image registration tool

## Usage

```r
library(img.matching)
library(EBImage)
```

```r
# image
img <- EBImage::readImage(
  system.file("extdata", "nuclei.tif", package = "img.matching") 
)
```

# SuperPoint

```r
reg <- register_images(fixed = img, 
                       moving = img,
                       detector = "superpoint",
                       device = "cpu")
```

Using other devices. 

```r
reg <- register_images(fixed = img, 
                       moving = img,
                       detector = "superpoint",
                       device = "mps")
```
