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

# model
model_path <- system.file("models", "superpoint.pt", package = "img.matching") 
```

# SuperPoint

```r
reg <- register_images(fixed = img, 
                       moving = img,
                       detector = "superpoint",
                       model_path = model_path,
                       device = "cpu")
```

Using other devices. 

```r
reg <- register_images(fixed = img, 
                       moving = img,
                       detector = "superpoint",
                       model_path = model_path,
                       device = "mps")
```
