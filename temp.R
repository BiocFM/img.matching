devtools::load_all(".")
# image
library(EBImage)
img <- EBImage::readImage(
  system.file("extdata", "nuclei.tif", package = "img.matching") 
)
reg <- register_images(fixed = img, 
                       moving = img,
                       detector = "sift")
