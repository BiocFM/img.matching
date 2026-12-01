# Model export scripts

This folder holds the Python scripts that generate the `.pt` model files used by the package. 
A `.pt` file here is a TorchScript model: a PyTorch network (architecture + weights) saved as a single 
self-contained file, so it can be loaded and run from C++/R (libtorch).

Each folder is associated with another landmark detection models whose 
script declares its own dependencies (and Python 3.13.0), so you need to 
install `uv` to run these scripts.

Please visit https://docs.astral.sh/uv/getting-started/installation/ for more information

Here is an example for the SuperPoint model.

```
# run
uv run SuperPoint/superpoint.py
```
