# /// script
# requires-python = "==3.13.0"
# dependencies = [
#   "torch", 
#   "romatch==0.1.2",
#   "numpy",
#   "pillow",
# ]
# ///

"""
loading + resizing + normalizing the images, and sample() have to be redone in C++. (not traced)

Usage:
    uv run trace_roma.py imgA.png imgB.png [valA.png valB.png]
The first pair is used for tracing, every pair for checking the result
against roma_model.match(). 
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from romatch import roma_outdoor

DEVICE = "cpu"                     
OUT_PATH = Path("roma_outdoor_traced_cpu.pt")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def preprocess(pil_img, size_hw):
    """Same as match(): bicubic resize (PIL), scale to [0, 1], ImageNet normalization -> (1, 3, H, W)."""
    h, w = size_hw
    im = pil_img.convert("RGB").resize((w, h), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor(IMAGENET_MEAN)[:, None, None]
    std = torch.tensor(IMAGENET_STD)[:, None, None]
    return ((x - mean) / std)[None]


class RoMaTraceable(nn.Module):
    """Tensor part of RegressionMatcher.match(), with a fixed set of four inputs."""

    def __init__(self, roma):
        super().__init__()
        self.roma = roma
        
        self.dinov2 = roma.encoder.dinov2_vitl14[0]

        pos_encoding = self.dinov2.interpolate_pos_encoding
        self.dinov2.interpolate_pos_encoding = lambda x, w, h: pos_encoding(x, int(w), int(h))
        self.coarse_hw = (roma.h_resized, roma.w_resized)
        self.up_hw = tuple(roma.upsample_res)
        self.symmetric = roma.symmetric
        self.attenuate_cert = roma.attenuate_cert

    def forward(self, im_A_lr, im_B_lr, im_A_hr, im_B_hr):
        roma = self.roma
        hs, ws = self.coarse_hw

        # pass 1: coarse matching at the coarse resolution
        scale = math.sqrt(hs * ws / 560 ** 2)
        batch = {"im_A": im_A_lr, "im_B": im_B_lr}
        if self.symmetric:
            corresps = roma.forward_symmetric(batch, scale_factor=scale)
        else:
            corresps = roma(batch, batched=True, scale_factor=scale)

        hs, ws = self.up_hw
        low_res_certainty = F.interpolate(corresps[16]["certainty"], size=(hs, ws),
                                          align_corners=False, mode="bilinear")
        low_res_certainty = 0.5 * low_res_certainty * (low_res_certainty < 0)

        # pass 2: refinement at the upsample resolution, starting from pass 1
        scale = math.sqrt(hs * ws / 560 ** 2)
        batch = {"im_A": im_A_hr, "im_B": im_B_hr, "corresps": corresps[1]}
        if self.symmetric:
            corresps = roma.forward_symmetric(batch, upsample=True, batched=True, scale_factor=scale)
        else:
            corresps = roma(batch, batched=True, upsample=True, scale_factor=scale)

        flow = corresps[1]["flow"].permute(0, 2, 3, 1)        # (b, h, w, 2), [-1, 1]
        certainty = corresps[1]["certainty"]
        if self.attenuate_cert:
            certainty = certainty - low_res_certainty
        certainty = certainty.sigmoid()

       
        outside = (flow.abs() > 1).any(dim=-1)                 # (b, h, w)
        certainty = certainty * (~outside)[:, None].to(certainty.dtype)
        flow = flow.clamp(-1, 1)

        # pixel-centre grid of image A in [-1, 1]; `.to(flow)` keeps device/dtype dynamic
        ys = torch.linspace(-1 + 1 / hs, 1 - 1 / hs, hs)
        xs = torch.linspace(-1 + 1 / ws, 1 - 1 / ws, ws)
        coords = torch.stack((xs[None, :].expand(hs, ws), ys[:, None].expand(hs, ws)), dim=-1).to(flow)

        if self.symmetric:
            A_to_B, B_to_A = flow.chunk(2)
            coords = coords[None].expand(A_to_B.shape)
            warp = torch.cat((torch.cat((coords, A_to_B), dim=-1),
                              torch.cat((B_to_A, coords), dim=-1)), dim=2)
            certainty = torch.cat(certainty.chunk(2), dim=3)
        else:
            warp = torch.cat((coords[None].expand(flow.shape), flow), dim=-1)
        return warp, certainty[:, 0]


def compare(name, a, b):
    diff = (a - b).abs().max().item()
    print(f"   {name:<10} max abs diff: {diff:.2e}")
    return diff


def main():
    paths = sys.argv[1:]
    if len(paths) < 2 or len(paths) % 2:
        sys.exit(__doc__)
    pairs = [(Image.open(paths[i]), Image.open(paths[i + 1])) for i in range(0, len(paths), 2)]

    roma = roma_outdoor(device=DEVICE)
    roma.eval()
    model = RoMaTraceable(roma).eval()
    print(f"coarse {model.coarse_hw}, upsample {model.up_hw}, symmetric={model.symmetric}")
    print(f"parameters (incl. DINOv2): {sum(p.numel() for p in model.parameters()):,}")

    def inputs(pil_A, pil_B):
        """The four network inputs, in forward()'s order: A and B at coarse, then at upsample size."""
        return (preprocess(pil_A, model.coarse_hw).to(DEVICE), preprocess(pil_B, model.coarse_hw).to(DEVICE),
                preprocess(pil_A, model.up_hw).to(DEVICE), preprocess(pil_B, model.up_hw).to(DEVICE))

   
    t0 = time.perf_counter()
    with torch.no_grad():
        traced = torch.jit.trace(model, inputs(*pairs[0]), check_trace=False)
    print(f"traced in {time.perf_counter() - t0:.0f} s")
    traced.save(str(OUT_PATH))
    print(f"saved {OUT_PATH} ({OUT_PATH.stat().st_size / 1e9:.2f} GB)")

    # check the reloaded .pt against RoMa's own match() on every pair
    loaded = torch.jit.load(str(OUT_PATH), map_location=DEVICE)
    for i, (pil_A, pil_B) in enumerate(pairs):
        print(f"pair {i + 1}{' (used for tracing)' if i == 0 else ' (not seen while tracing)'}:")
        with torch.no_grad():
            warp_ref, cert_ref = roma.match(pil_A.convert("RGB"), pil_B.convert("RGB"), device=DEVICE)
            warp_pt, cert_pt = loaded(*inputs(pil_A, pil_B))
        compare("warp", warp_pt, warp_ref)
        compare("certainty", cert_pt, cert_ref)


if __name__ == "__main__":
    main()
