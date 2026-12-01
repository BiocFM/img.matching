# /// script
# requires-python = "==3.13.0"
# dependencies = [
#   "torch",
#   "pooch==1.9.0",
# ]
# ///

"""
Building the Superpoint scripted model

Usage:
    uv run superpoint.
"""

'''
# Run as:
uv run superpoint.py
'''

from superpoint_pytorch_forScripting import SuperPoint
import pooch
import torch
from pathlib import Path

model = SuperPoint(
    nms_radius=4,
    max_num_keypoints=None,
    detection_threshold=0.005,
    remove_borders=4,
    descriptor_dim=256,
    channels=[64, 64, 128, 128, 256]
)

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_PATH = SCRIPT_DIR.parent.parent / "models" / "superpoint_scripted.pt"

# Downloaded into weights/ next to this script on the first run, reused afterwards.
# With known_hash=None, pooch logs the file's SHA256 when it downloads it:
# paste it here as "sha256:..." so later downloads are verified.
WEIGHTS_PATH = pooch.retrieve(
    url="https://github.com/rpautrat/SuperPoint/raw/master/weights/superpoint_v6_from_tf.pth",
    known_hash=None,
    fname="superpoint_v6_from_tf.pth",
    path=SCRIPT_DIR / "weights",
)

model.load_state_dict(torch.load(WEIGHTS_PATH))
model.eval()

# Script directly (no wrapper needed)
scripted = torch.jit.script(model)
scripted.save("superpoint_temp.pt")
