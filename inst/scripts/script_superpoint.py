from superpoint_pytorch_forScripting import SuperPoint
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
WEIGHTS_PATH = SCRIPT_DIR / "weights" / "superpoint_v6_from_tf.pth"

model.load_state_dict(torch.load(WEIGHTS_PATH))
model.eval()

# Script directly (no wrapper needed)
scripted = torch.jit.script(model)
scripted.save("superpoint_scripted.pt")
