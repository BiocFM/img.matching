import torch
import torch.nn as nn
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple


def sample_descriptors(keypoints: torch.Tensor, descriptors: torch.Tensor, s: int = 8) -> torch.Tensor:
    b, c, h, w = descriptors.shape
    keypoints = (keypoints + 0.5) / (torch.tensor([w, h], device=keypoints.device, dtype=keypoints.dtype) * s)
    keypoints = keypoints * 2 - 1
    descriptors = torch.nn.functional.grid_sample(
        descriptors, keypoints.view(b, 1, -1, 2), mode="bilinear", align_corners=False
    )
    descriptors = torch.nn.functional.normalize(descriptors.reshape(b, c, -1), p=2.0, dim=1)
    return descriptors


def batched_nms(scores: torch.Tensor, nms_radius: int) -> torch.Tensor:
    assert nms_radius >= 0
    kernel_size = nms_radius * 2 + 1
    padding = nms_radius
    zeros = torch.zeros_like(scores)
    max_pooled = torch.nn.functional.max_pool2d(
        scores.unsqueeze(1), kernel_size=kernel_size, stride=1, padding=padding
    ).squeeze(1)
    max_mask = scores == max_pooled
    for _ in range(2):
        supp_pooled = torch.nn.functional.max_pool2d(
            max_mask.float().unsqueeze(1), kernel_size=kernel_size, stride=1, padding=padding
        ).squeeze(1)
        supp_mask = supp_pooled > 0
        supp_scores = torch.where(supp_mask, zeros, scores)
        new_max_pooled = torch.nn.functional.max_pool2d(
            supp_scores.unsqueeze(1), kernel_size=kernel_size, stride=1, padding=padding
        ).squeeze(1)
        new_max_mask = supp_scores == new_max_pooled
        max_mask = max_mask | (new_max_mask & (~supp_mask))
    return torch.where(max_mask, scores, zeros)


def select_top_k_keypoints(
    keypoints: torch.Tensor, scores: torch.Tensor, k: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    if k >= len(keypoints):
        return keypoints, scores
    scores, indices = torch.topk(scores, k, dim=0, sorted=True)
    return keypoints[indices], scores


class VGGBlock(nn.Sequential):
    def __init__(self, c_in, c_out, kernel_size, relu=True):
        padding = (kernel_size - 1) // 2
        conv = nn.Conv2d(c_in, c_out, kernel_size=kernel_size, stride=1, padding=padding)
        activation = nn.ReLU(inplace=True) if relu else nn.Identity()
        bn = nn.BatchNorm2d(c_out, eps=0.001)
        super().__init__(OrderedDict([("conv", conv), ("activation", activation), ("bn", bn)]))


class SuperPoint(nn.Module):
    def __init__(self,
                 nms_radius: int = 4,
                 max_num_keypoints: Optional[int] = 20000,
                 detection_threshold: float = 0.005,
                 remove_borders: int = 4,
                 descriptor_dim: int = 256,
                 channels: list = None):
        super().__init__()
        if channels is None:
            channels = [64, 64, 128, 128, 256]   # original default
        self.nms_radius = nms_radius
      
        self.max_num_keypoints: Optional[int] = max_num_keypoints
        self.detection_threshold = detection_threshold
        self.remove_borders = remove_borders
        self.descriptor_dim = descriptor_dim
        self.channels = channels
        self.stride = 2 ** (len(self.channels) - 2)   # = 8

        backbone_channels = [1] + self.channels[:-1]
        backbone = []
        for i in range(len(backbone_channels) - 1):
            c_in = backbone_channels[i]
            c_out = backbone_channels[i + 1]
            layers = [VGGBlock(c_in, c_out, 3), VGGBlock(c_out, c_out, 3)]
            if i < len(backbone_channels) - 2:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            backbone.append(nn.Sequential(*layers))
        self.backbone = nn.Sequential(*backbone)

        c_last = self.channels[-1]
        c_backbone_last = backbone_channels[-1]
        self.detector = nn.Sequential(
            VGGBlock(c_backbone_last, c_last, 3),
            VGGBlock(c_last, self.stride ** 2 + 1, 1, relu=False),
        )
        self.descriptor = nn.Sequential(
            VGGBlock(c_backbone_last, c_last, 3),
            VGGBlock(c_last, self.descriptor_dim, 1, relu=False),
        )

    def forward(self, data: Dict[str, torch.Tensor]) -> Dict[str, List[torch.Tensor]]:
        image = data["image"]
        if image.shape[1] == 3:
            scale = torch.tensor([0.299, 0.587, 0.114], device=image.device, dtype=image.dtype).view(1, 3, 1, 1)
            image = (image * scale).sum(1, keepdim=True)

        features = self.backbone(image)   # [batch, 128, H/8, W/8]

        descriptors_dense = torch.nn.functional.normalize(self.descriptor(features), p=2.0, dim=1)

        scores = self.detector(features)
        scores = torch.nn.functional.softmax(scores, dim=1)[:, :-1]
        b, _, h, w = scores.shape
        scores = scores.permute(0, 2, 3, 1).reshape(b, h, w, self.stride, self.stride)
        scores = scores.permute(0, 1, 3, 2, 4).reshape(b, h * self.stride, w * self.stride)
        scores = batched_nms(scores, self.nms_radius)

        if self.remove_borders > 0:
            pad = self.remove_borders
            scores[:, :pad] = -1
            scores[:, :, :pad] = -1
            scores[:, -pad:] = -1
            scores[:, :, -pad:] = -1

        
        keypoints_list = torch.jit.annotate(List[torch.Tensor], [])
        scores_list = torch.jit.annotate(List[torch.Tensor], [])
        descriptors_list = torch.jit.annotate(List[torch.Tensor], [])

        for i in range(b):
            s_i = scores[i]
            idxs = torch.where(s_i > self.detection_threshold)
            k = torch.stack([idxs[1], idxs[0]], dim=-1).float()  # (x, y)
            sc = s_i[idxs[0], idxs[1]]

            max_kp = self.max_num_keypoints
            if max_kp is not None:
                k, sc = select_top_k_keypoints(k, sc, max_kp)

            d = sample_descriptors(k[None], descriptors_dense[i][None], self.stride)
            keypoints_list.append(k)
            scores_list.append(sc)
            descriptors_list.append(d[0].transpose(0, 1))

        return {
            "keypoints": keypoints_list,
            "keypoint_scores": scores_list,
            "descriptors": descriptors_list,
        }