# ©2024 Sony AI America, Inc.
# All rights reserved.

import torch
import torchvision.transforms.functional as F
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize
from torchvision.transforms import InterpolationMode

BICUBIC = InterpolationMode.BICUBIC


def convert_bbox_to_xyxy(bbox):
    return [bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]]


class SquarePad:
    def __call__(self, image):
        max_wh = max(image.size)
        p_left, p_top = [(max_wh - s) // 2 for s in image.size]
        p_right, p_bottom = [
            max_wh - (s + pad) for s, pad in zip(image.size, [p_left, p_top])
        ]
        padding = (p_left, p_top, p_right, p_bottom)
        return F.pad(image, padding, 0, "constant")


def _convert_image_to_rgb(image):
    return image.convert("RGB")


def get_blip_transform():
    return Compose(
        [
            Resize(400, interpolation=BICUBIC),
            CenterCrop(size=(384, 384)),
            _convert_image_to_rgb,
            ToTensor(),
        ]
    )


def get_modified_clip_transform(target_res):
    return Compose(
        [
            Resize(target_res, interpolation=BICUBIC),
            CenterCrop(size=(224, 224)),
            _convert_image_to_rgb,
            ToTensor(),
            Normalize(
                (0.48145466, 0.4578275, 0.40821073),
                (0.26862954, 0.26130258, 0.27577711),
            ),
        ]
    )


def get_seer_transform(target_res):
    return Compose(
        [
            Resize(
                size=target_res, interpolation=BICUBIC, max_size=None, antialias=True
            ),
            CenterCrop(size=(224, 224)),
            ToTensor(),
            Normalize(
                mean=torch.Tensor([0.4850, 0.4560, 0.4060]),
                std=torch.Tensor([0.2290, 0.2240, 0.2250]),
            ),
        ]
    )
