# Copyright (c) Sony AI Inc.
# All rights reserved.

# Source: https://github.com/deepinsight/insightface/blob/master/parsing/
# dml_csr/dataset/datasets.py

import cv2
import numpy as np

from torch.utils.data import Dataset, DataLoader
from utility_evaluation.tasks.face_parsing.dml_csr.utils import get_affine_transform

import torchvision.transforms as transforms

from typing import Optional, List, Tuple


class FaceDataSet(Dataset):
    """Face dataset for model testing.

    Args:
      img_filepaths: List of image filepaths.
      crop_size: A list of two intergers.
    """

    def __init__(
        self, img_filepaths: List[str], crop_size: Optional[Tuple[int, int]] = None
    ) -> None:
        if crop_size is None:
            crop_size = (473, 473)
        self.img_filepaths = img_filepaths
        self.crop_size = np.asarray(crop_size)

        normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                normalize,
            ]
        )
        self.transform = transform

        self.flip_prob = 0.5
        self.flip_pairs = [[4, 5], [6, 7]]
        self.aspect_ratio = crop_size[1] * 1.0 / crop_size[0]

        self.number_samples = len(self.img_filepaths)

    def __len__(self) -> int:
        return self.number_samples

    def _box2cs(self, box: list) -> tuple:
        x, y, w, h = box[:4]
        return self._xywh2cs(x, y, w, h)

    def _xywh2cs(self, x: float, y: float, w: float, h: float) -> tuple:
        center = np.zeros(2, dtype=np.float32)
        center[0] = x + w * 0.5
        center[1] = y + h * 0.5
        if w > self.aspect_ratio * h:
            h = w * 1.0 / self.aspect_ratio
        elif w < self.aspect_ratio * h:
            w = h * self.aspect_ratio
        scale = np.array([w * 1.0, h * 1.0], dtype=np.float32)
        return center, scale

    def __getitem__(self, idx: int) -> tuple:
        img_filepath = self.img_filepaths[idx]
        im = cv2.imread(img_filepath, cv2.IMREAD_COLOR)
        h, w, _ = im.shape

        # Get center and scale
        center, s = self._box2cs([0, 0, w - 1, h - 1])
        r = 0

        trans = get_affine_transform(center, s, r, self.crop_size)
        image = cv2.warpAffine(
            im,
            trans,
            (int(self.crop_size[1]), int(self.crop_size[0])),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

        if self.transform:
            image = self.transform(image)

        meta = {
            "name": img_filepath,
            "center": center,
            "height": h,
            "width": w,
            "scale": s,
            "rotation": r,
            "origin": image,
        }
        return image, meta


def data_loader(
    dataset: Dataset,
    batch_size: int = 128,
    shuffle: bool = False,
    pin_memory: bool = True,
) -> DataLoader:
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, pin_memory=pin_memory
    )
