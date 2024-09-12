# ©2024 Sony AI America, Inc.
# All rights reserved.

from utility_evaluation.common.utils import open_image_with_pil
from torch.utils.data import Dataset
import torchvision.transforms as transforms

from typing import Optional, List, Dict, Any


def identity_function(x: Any):
    return x


def pil_image_collate_function(batch: List[Dict[str, Any]]) -> Dict[str, List[Any]]:
    """Collate function for handling a batch of PIL images.

    Args:
        batch (List[Dict[str, Any]]): List of PIL images and image paths.

    Returns:
        Dict[str, List[Any]]: The collated list of PIL images and image paths.
    """
    images = [item["images"] for item in batch]
    image_paths = [item["image_paths"] for item in batch]
    return {"images": images, "image_paths": image_paths}


class ImageDataset(Dataset):
    def __init__(
        self,
        image_paths,
        exif_transpose,
        transform: Optional[transforms.Compose] = None,
        grayscale: bool = False,
    ):
        """A PyTorch Dataset class for loading images from a list of file paths.

        Args:
            image_paths (List[str]): A list of strings representing the paths to image
                files.
            exif_transpose (bool): A boolean indicating whether to apply EXIF
                orientation correction.
            transform (Optional[transforms.Compose]): A composition of PyTorch image
                transformations to apply to each image. Default is None.
            grayscale (bool, optional): If True, images will be converted to grayscale
                before being transformed. Default is False.
        """
        self.image_paths = image_paths
        self.exif_transpose = exif_transpose
        if transform is None:
            self.transform = identity_function
        else:
            self.transform = transform
        self.grayscale = grayscale

    def __getitem__(self, image_index):
        image_path = self.image_paths[image_index]
        pil_image = open_image_with_pil(
            image_path=image_path,
            exif_transpose=self.exif_transpose,
            grayscale=self.grayscale,
        )

        return {
            "images": self.transform(pil_image) if pil_image is not None else None,
            "image_paths": image_path,
        }

    def __len__(self):
        return len(self.image_paths)
