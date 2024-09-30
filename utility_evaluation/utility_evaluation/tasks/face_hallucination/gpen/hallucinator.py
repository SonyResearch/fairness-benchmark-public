# ©2024 Sony AI America, Inc.
# All rights reserved.

import os
import cv2
import torch
from tqdm import tqdm
from typing import Any

from torch import nn
from torchvision import transforms

from utility_evaluation.common.loaders import image_data_loader_from_paths
from utility_evaluation.common.utils import save_json_file

from utility_evaluation.tasks.face_hallucination.gpen.stylegan2 import (
    FullGenerator,
)


def gpen_model(cuda: bool = True, in_size: int = 512) -> nn.Module:
    """Creates an instance of GPEN face hallucinator model.

    Args:
        cuda (bool): If True model is moved to cuda device.
        in_size (int): The size of the input image (in pixels). Default is 512.

    Returns:
        An instance of the GPEN face hallucinator model.

    Raises:
        FileNotFoundError: If model weights file cannot be found.
        KeyError: If the relevant params key name cannot be found in the loaded
            state dict.
    """
    model_weights_path = os.path.join(
        os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
        ),
        "model_weights",
    )

    model_weights_filepath = os.path.join(
        model_weights_path, "face_hallucination/gpen", "GPEN-BFR-512.pth"
    )

    if not os.path.isfile(model_weights_filepath):
        raise FileNotFoundError(f"Could not find {model_weights_filepath}")

    model: nn.Module
    model = FullGenerator(
        size=in_size, style_dim=512, n_mlp=8, channel_multiplier=2, narrow=1.0
    )

    state_dict = torch.load(model_weights_filepath, map_location=torch.device("cpu"))

    try:
        model.load_state_dict(state_dict, strict=True)

    except Exception as e:
        raise Exception(f"Could not load the checkpoint: {str(e)}")

    if cuda:
        return model.eval().cuda()
    else:
        return model.eval()


def run_gpen_model(
    save_json_filepath: str,
    img_filepaths: list[str],
    super_resolution_filepaths,
    batch_size: int = 8,
    num_workers: int = 8,
    cuda: bool = True,
) -> dict[str, any]:
    """This function runs gpen over a list of images.

    Args:
        save_json_filepath (str): Save path for storing the results.
        img_filepaths (List[str]): List of image filepaths.
        super_resolution_filepaths: List of paths for saving super resolution images
        cuda (bool): If True, model is moved to cuda device.

    Returns:
        dict[str, Any]: Returns a dictionary of model output image.
    """
    # save_path, json_basename = os.path.split(save_json_filepath)
    # if not json_basename.endswith(".json"):
    #     raise ValueError("save_json_filepath must have a .json extension.")
    # os.makedirs(save_path, exist_ok=True)

    # Model
    model = gpen_model(cuda=cuda)
    results: dict[str, Any] = {}

    transform = transforms.Compose(
        [
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
        ]
    )

    dataset_loader = image_data_loader_from_paths(
        image_paths_1=img_filepaths,
        transform=transform,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    img_idx = 0
    with tqdm(
        total=len(img_filepaths), desc="Face Hallucination - Run GPEN on images"
    ) as pbar:
        with torch.no_grad():
            for _, batch in enumerate(dataset_loader):
                high_res_images = model(batch["images"].cuda())[0].cpu()
                pbar.update(high_res_images.shape[0])

                for i, img_filepath in enumerate(batch["image_paths"]):
                    _, file_basename = os.path.split(img_filepath)

                    high_res_images[i] = high_res_images[i].cpu().detach().clamp(0, 1)
                    numpy_image = (
                        (high_res_images[i].permute(1, 2, 0) * 255).byte().numpy()
                    )
                    numpy_image = cv2.cvtColor(numpy_image, cv2.COLOR_RGB2BGR)
                    
                    dir_to_make = os.path.dirname(super_resolution_filepaths[img_idx])
                    os.makedirs(dir_to_make, exist_ok=True)
                    cv2.imwrite(super_resolution_filepaths[img_idx], numpy_image)
                    
                    results[img_filepath] = super_resolution_filepaths[img_idx]

                    img_idx += 1
                    
    save_json_file(filepath=save_json_filepath, data=results)
    return results
