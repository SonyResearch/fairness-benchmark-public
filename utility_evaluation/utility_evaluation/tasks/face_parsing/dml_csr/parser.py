# ©2024 Sony AI America, Inc.
# All rights reserved.

import os
import torch
from torch import nn
import numpy as np

from utility_evaluation.tasks.face_parsing.dml_csr.dml_csr import DML_CSR
from utility_evaluation.tasks.face_parsing.dml_csr.dataset import (
    FaceDataSet,
    data_loader,
)

from inplace_abn import InPlaceABN

from tqdm import tqdm

from typing import Dict, Any, List


def dml_csr_model(cuda: bool = True, model_train_data: str = "celebA") -> nn.Module:
    """Creates an instance of Decoupled Multi-task Learning with Cyclical
        Self-Regulation for Face Parsing model.

    Args:
        cuda (bool): If True model is moved to cuda device.
        model_train_data (str): Which model to load based on the training data.

    Returns:
        An instance of the Decoupled Multi-task Learning with Cyclical
            Self-Regulation for Face Parsing model.

    Raises:
        FileNotFoundError: If model weights file cannot be found.
        ValueError: If model_train_data is not 'celebA', 'lapa', or 'helen'.
    """
    model_train_data = model_train_data.lower()
    if model_train_data not in ["celeba", "lapa", "helen"]:
        raise ValueError(
            "model_train_data must be one of 'celebA', 'lapa', or 'helen'."
        )

    model_weights_path = os.path.join(
        os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
        ),
        "model_weights",
    )

    if model_train_data == "celeba":
        model_train_data = "celebA"
        num_classes = 19
    else:
        num_classes = 11

    model_weights_filepath = os.path.join(
        model_weights_path, "face_parsing/dml_csr", f"dml_csr_{model_train_data}.pth"
    )

    if not os.path.isfile(model_weights_filepath):
        raise FileNotFoundError(f"Could not find {model_weights_filepath}")

    model = DML_CSR(num_classes=num_classes, abn=InPlaceABN, trained=False)

    state_dict = torch.load(model_weights_filepath, map_location=torch.device("cpu"))

    model.load_state_dict(state_dict, strict=True)

    if cuda:
        return model.eval().cuda()
    else:
        return model.eval()


def run_dml_csr(
    save_json_filepath: str,
    img_filepaths: List[str],
    batch_size: int = 7,
    model_train_data: str = "celebA",
    cuda: bool = True,
) -> Dict[str, Any]:
    """This function runs dml csr over a list of images.

    Args:
        save_json_filepath (str): Save path for storing the results of the dlib
            detector.
        img_filepaths (List[str]): List of image filepaths.
        batch_size (int): Batch size.
        model_train_data (str): Which model to load based on the training data.
        cuda (bool): If True model is moved to cuda device.

    Returns:
        Dict[Any, Any]: Returns a dictionary of bbox detections and bbox confidence
            scores.
    """
    input_size = (512, 512)
    height = input_size[0]
    width = input_size[1]

    save_path, json_basename = os.path.split(save_json_filepath)
    if not json_basename.endswith(".json"):
        raise ValueError("`save_json_filepath` must have a .json extension.")
    os.makedirs(save_path, exist_ok=True)

    model = dml_csr_model(model_train_data=model_train_data, cuda=cuda)

    dataset = FaceDataSet(img_filepaths=img_filepaths, crop_size=(473, 473))
    num_samples = len(dataset)

    dataset_loader = data_loader(
        dataset=dataset, batch_size=batch_size, shuffle=False, pin_memory=True
    )

    parsing_preds = np.zeros((num_samples, height, width), dtype=np.uint8)
    scales = np.zeros((num_samples, 2), dtype=np.float32)
    centers = np.zeros((num_samples, 2), dtype=np.int32)

    idx = 0
    interp = nn.Upsample(size=(height, width), mode="bilinear", align_corners=True)

    results_dict: Dict[str, Any] = {}
    with tqdm(
        total=len(img_filepaths), desc="Face Parsing - Run dml_csr on images"
    ) as pbar:
        with torch.no_grad():
            for batch in dataset_loader:
                image, meta = batch
                num_images = image.size(0)

                c = meta["center"].numpy()
                s = meta["scale"].numpy()
                scales[idx : idx + num_images, :] = s[:, :]
                centers[idx : idx + num_images, :] = c[:, :]

                results = model(image.cuda())
                outputs = results

                if isinstance(results, list):
                    outputs = results[0]

                if isinstance(outputs, list):
                    for k, output in enumerate(outputs):
                        parsing = output
                        nums = len(parsing)
                        parsing = interp(parsing).data.cpu().numpy()
                        parsing = parsing.transpose(0, 2, 3, 1)  # NCHW NHWC
                        parsing_preds[idx : idx + nums, :, :] = np.asarray(
                            np.argmax(parsing, axis=3), dtype=np.uint8
                        )
                        idx += nums
                else:
                    parsing = outputs
                    parsing = interp(parsing).data.cpu().numpy()  # type: ignore
                    # NCHW NHWC
                    parsing = parsing.transpose(0, 2, 3, 1)  # type: ignore
                    parsing_preds[idx : idx + num_images, :, :] = np.asarray(
                        np.argmax(parsing, axis=3),
                        dtype=np.uint8,  # type: ignore
                    )
                    idx += num_images

                pbar.update(num_images)

        parsing_preds = parsing_preds[:num_samples, :, :]

        for i, img_filepath in enumerate(img_filepaths):
            results_dict[img_filepath] = {
                "detections": parsing_preds[i],
                "scales": scales[i].tolist(),
                "centers": centers[i].tolist(),
            }

    return results_dict
