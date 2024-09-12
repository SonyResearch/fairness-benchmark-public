# ©2024 Sony AI America, Inc.
# All rights reserved.

import os
import torch.nn as nn
from facexlib.detection import init_detection_model
from utility_evaluation.common.loaders import image_data_loader_from_paths
from utility_evaluation.common.data import pil_image_collate_function
from tqdm import tqdm
import torch
import json
from multiprocessing import cpu_count
from typing import List
import torch.nn


def retina_face_model(cuda: bool = True) -> nn.Module:
    """Creates an instance of RetinaFace face detection model (ResNet-50).

    Args:
        cuda (bool): If True model is moved to cuda device.

    Returns:
        An instance of the RetinaFace face detection model (ResNet-50).
    """
    model = init_detection_model(
        "retinaface_resnet50", device="cuda" if cuda else "cpu", half=False
    )
    return model


def run_retina_face(
    save_json_filepath: str,
    img_filepaths: List[str],
    num_workers: int = 8,
    batch_size: int = 32,
    cuda: bool = True,
):
    """This function runs retina face over a list of images.

    Args:
        save_json_filepath (str): Save path for storing the results of the dlib
            detector.
        img_filepaths (List[str]): List of image filepaths.
        num_workers (int): Number of workers to use.
        batch_size (int): Number of images to load in a batch. Default is 128.
        cuda (bool): If True model is moved to cuda device.
    """
    save_path, json_basename = os.path.split(save_json_filepath)
    if not json_basename.endswith(".json"):
        raise ValueError("`save_json_filepath` must have a .json extension.")
    os.makedirs(save_path, exist_ok=True)

    max_workers = min(num_workers, cpu_count() - 1)
    data_loader = image_data_loader_from_paths(
        image_paths_1=img_filepaths,
        image_paths_2=None,
        transform=None,
        num_workers=max_workers,
        batch_size=batch_size,
        collate_fn=pil_image_collate_function,
    )
    if isinstance(data_loader, tuple):
        raise ValueError("data_loader cannot be a tuple.")

    model = retina_face_model(cuda=cuda)

    results = {}

    with tqdm(
        total=len(img_filepaths), desc="Face Detection - Run RetinaFace on images"
    ) as pbar:
        for image_batch in data_loader:
            images = image_batch["images"]
            image_filepaths = image_batch["image_paths"]

            with torch.no_grad():
                for image, img_filepath in zip(images, image_filepaths):
                    dets = None
                    scores = None
                    if image is not None:
                        try:
                            # ignore tensor not callable mypy error.
                            bboxes = model.detect_faces(image, 0.02)  # type: ignore
                            # x0, y0, x1, y1, confidence_score, five points (x, y)
                            dets = bboxes[:, :4].tolist()
                            scores = bboxes[:, 4:5].tolist()
                        except RuntimeError:
                            pass

                    results[img_filepath] = {"detections": dets, "scores": scores}
                    pbar.update(1)

    with open(save_json_filepath, "w") as json_file:
        json.dump(results, json_file)
    return results
