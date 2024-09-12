# ©2024 Sony AI America, Inc.
# All rights reserved.

import torch.nn as nn
from facenet_pytorch import MTCNN as facenet_MTCNN
from typing import Optional, Tuple, Union

from utility_evaluation.tasks.face_detection.mtcnn.mtcnn import (
    MTCNN as face_evolve_MTCNN,
)
import os
import torch
import json
from multiprocessing import cpu_count
from tqdm import tqdm
from utility_evaluation.common.loaders import image_data_loader_from_paths
from utility_evaluation.common.data import pil_image_collate_function
from typing import List


def mtcnn_model(
    implementation: str = "facenet",
    image_size: int = 160,
    margin: int = 0,
    min_face_size: int = 20,
    thresholds: Optional[Tuple[float, float, float]] = None,
    nms_thresholds: Optional[Tuple[float, float, float]] = None,
    factor: float = 0.709,
    post_process: bool = True,
    select_largest: bool = False,
    selection_method: Optional[str] = "probability",
    keep_all: bool = True,
    cuda: bool = True,
) -> Union[nn.Module, face_evolve_MTCNN]:
    """Creates an instance of MTCNN face detection model.

    Args:
        implementation (str): Options are 'face_evolve' or 'facenet'.
        image_size (int): The size of the output image. Default is 160.
        margin (int): Margin added to the bounding box detected around the face.
            Default is 0.
        min_face_size (int): The minimum face size to detect. Default is 20.
        thresholds (tuple, optional): A list of three float thresholds for the three
            stages of the MTCNN model. Default is [0.6, 0.7, 0.7].
        nms_thresholds (tuple, optional): List of length 3, containing the NMS
            thresholds for each stage of the face detection pipeline.
        factor (float): The scale factor used to create a pyramid of images for the
            MTCNN model. Default is 0.709.
        post_process (bool): Whether to post-process the detected bounding boxes.
            Default is True.
        select_largest (bool): Whether to select only the largest bounding box if
            multiple boxes are detected. Default is False.
        selection_method (str, optional): The method used to select the bounding box
            from multiple boxes detected. Either 'largest' or 'probability'. Default
            is 'probability'.
        keep_all (bool): Whether to keep all the detected bounding boxes. Default
            is True.
        cuda (bool): If True model is moved to cuda device.

    Returns:
        An instance of the MTCNN face detection model.

    Raises:
        ValueError: If selection_method is not 'largest' or 'probability'.
    """
    implementation = implementation.lower()
    if implementation not in ["face_evolve", "facenet"]:
        raise ValueError(
            f"implementation must be 'face_evolve' or 'facenet' not "
            f"{implementation}"
        )

    if implementation == "facenet":
        if thresholds is None:
            # thresholds = (0.6, 0.7, 0.7)
            thresholds = (0.6, 0.7, 0.02)

        return facenet_MTCNN(
            image_size=image_size,
            margin=margin,
            min_face_size=min_face_size,
            thresholds=thresholds,
            factor=factor,
            post_process=post_process,
            select_largest=select_largest,
            selection_method=selection_method,
            keep_all=keep_all,
            device="cuda" if cuda else "cpu",
        ).eval()
    else:
        if thresholds is None:
            # thresholds = (0.6, 0.7, 0.8)
            thresholds = (0.6, 0.7, 0.02)

        if nms_thresholds is None:
            nms_thresholds = (0.7, 0.7, 0.7)

        return face_evolve_MTCNN(
            min_face_size=min_face_size,
            thresholds=thresholds,
            nms_thresholds=nms_thresholds,
            device="cuda" if cuda else "cpu",
        )


def run_mtcnn(
    save_json_filepath: str,
    img_filepaths: List[str],
    num_workers: int = 8,
    batch_size: int = 32,
    cuda: bool = True,
):
    """This function runs mtcnn over a list of images.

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

    model = mtcnn_model(cuda=cuda)

    results = {}

    with tqdm(
        total=len(img_filepaths), desc="Face Detection - Run MTCNN on images"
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
                            # ignore MTCNN has no attribute detect mypy error.
                            dets, scores = model.detect(  # type: ignore
                                image, landmarks=False
                            )

                            if dets is not None:
                                dets = dets.tolist()
                            if scores is not None:
                                scores = scores.tolist()
                        except RuntimeError:
                            pass

                    results[img_filepath] = {"detections": dets, "scores": scores}
                    pbar.update(1)

    with open(save_json_filepath, "w") as json_file:
        json.dump(results, json_file)
    return results
