# ©2024 Sony AI America, Inc.
# All rights reserved.

import os

from utility_evaluation.common.utils import save_json_file

import torch
from torch import nn

from mmdet.apis import init_detector, inference_detector
from mmdet.utils import register_all_modules
from tqdm import tqdm

from typing import List, Dict, Any


def detr_model(cuda: bool = True) -> nn.Module:
    """Creates an instance of DETR (End-to-End Object Detection with Transformers)
    object detection model.

    Args:
        cuda (bool): If True model is moved to cuda device.

    Returns:
        An instance of the DETR (End-to-End Object Detection with Transformers)
        object detection model.

    Raises:
        FileNotFoundError: If model weights file or config file cannot be found.
    """
    model_weights_path = os.path.join(
        os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
        ),
        "model_weights",
    )

    cfg_path = os.path.join(
        os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
        ),
        "utility_evaluation/tasks/person_detection/detr/configs",
    )

    cfg_filepath = os.path.join(cfg_path, "detr_r50_8xb2-150e_coco.py")

    model_weights_filepath = os.path.join(
        model_weights_path,
        "person_detection/detr",
        "detr_r50_8xb2-150e_coco_20221023_153551-436d03e8.pth",
    )

    if not os.path.isfile(cfg_filepath):
        raise FileNotFoundError(f"Could not find {cfg_filepath}")

    if not os.path.isfile(model_weights_filepath):
        raise FileNotFoundError(f"Could not find {model_weights_filepath}")

    register_all_modules()

    device = "cuda" if cuda else "cpu"
    return init_detector(cfg_filepath, model_weights_filepath, device=device)


def run_detr(
    save_json_filepath: str,
    img_filepaths: List[str],
    cuda: bool = True,
) -> Dict[str, Any]:
    """This function runs detr over a list of images.

    Args:
        save_json_filepath (str): Save path for storing the results of the dlib
            detector.
        img_filepaths (List[str]): List of image filepaths.
        cuda (bool): If True model is moved to cuda device.

    Returns:
        Dict[Any, Any]: Returns a dictionary of bbox detections and bbox confidence
            scores.
    """
    save_path, json_basename = os.path.split(save_json_filepath)
    if not json_basename.endswith(".json"):
        raise ValueError("`save_json_filepath` must have a .json extension.")
    os.makedirs(save_path, exist_ok=True)

    model = detr_model(cuda=cuda)

    # ignore has no attribute get mypy error.
    class_names = model.dataset_meta.get("classes")  # type: ignore

    results: Dict[str, Any] = {}
    with tqdm(
        total=len(img_filepaths), desc="Person Detection - Run detr on images"
    ) as pbar:
        with torch.no_grad():
            for img_filepath in img_filepaths:
                result = inference_detector(model, img_filepath)
                bboxes = (
                    result.get("pred_instances").get("bboxes").cpu().numpy().tolist()
                )
                bbox_scores = (
                    result.get("pred_instances").get("scores").cpu().numpy().tolist()
                )
                labels = (
                    result.get("pred_instances").get("labels").cpu().numpy().tolist()
                )

                dets = []
                scores = []
                for bbox, bbox_score, label in zip(bboxes, bbox_scores, labels):
                    if class_names[label] == "person":
                        dets.append(bbox)
                        scores.append(bbox_score)

                if len(dets) == 0:
                    results[img_filepath] = {"detections": None, "scores": None}
                else:
                    results[img_filepath] = {"detections": dets, "scores": scores}
                pbar.update(1)

    save_json_file(filepath=save_json_filepath, data=results)
    return results
