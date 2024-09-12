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


def faster_rcnn_model(cuda: bool = True) -> nn.Module:
    """Creates an instance of Faster R-CNN object detection model.

    Model only detects people, i.e., it was trained on a subset of COCO.

    Args:
        cuda (bool): If True model is moved to cuda device.

    Returns:
        An instance of the Faster R-CNN object detection model.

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
        "utility_evaluation/tasks/person_detection/faster_rcnn/configs",
    )

    cfg_filepath = os.path.join(
        cfg_path, "faster-rcnn_r50-caffe_fpn_ms-1x_coco-person.py"
    )

    model_weights_filepath = os.path.join(
        model_weights_path,
        "person_detection/faster_rcnn",
        "faster_rcnn_r50_fpn_1x_coco-person_20201216_175929-d022e227.pth",
    )

    if not os.path.isfile(cfg_filepath):
        raise FileNotFoundError(f"Could not find {cfg_filepath}")

    if not os.path.isfile(model_weights_filepath):
        raise FileNotFoundError(f"Could not find {model_weights_filepath}")

    register_all_modules()

    device = "cuda" if cuda else "cpu"
    return init_detector(cfg_filepath, model_weights_filepath, device=device)


def run_faster_rcnn(
    save_json_filepath: str,
    img_filepaths: List[str],
    cuda: bool = True,
) -> Dict[str, Any]:
    """This function runs faster rcnn over a list of images.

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

    model = faster_rcnn_model(cuda=cuda)

    # ignore has no attribute get mypy error.
    class_names = model.dataset_meta.get("classes")  # type: ignore

    results: Dict[str, Any] = {}
    with tqdm(
        total=len(img_filepaths), desc="Person Detection - Run faster_rcnn on images"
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
