# ©2024 Sony AI America, Inc.
# All rights reserved.

import os

from utility_evaluation.common.utils import save_json_file

import torch
from torch import nn

from mmdet.apis import init_detector, inference_detector
from mmdet.utils import register_all_modules
from tqdm import tqdm

from pycocotools.mask import encode
import numpy as np

from typing import List, Dict, Any


def mask_rcnn_model(cuda: bool = True) -> nn.Module:
    """Creates an instance of Mask R-CNN instance segmentation model.

    Args:
        cuda (bool): If True model is moved to cuda device.

    Returns:
        An instance of the Mask2Former Mask R-CNN instance segmentation model.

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
        "utility_evaluation/tasks/person_parsing/mask_rcnn_instance/configs",
    )

    cfg_filepath = os.path.join(cfg_path, "mask-rcnn_x101-64x4d_fpn_ms-poly_3x_coco.py")

    model_weights_filepath = os.path.join(
        model_weights_path,
        "person_parsing/mask_rcnn_instance",
        "mask_rcnn_x101_64x4d_fpn_mstrain-poly_3x_coco_20210526_120447-c376f129.pth",
    )

    if not os.path.isfile(cfg_filepath):
        raise FileNotFoundError(f"Could not find {cfg_filepath}")

    if not os.path.isfile(model_weights_filepath):
        raise FileNotFoundError(f"Could not find {model_weights_filepath}")

    register_all_modules()

    device = "cuda" if cuda else "cpu"
    return init_detector(cfg_filepath, model_weights_filepath, device=device)


def run_mask_rcnn(
    save_json_filepath: str,
    img_filepaths: List[str],
    cuda: bool = True,
    toRLE: bool = False,
) -> Dict[str, Any]:
    """This function runs mask rcnn over a list of images.

    Args:
        save_json_filepath (str): Save path for storing the results of the dlib
            detector.
        img_filepaths (List[str]): List of image filepaths.
        cuda (bool): If True model is moved to cuda device.
        toRLE (bool): Whether to convert the binary mask to RLE code.
    Returns:
        Dict[Any, Any]: Returns a dictionary of bbox detections and bbox confidence
            scores.
    """
    save_path, json_basename = os.path.split(save_json_filepath)
    if not json_basename.endswith(".json"):
        raise ValueError("`save_json_filepath` must have a .json extension.")
    os.makedirs(save_path, exist_ok=True)

    model = mask_rcnn_model(cuda=cuda)

    # ignore has no attribute get mypy error.
    class_names = model.dataset_meta.get("classes")  # type: ignore

    results: Dict[str, Any] = {}
    with tqdm(total=len(img_filepaths), desc="Processing Images") as pbar:
        with torch.no_grad():
            for img_filepath in img_filepaths:
                result = inference_detector(model, img_filepath)
                mask_scores = (
                    result.get("pred_instances").get("scores").cpu().numpy().tolist()
                )
                labels = (
                    result.get("pred_instances").get("labels").cpu().numpy().tolist()
                )
                masks = result.get("pred_instances").get("masks").cpu().numpy().tolist()

                dets = []
                scores = []
                for mask_score, label, mask in zip(mask_scores, labels, masks):
                    if class_names[label] == "person":
                        if toRLE:
                            maskRLE = encode(np.asfortranarray(np.array(mask)))
                            maskRLE["counts"] = maskRLE["counts"].decode("utf-8")
                            dets.append(maskRLE)
                        else:
                            dets.append(mask)
                        scores.append(mask_score)

                if len(dets) == 0:
                    results[img_filepath] = {"detections": None, "scores": None}
                else:
                    results[img_filepath] = {"detections": dets, "scores": scores}
                pbar.update(1)

    save_json_file(filepath=save_json_filepath, data=results)
    return results
