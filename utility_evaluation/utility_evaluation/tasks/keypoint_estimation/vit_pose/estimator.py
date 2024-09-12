# ©2024 Sony AI America, Inc.
# All rights reserved.

import os
import torch
import numpy as np

from utility_evaluation.common.utils import save_json_file
from mmpose.apis import (
    init_model,
    inference_topdown,
)


from tqdm import tqdm
from typing import Dict, Any, List


def vit_pose_model(cuda: bool = True) -> Dict[str, Any]:
    """Creates an instance of ViTPose human keypoint estimation model.

    Args:
        cuda (bool): If True model is moved to cuda device.
        model_train_data (str): Which model to load based on the training data.

    Returns:
        An instance of the ViTPose human keypoint estimation model and dataset info.

    Raises:
        FileNotFoundError: If model weights file or config file cannot be found.
    """
    # TODO: use project root
    model_weights_path = os.path.join(
        os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
        ),
        "model_weights",
    )

    cfg_path = os.path.join(os.path.dirname(__file__), "configs")

    cfg_filepath = os.path.join(
        cfg_path, "td-hm_ViTPose-huge_8xb64-210e_coco-256x192.py"
    )

    model_weights_filepath = os.path.join(
        model_weights_path,
        "keypoint_estimation/vit_pose",
        "td-hm_ViTPose-huge_3rdparty_coco-256x192-5b738c8e_20230314.pth",
    )

    if not os.path.isfile(model_weights_filepath):
        raise FileNotFoundError(f"Could not find {model_weights_filepath}")

    model = init_model(
        cfg_filepath, model_weights_filepath, device="cuda" if cuda else "cpu"
    )

    # TODO: return model directly; keep dict for compatibility reasons.
    return {
        "model": model,
    }


def run_vit_pose(
    save_json_filepath: str,
    img_filepath_gt_bboxes: Dict[str, List[float]],
    cuda: bool = True,
) -> Dict[str, Any]:
    """This function runs simple baseline over a list of images.

    Args:
        save_json_filepath (str): Save path for storing the results of the simple
            baseline model.
        img_filepath_gt_bboxes (Dict[str, List[float]]): Image filepath key with
            ground-truth person bounding boxes as values.
        cuda (bool): If True model is moved to cuda device.

    Returns:
        Dict[Any, Any]: Returns a dictionary of bbox detections and bbox confidence
            scores.
    """
    save_path, json_basename = os.path.split(save_json_filepath)
    if not json_basename.endswith(".json"):
        raise ValueError("`save_json_filepath` must have a .json extension.")
    os.makedirs(save_path, exist_ok=True)

    vit_pose_model_dict = vit_pose_model(cuda=cuda)
    model = vit_pose_model_dict["model"]

    results: Dict[str, Any] = {}
    with tqdm(
        total=len(img_filepath_gt_bboxes),
        desc="Keypoint Estimation - Run vit_pose on images",
    ) as pbar:
        with torch.no_grad():
            for img_filepath, gt_bboxes in img_filepath_gt_bboxes.items():
                dets = []
                scores = []

                for gt_bbox in gt_bboxes:
                    result = inference_topdown(
                        model,
                        img_filepath,
                        bbox_format="xyxy",
                        bboxes=[gt_bbox],  # TODO: pass all at once.
                    )

                    keypoints = result[0].pred_instances.keypoints
                    keypoint_scores = result[0].pred_instances.keypoint_scores

                    dets.append(keypoints.squeeze().tolist())
                    scores.append(
                        np.expand_dims(keypoint_scores.squeeze(), axis=1).tolist()
                    )

                pbar.update(1)

                results[img_filepath] = {"detections": dets, "scores": scores}

    save_json_file(filepath=save_json_filepath, data=results)
    return results
