# ©2024 Sony AI America, Inc.
# All rights reserved.

import os
from utility_evaluation.common.utils import save_json_file
import torch
from torch import nn
import yaml
import numpy as np
import cv2

from utility_evaluation.tasks.keypoint_estimation.simple_baseline.simple_baseline import (  # noqa
    get_pose_net,
)
from utility_evaluation.tasks.keypoint_estimation.utils import (
    _box2cs,
    get_final_preds,
    get_affine_transform,
)
from torchvision.transforms import transforms

from tqdm import tqdm

from typing import Dict, Any, List


def simple_baseline_model(
    cuda: bool = True, model_train_data: str = "coco"
) -> nn.Module:
    """Creates an instance of Simple Baseline human keypoint estimation model.

    Args:
        cuda (bool): If True model is moved to cuda device.
        model_train_data (str): Which model to load based on the training data.

    Returns:
        An instance of the Simple Baseline human keypoint estimation model.

    Raises:
        FileNotFoundError: If model weights file or config file cannot be found.
    """
    model_train_data = model_train_data.lower()
    if model_train_data not in ["coco", "mpii"]:
        raise ValueError("model_train_data must be one of 'coco' or 'mpii'.")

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
        "utility_evaluation/tasks/keypoint_estimation/simple_baseline/configs",
    )

    if model_train_data == "coco":
        cfg_filepath = os.path.join(
            cfg_path, "coco_resnet152_384x288_d256x3_adam_lr1e-3.yaml"
        )
        model_weights_filepath = os.path.join(
            model_weights_path,
            "keypoint_estimation/simple_baseline",
            "pose_resnet_152_384x288.pth.tar",
        )
    else:
        cfg_filepath = os.path.join(
            cfg_path, "mpii_resnet152_384x384_d256x3_adam_lr1e-3.yaml"
        )
        model_weights_filepath = os.path.join(
            model_weights_path,
            "keypoint_estimation/simple_baseline",
            "pose_resnet_152_384x384.pth.tar",
        )

    if not os.path.isfile(cfg_filepath):
        raise FileNotFoundError(f"Could not find {cfg_filepath}")

    if not os.path.isfile(model_weights_filepath):
        raise FileNotFoundError(f"Could not find {model_weights_filepath}")

    with open(cfg_filepath, "r") as cfg_file:
        cfg = yaml.safe_load(cfg_file)

    model = get_pose_net(cfg=cfg)
    model.load_state_dict(torch.load(model_weights_filepath), strict=True)

    if cuda:
        return model.eval().cuda()
    else:
        return model.eval()


def run_simple_baseline(
    save_json_filepath: str,
    img_filepath_gt_bboxes: Dict[str, List[float]],
    input_size: List[int],
    cuda: bool = True,
) -> Dict[str, Any]:
    """This function runs simple baseline over a list of images.

    Args:
        save_json_filepath (str): Save path for storing the results of the simple
            baseline model.
        img_filepath_gt_bboxes (Dict[str, List[float]]): Image filepath key with
            ground-truth person bounding boxes as values.
        input_size (List[int]): Model input size.
        cuda (bool): If True model is moved to cuda device.

    Returns:
        Dict[Any, Any]: Returns a dictionary of bbox detections and bbox confidence
            scores.
    """
    save_path, json_basename = os.path.split(save_json_filepath)
    if not json_basename.endswith(".json"):
        raise ValueError("`save_json_filepath` must have a .json extension.")
    os.makedirs(save_path, exist_ok=True)

    model = simple_baseline_model(cuda=cuda)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    results: Dict[str, Any] = {}
    with tqdm(
        total=len(img_filepath_gt_bboxes),
        desc="Keypoint Estimation - Run simple_baseline on images",
    ) as pbar:
        with torch.no_grad():
            for img_filepath, gt_bboxes in img_filepath_gt_bboxes.items():
                dets = []
                scores = []
                for gt_bbox in gt_bboxes:
                    image_data = cv2.imread(
                        img_filepath, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
                    )

                    c, s = _box2cs(gt_bbox, input_size[0], input_size[1], fmt="xyxy")
                    r = 0
                    trans = get_affine_transform(c, s, r, input_size)
                    model_input = cv2.warpAffine(
                        image_data,
                        trans,
                        (int(input_size[0]), int(input_size[1])),
                        flags=cv2.INTER_LINEAR,
                    )

                    model_input = transform(model_input).unsqueeze(0)
                    if cuda:
                        model_input = model_input.cuda()

                    result = model(model_input)

                    keypoints, keypoint_scores = get_final_preds(
                        True,
                        result.clone().cpu().numpy(),
                        np.asarray([c]),
                        np.asarray([s]),
                    )

                    keypoints, keypoint_scores = keypoints[0], keypoint_scores[0]

                    dets.append(keypoints.tolist())
                    scores.append(keypoint_scores.tolist())

                pbar.update(1)

                results[img_filepath] = {"detections": dets, "scores": scores}

    save_json_file(filepath=save_json_filepath, data=results)
    return results
