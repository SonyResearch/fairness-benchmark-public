# ©2024 Sony AI America, Inc.
# All rights reserved.
from typing import List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np


def visualize_keypoints(
    keypoints: List[Optional[list | tuple]],
    image_shape: tuple = None,
    bgr_image: np.ndarray = None,
    connected_keypoints: List[Tuple[int]] = None,
    alpha: float = 0.5,
    radius: int = 2,
    color: tuple = None,
    imshow: bool = False,
    debug: bool = False,
):
    """
    Visualize the keypoints, (optionally) on the original image.
    Params:
        keypoints (list): a list of keypoints to visualize, each keypoint is presented as (x, y)
        image_shape (tuple): (image_height, image_width)
        bgr_image (numpy array): original image to plot keypoints on, read from cv2.imread
        connected_keypoints (list): pairs of connected keypoints, each pair is given by (kpt1_idx, kpt2_idx)
        alpha (float): alpha of keypoints
        radius (int): radius of keypoints
        color (tuple): color of keypoints
        imshow (bool): wheather to pop up the visualization
        debug (bool): wheather to concatenate original image to result image
    """
    if image_shape is None:
        if bgr_image is None:
            raise ValueError("image_shape or bgr_image should be given")
        else:
            image_shape = bgr_image.shape[:2]
    else:
        if bgr_image is None:
            bgr_image = np.zeros((*image_shape, 3)) + 255
        else:
            assert bgr_image.shape[:2] == image_shape

    color = color or (0, 0, 255)  # Red color in BGR
    # add keypoints on bgr_image
    keypoints = [[int(coord) for coord in keypoint] for keypoint in keypoints]
    visualized_image = np.copy(bgr_image)
    for keypoint in keypoints:
        cv2.circle(
            visualized_image,
            keypoint,
            radius=int(radius),
            color=color,
            thickness=-1,
        )
    # add connection links
    if connected_keypoints is not None:
        for connected_pair in connected_keypoints:
            kpt0 = keypoints[connected_pair[0]]
            kpt1 = keypoints[connected_pair[1]]
            cv2.line(visualized_image, kpt0, kpt1, color, thickness=2)
    if alpha < 1.0:
        visualized_image = cv2.addWeighted(
            visualized_image, 1 - alpha, bgr_image, alpha, 0
        )

    # Display the result
    if imshow:
        plt.imshow(cv2.cvtColor(visualized_image, cv2.COLOR_BGR2RGB))
        plt.axis("off")  # Hide axes
        plt.show()

    if debug:
        return np.concatenate((bgr_image, visualized_image), axis=1)
    else:
        return visualized_image


def visualize_bbox(
    bbox: Optional[list | tuple],
    image_shape: tuple = None,
    bgr_image: np.ndarray = None,
    bbox_format: str = "xyxy",
    alpha: float = 0.5,
    thickness: int = 2,
    color: tuple = None,
    imshow: bool = False,
    debug: bool = False,
):
    """
    Visualize the keypoints, (optionally) on the original image.
    Params:
        bbox (list|tuple): bounding box in (x0, y0, x1, y1) or (x0, y0, w, h)
        image_shape (tuple): (image_height, image_width)
        bgr_image (numpy array): original image to plot bounding box on, read from cv2.imread
        bbox_format (str): xyxy or xywh
        alpha (float): alpha of bounding box
        thickness (int): thickness of bounding box
        color (tuple): color of bounding box
        imshow (bool): wheather to pop up the visualization
        debug (bool): wheather to concatenate original image to result image
    """
    if bbox_format == "xyxy":
        x0, y0, x1, y1 = bbox
    elif bbox_format == "xywh":
        x0, y0, w, h = bbox
        x1 = x0 + w
        y1 = y0 + h
    elif bbox_format == "cs":
        center, scale = bbox
        w, h = scale[0], scale[1]
        x0 = center[0] - w * 0.5
        x1 = center[0] + w * 0.5
        y0 = center[1] - h * 0.5
        y1 = center[1] + h * 0.5
    else:
        raise ValueError(f"{bbox_format = } is not supported!")
    x0 = int(x0)
    y0 = int(y0)
    x1 = int(x1)
    y1 = int(y1)

    if image_shape is None:
        if bgr_image is None:
            raise ValueError("image_shape or bgr_image should be given")
        else:
            image_shape = bgr_image.shape[:2]
    else:
        if bgr_image is None:
            bgr_image = np.zeros((*image_shape, 3)) + 255
        else:
            assert bgr_image.shape[:2] == image_shape

    color = color or (0, 0, 255)  # Red color in BGR
    # add bounding box on bgr_image
    visualized_image = np.copy(bgr_image)
    cv2.line(visualized_image, (x0, y0), (x1, y0), color, thickness=thickness)
    cv2.line(visualized_image, (x0, y0), (x0, y1), color, thickness=thickness)
    cv2.line(visualized_image, (x0, y1), (x1, y1), color, thickness=thickness)
    cv2.line(visualized_image, (x1, y0), (x1, y1), color, thickness=thickness)

    if alpha < 1.0:
        visualized_image = cv2.addWeighted(
            visualized_image, 1 - alpha, bgr_image, alpha, 0
        )

    # Display the result
    if imshow:
        plt.imshow(cv2.cvtColor(visualized_image, cv2.COLOR_BGR2RGB))
        plt.axis("off")  # Hide axes
        plt.show()

    if debug:
        return np.concatenate((bgr_image, visualized_image), axis=1)
    else:
        return visualized_image


DEFAULT_MASK_COLORS = [
    [255, 255, 255],
    [255, 85, 0],
    [255, 170, 0],
    [255, 0, 85],
    [255, 0, 170],
    [0, 255, 0],
    [85, 255, 0],
    [170, 255, 0],
    [0, 255, 85],
    [0, 255, 170],
    [0, 0, 255],
    [85, 0, 255],
    [170, 0, 255],
    [0, 85, 255],
    [0, 170, 255],
    [255, 255, 0],
    [255, 255, 85],
    [255, 255, 170],
    [255, 0, 255],
    [255, 85, 255],
    [255, 170, 255],
    [0, 255, 255],
    [85, 255, 255],
    [170, 255, 255],
]


def visualize_segmentation_masks(
    segmentation_masks: List[np.array],
    image_shape: tuple = None,
    bgr_image: np.ndarray = None,
    mask_colors: list = None,
    imshow: bool = False,
    debug: bool = False,
):
    """ """
    if image_shape is None:
        if bgr_image is None:
            raise ValueError("image_shape or bgr_image should be given")
        else:
            image_shape = bgr_image.shape[:2]
    else:
        if bgr_image is None:
            bgr_image = np.zeros((*image_shape, 3)) + 255
        else:
            assert bgr_image.shape[:2] == image_shape

    mask_colors = mask_colors or DEFAULT_MASK_COLORS
    segmentation_masks_image = np.zeros((*image_shape, 3)) + 255
    for mask in segmentation_masks:
        for mask_class in range(min(mask), max(mask) + 1):
            index = np.where(mask == mask_class)
            segmentation_masks_image[index[0], index[1], :] = (
                mask_colors[mask_class]
                if mask_class < len(mask_colors)
                else [255, 255, 255]
            )

    visualized_image = cv2.addWeighted(bgr_image, 0.4, segmentation_masks_image, 0.6, 0)

    if imshow:
        plt.imshow(cv2.cvtColor(visualized_image, cv2.COLOR_BGR2RGB))
        plt.axis("off")  # Hide axes
        plt.show()

    if debug:
        return np.concatenate((bgr_image, visualized_image), axis=1)
    else:
        return visualized_image
