# ©2024 Sony AI America, Inc.
# All rights reserved.
import os.path
from tqdm import tqdm

import numpy as np
import piq
from piq.feature_extractors import InceptionV3

import torchvision.transforms as transforms
import torch
import torch.nn.functional as F

from sklearn.metrics import confusion_matrix

from typing import List, Tuple, Union

from utility_evaluation.common.utils import check_list_lengths
from utility_evaluation.common.loaders import image_data_loader_from_paths
from utility_evaluation.tasks.face_verification.curricular_face.verifier import (
    curricular_face_model,
)
from utility_evaluation.tasks.face_verification.arcface.utils import align_faces


def structural_similarity_index_score(
    image_paths_1: List[str],
    image_paths_2: List[str],
    exif_transpose: bool = True,
    batch_size: int = 32,
    num_workers: int = 8,
) -> List[float]:
    """
    Calculates the Structural Similarity Index (SSIM) between paired images.

    Args:
        image_paths_1 (List[str]): A list of strings representing the paths to the
            first set of image files.
        image_paths_2 (List[str]): A list of strings representing the paths to the
            second set of image files.
        exif_transpose (bool): A boolean indicating whether to apply EXIF orientation
            correction. Default is True.
        batch_size (int): The batch size to use when loading images. Default is 32.
        num_workers (int): Number of workers to load data in parallel.

    Returns:
        A list of floats representing the SSIM between paired images.
    """
    check_list_lengths(list_1=image_paths_1, list_2=image_paths_2)

    transform = transforms.Compose(
        [transforms.Resize((256, 256)), transforms.ToTensor()]
    )

    data_loader_1, data_loader_2 = image_data_loader_from_paths(
        image_paths_1=image_paths_1,
        image_paths_2=image_paths_2,
        transform=transform,
        exif_transpose=exif_transpose,
        num_workers=num_workers,
        batch_size=batch_size,
    )

    ssim_scores = []
    for image_batch_1, image_batch_2 in zip(data_loader_1, data_loader_2):
        batch_ssim_scores = piq.ssim(
            image_batch_1["images"],
            image_batch_2["images"],
            data_range=1.0,
            reduction="none",
        )
        ssim_scores.extend(batch_ssim_scores)

    return [ssim_score.item() for ssim_score in ssim_scores]


def peak_signal_to_noise_ratio_score(
    image_paths_1: List[str],
    image_paths_2: List[str],
    exif_transpose: bool = True,
    batch_size: int = 32,
    num_workers: int = 8,
) -> List[float]:
    """
    Calculates the peak signal-to-noise ratio (PSNR) between paired images.

    Args:
        image_paths_1 (List[str]): A list of strings representing the paths to the
            first set of image files.
        image_paths_2 (List[str]): A list of strings representing the paths to the
            second set of image files.
        exif_transpose (bool): A boolean indicating whether to apply EXIF orientation
            correction. Default is True.
        batch_size (int): The batch size to use when loading images. Default is 32.
        num_workers (int): Number of workers to load data in parallel.

    Returns:
        A list of floats representing the PSNR between paired images.
    """
    check_list_lengths(list_1=image_paths_1, list_2=image_paths_2)

    transform = transforms.Compose(
        [transforms.Resize((256, 256)), transforms.ToTensor()]
    )

    data_loader_1, data_loader_2 = image_data_loader_from_paths(
        image_paths_1=image_paths_1,
        image_paths_2=image_paths_2,
        transform=transform,
        exif_transpose=exif_transpose,
        num_workers=num_workers,
        batch_size=batch_size,
    )

    psnr_scores = []
    with tqdm(
        total=len(image_paths_1),
        desc="Compute the Peak Signal-to-Noise Ratio (PSNR) between paired images",
    ) as pbar:
        for image_batch_1, image_batch_2 in zip(data_loader_1, data_loader_2):
            batch_psnr_scores = piq.psnr(
                image_batch_1["images"],
                image_batch_2["images"],
                data_range=1.0,
                reduction="none",
            )
            psnr_scores.extend(batch_psnr_scores)
            pbar.update(len(image_batch_1["images"]))

    return [psnr_score.item() for psnr_score in psnr_scores]


def mean_squared_error_score(
    image_paths_1: List[str],
    image_paths_2: List[str],
    exif_transpose: bool = True,
    batch_size: int = 32,
    num_workers: int = 8,
) -> List[float]:
    """
    Compute the mean squared error (MSE) between paired images.

    Args:
        image_paths_1 (List[str]): A list of strings representing the paths to the
            first set of image files.
        image_paths_2 (List[str]): A list of strings representing the paths to the
            second set of image files.
        exif_transpose (bool): A boolean indicating whether to apply EXIF orientation
            correction. Default is True.
        batch_size (int): The batch size to use when loading images. Default is 32.
        num_workers (int): Number of workers to load data in parallel.

    Returns:
        A list of floats representing the MSE between paired images.
    """
    check_list_lengths(list_1=image_paths_1, list_2=image_paths_2)

    transform = transforms.Compose(
        [transforms.Resize((256, 256)), transforms.ToTensor()]
    )

    data_loader_1, data_loader_2 = image_data_loader_from_paths(
        image_paths_1=image_paths_1,
        image_paths_2=image_paths_2,
        transform=transform,
        exif_transpose=exif_transpose,
        num_workers=num_workers,
        batch_size=batch_size,
    )

    mse_scores: List[torch.Tensor] = []
    for image_batch_1, image_batch_2 in zip(data_loader_1, data_loader_2):
        batch_mse_scores = torch.mean(
            (image_batch_1["images"] - image_batch_2["images"]) ** 2, dim=[1, 2, 3]
        )
        mse_scores.extend(batch_mse_scores)

    return [mse_score.item() for mse_score in mse_scores]


def mean_absolute_error(
    image_paths_1: List[str],
    image_paths_2: List[str],
    exif_transpose: bool = True,
    batch_size: int = 32,
    num_workers: int = 8,
) -> List[float]:
    """
    Compute the mean absolute error (MAE) between paired images.

    Args:
        image_paths_1 (List[str]): A list of strings representing the paths to the
            first set of image files.
        image_paths_2 (List[str]): A list of strings representing the paths to the
            second set of image files.
        exif_transpose (bool): A boolean indicating whether to apply EXIF orientation
            correction. Default is True.
        batch_size (int): The batch size to use when loading images. Default is 32.
        num_workers (int): Number of workers to load data in parallel.

    Returns:
        A list of floats representing the MAE between paired images.
    """
    check_list_lengths(list_1=image_paths_1, list_2=image_paths_2)

    transform = transforms.Compose(
        [transforms.Resize((256, 256)), transforms.ToTensor()]
    )

    data_loader_1, data_loader_2 = image_data_loader_from_paths(
        image_paths_1=image_paths_1,
        image_paths_2=image_paths_2,
        transform=transform,
        exif_transpose=exif_transpose,
        num_workers=num_workers,
        batch_size=batch_size,
    )

    mae_scores: List[torch.Tensor] = []
    for image_batch_1, image_batch_2 in zip(data_loader_1, data_loader_2):
        batch_mae_scores = torch.mean(
            torch.abs(image_batch_1["images"] - image_batch_2["images"]), dim=[1, 2, 3]
        )
        mae_scores.extend(batch_mae_scores)

    return [mae_score.item() for mae_score in mae_scores]


@torch.no_grad()
def learned_perceptual_image_patch_similarity_score(
    image_paths_1: List[str],
    image_paths_2: List[str],
    exif_transpose: bool = True,
    batch_size: int = 32,
    num_workers: int = 8,
) -> List[float]:
    """
    Compute the Learned Perceptual Image Patch Similarity (LPIPS) between paired images.

    Args:
        image_paths_1 (List[str]): A list of strings representing the paths to the
            first set of image files.
        image_paths_2 (List[str]): A list of strings representing the paths to the
            second set of image files.
        exif_transpose (bool): A boolean indicating whether to apply EXIF orientation
            correction. Default is True.
        batch_size (int): The batch size to use when loading images. Default is 32.
        num_workers (int): Number of workers to load data in parallel.

    Returns:
        A list of floats representing the LPIPS between paired images.
    """
    check_list_lengths(list_1=image_paths_1, list_2=image_paths_2)

    transform = transforms.Compose(
        [transforms.Resize((256, 256)), transforms.ToTensor()]
    )

    data_loader_1, data_loader_2 = image_data_loader_from_paths(
        image_paths_1=image_paths_1,
        image_paths_2=image_paths_2,
        transform=transform,
        exif_transpose=exif_transpose,
        num_workers=num_workers,
        batch_size=batch_size,
    )

    lpips_metric = piq.LPIPS(reduction="none")

    lpips_scores = []
    with tqdm(
        total=len(image_paths_1),
        desc="Compute the Learned Perceptual Image Patch Similarity (LPIPS) between paired images",
    ) as pbar:
        for image_batch_1, image_batch_2 in zip(data_loader_1, data_loader_2):
            batch_lpips_scores = lpips_metric(
                image_batch_1["images"], image_batch_2["images"]
            )
            lpips_scores.extend(batch_lpips_scores)
            pbar.update(len(image_batch_1["images"]))

    return [lpips_score.item() for lpips_score in lpips_scores]


@torch.no_grad()
def frechet_inception_distance_score(
    image_paths_1: List[str],
    image_paths_2: List[str],
    exif_transpose: bool = True,
    batch_size: int = 32,
    num_workers: int = 8,
) -> float:
    """
    Compute the Frechet Inception Distance (FID) between two sets of images.

    Args:
        image_paths_1 (List[str]): A list of strings representing the paths to the
            first set of image files.
        image_paths_2 (List[str]): A list of strings representing the paths to the
            second set of image files.
        exif_transpose (bool): A boolean indicating whether to apply EXIF orientation
            correction. Default is True.
        batch_size (int): The batch size to use when loading images. Default is 32.
        num_workers (int): Number of workers to load data in parallel.

    Returns:
        A float representing the FID between the two sets of images.
    """
    check_list_lengths(list_1=image_paths_1, list_2=image_paths_2)

    transform = transforms.Compose(
        [
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )

    feature_extractor = InceptionV3(resize_input=False, normalize_input=False)

    data_loader_1, data_loader_2 = image_data_loader_from_paths(
        image_paths_1=image_paths_1,
        image_paths_2=image_paths_2,
        transform=transform,
        exif_transpose=exif_transpose,
        num_workers=num_workers,
        batch_size=batch_size,
    )

    fid_metric = piq.FID()

    image_features_1 = fid_metric.compute_feats(
        loader=data_loader_1, feature_extractor=feature_extractor, device="cuda"
    )
    image_features_2 = fid_metric.compute_feats(
        loader=data_loader_2, feature_extractor=feature_extractor, device="cuda"
    )

    return fid_metric(image_features_1, image_features_2).item()


def true_accept_rate_at_false_accept_rate_score(
    true_labels: List[int], predicted_scores: List[float], far_targets: List[float]
) -> List[float]:
    """
    Computes the true accept rate (TAR) at different false accept rates (FAR).

    Parameters:
        true_labels (List[int]): A list of true labels (1 for genuine and 0 for
            impostor).
        predicted_scores (List[float]): A list of predicted scores for each instance.
        far_targets (List[float]): A list of false accept rate (FAR) targets to
            compute TAR for.

    Returns:
        List[float]: A list of TAR values corresponding to each FAR target.

    Raises:
        ValueError: If true_labels and predicted_scores have different lengths, or
            if any FAR target is less than 0 or greater than 1.

    """
    check_list_lengths(true_labels, predicted_scores)

    if any(far_target < 0 or far_target > 1 for far_target in far_targets):
        raise ValueError("FAR targets must be between 0 and 1")

    # Sort the instances by decreasing predicted score.
    sorted_indices = sorted(
        range(len(predicted_scores)), key=lambda i: predicted_scores[i], reverse=True
    )

    # Find the threshold that achieves each target FAR using binary search.
    n = len(true_labels)
    tar_at_far = []
    for far_target in far_targets:
        lo, hi = 0, len(predicted_scores) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            threshold = predicted_scores[sorted_indices[mid]]
            predicted_labels = [
                1 if score >= threshold else 0 for score in predicted_scores
            ]
            conf_matrix = confusion_matrix(true_labels, predicted_labels)
            far_value = conf_matrix[0, 1] / (conf_matrix[0, 1] + conf_matrix[1, 1])
            if far_value <= far_target * n:
                tar = conf_matrix[1, 1] / (conf_matrix[1, 1] + conf_matrix[1, 0])
                tar_at_far.append(tar)
                break
            elif predicted_scores[sorted_indices[mid - 1]] < threshold:
                break
            else:
                hi = mid - 1
        else:
            tar_at_far.append(0)

    return tar_at_far


@torch.no_grad()
def curricular_face_score(
    image_paths_1: List[str],
    image_paths_2: List[str],
    exif_transpose: bool = True,
    batch_size: int = 32,
    num_workers: int = 8,
    images_aligned: bool = True,
    cuda: bool = True,
) -> List[float]:
    """
    Compute the CurricularFace embedding similarity between paired images.

    Args:
        image_paths_1 (List[str]): A list of strings representing the paths to the
            first set of image files.
        image_paths_2 (List[str]): A list of strings representing the paths to the
            second set of image files.
        exif_transpose (bool): A boolean indicating whether to apply EXIF orientation
            correction. Default is True.
        batch_size (int): The batch size to use when loading images. Default is 32.
        num_workers (int): Number of workers to load data in parallel.

    Returns:
        A list of floats representing the CurricularFace embedding similarities
            between paired images.
    """

    check_list_lengths(list_1=image_paths_1, list_2=image_paths_2)

    if not images_aligned:
        aligned_img_filepaths_1 = []
        for x in image_paths_1:
            aligned_img_filepaths_1.append("temp/temp_aligned_1_" + os.path.basename(x))

        aligned_img_filepaths_2 = []
        for x in image_paths_2:
            aligned_img_filepaths_2.append("temp/temp_aligned_2_" + os.path.basename(x))

        success_1 = align_faces(
            img_filepaths=image_paths_1,
            aligned_img_filepaths=aligned_img_filepaths_1,
            crop_size=112,
            cuda=cuda,
        )
        success_2 = align_faces(
            img_filepaths=image_paths_2,
            aligned_img_filepaths=aligned_img_filepaths_2,
            crop_size=112,
            cuda=cuda,
        )

        for x in range(len(success_1)):  # type: ignore
            if success_1[x] != success_2[x]:  # type: ignore
                success_1[x] = False  # type: ignore
                success_2[x] = False  # type: ignore
    else:
        success_1 = [True for _ in range(len(image_paths_1))]
        success_2 = success_1
        aligned_img_filepaths_1 = image_paths_1
        aligned_img_filepaths_2 = image_paths_2

    model = curricular_face_model()

    transform = transforms.Compose(
        [
            transforms.Resize((112, 112)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )

    data_loader_1, data_loader_2 = image_data_loader_from_paths(
        image_paths_1=[x for x, s in zip(aligned_img_filepaths_1, success_1) if s],
        image_paths_2=[x for x, s in zip(aligned_img_filepaths_2, success_2) if s],
        transform=transform,
        exif_transpose=exif_transpose,
        num_workers=num_workers,
        batch_size=batch_size,
    )

    image_embeddings_1 = []
    image_embeddings_2 = []
    with tqdm(
        total=len(image_paths_1),
        desc="Compute the CurricularFace Embedding Similarity between paired images",
    ) as pbar:
        for image_batch_1, image_batch_2 in zip(data_loader_1, data_loader_2):
            batch_embeddings_1, _ = model(image_batch_1["images"].cuda())
            batch_embeddings_2, _ = model(image_batch_2["images"].cuda())

            batch_embeddings_1 = batch_embeddings_1.cpu()
            batch_embeddings_2 = batch_embeddings_2.cpu()

            normed_batch_embeddings_1 = F.normalize(batch_embeddings_1, p=2, dim=1)
            normed_batch_embeddings_2 = F.normalize(batch_embeddings_2, p=2, dim=1)

            image_embeddings_1.append(normed_batch_embeddings_1)
            image_embeddings_2.append(normed_batch_embeddings_2)
            pbar.update(len(image_batch_1["images"]))

    torch_image_embeddings_1 = torch.cat(image_embeddings_1, dim=0)
    torch_image_embeddings_2 = torch.cat(image_embeddings_2, dim=0)

    dot_products = (torch_image_embeddings_1 * torch_image_embeddings_2).sum(dim=1)
    dot_products_list = [dot_product for dot_product in dot_products.tolist()]

    if not images_aligned:
        for x in aligned_img_filepaths_1 + aligned_img_filepaths_2:
            try:
                os.remove(x)
            except FileNotFoundError:
                pass

    if len(dot_products_list) == len(image_paths_1):
        return dot_products_list
    else:
        full_dot_products_list = []
        dot_prod_idx = 0
        for x in success_1:  # type: ignore
            if x:
                full_dot_products_list.append(dot_products_list[dot_prod_idx])
                dot_prod_idx += 1
            else:
                full_dot_products_list.append(None)
        return full_dot_products_list


def bbox_intersection_over_union_score(
    box_1: Tuple[float, float, float, float], box_2: Tuple[float, float, float, float]
) -> float:
    """
    Calculate the Intersection over Union (IOU) between two bounding boxes.

    Args:
        box_1 (tuple of floats): A tuple containing the coordinates of the first
            bounding box in the format (x_1, y_1, x_2, y_2) where (x_1, y_1) and (x_2,
            y_2) are the coordinates of the top-left and bottom-right corners of the
            bounding box.
        box_2 (tuple of floats): A tuple containing the coordinates of the second
            bounding box in the format (x_1, y_1, x_2, y_2) where (x_1, y_1) and (x_2,
            y_2) are the coordinates of the top-left and bottom-right corners of the
            bounding box.

    Returns:
        The IOU (float) between the two bounding boxes.
    """
    # Calculate the coordinates of the intersection rectangle
    x_left = max(box_1[0], box_2[0])
    y_top = max(box_1[1], box_2[1])
    x_right = min(box_1[2], box_2[2])
    y_bottom = min(box_1[3], box_2[3])

    # If the intersection is empty, return 0
    if x_right < x_left or y_bottom < y_top:
        return 0.0

    # Calculate the area of intersection rectangle
    intersection_area = (x_right - x_left) * (y_bottom - y_top)

    # Calculate the area of each bounding box
    box_1_area = (box_1[2] - box_1[0]) * (box_1[3] - box_1[1])
    box_2_area = (box_2[2] - box_2[0]) * (box_2[3] - box_2[1])

    # Calculate the IOU by dividing the intersection area by the union area
    iou = intersection_area / float(box_1_area + box_2_area - intersection_area)

    return iou


def segmentation_intersection_over_union_score(
    pred_mask: np.ndarray, gt_mask: np.ndarray
) -> float:
    """
    Computes the intersection over union (IoU) for two binary segmentation masks.

    Args:
        pred_mask (np.ndarray): NumPy array of shape (height, width) representing the
            predicted segmentation mask.
        gt_mask (np.ndarray): NumPy array of shape (height, width) representing the
            ground-truth segmentation mask.

    Returns:
        iou (float): The IoU score between the two masks.
    """

    # Ensure that both masks are binary
    # the input is np.uint8; np.positive keeps the type.
    pred_mask = np.positive(pred_mask)
    gt_mask = np.positive(gt_mask)

    # TODO: delete -- the code is equivalent.
    # Calculate the intersection and union
    # intersection = np.logical_and(gt_mask, pred_mask).sum()
    # union = np.logical_or(gt_mask, pred_mask).sum()

    intersection = np.count_nonzero(gt_mask * pred_mask)
    union = np.count_nonzero(np.maximum(gt_mask, pred_mask))

    # Calculate the IoU score
    iou = intersection / union if union > 0 else 0

    return iou


def f1_score(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """
    Compute the harmonic mean (F1) score for segmentation masks given the predicted and
    ground truth masks.

    Args:
        pred_mask (np.ndarray): NumPy array of shape (height, width) representing the
            predicted segmentation mask.
        gt_mask (np.ndarray): NumPy array of shape (height, width) representing the
            ground-truth segmentation mask.

    Returns:
        f1_score (float): The F1 score between the two masks.
    """
    # Ensure that both masks are binary
    pred_mask = np.asarray(pred_mask).astype(bool)
    gt_mask = np.asarray(gt_mask).astype(bool)

    # True Positives (TP): Intersection of predicted and ground truth masks
    tp = np.count_nonzero(np.logical_and(pred_mask, gt_mask))

    # False Positives (FP): Predicted mask minus true positives
    fp = np.count_nonzero(np.logical_and(pred_mask, np.logical_not(gt_mask)))

    # False Negatives (FN): Ground truth mask minus true positives
    fn = np.count_nonzero(np.logical_and(np.logical_not(pred_mask), gt_mask))

    # F1 score
    f1_value = 2 * tp / (2 * tp + fp + fn)
    return f1_value


def average_precision_score(
    pred_boxes: List[Tuple[float, float, float, float, float]],
    gt_boxes: List[Tuple[float, float, float, float]],
    iou_threshold: float,
) -> np.ndarray:
    """
    Calculate the average precision (AP) for object detection given a list of
    predicted bounding boxes, a list of ground-truth bounding boxes, and a range of
    confidence thresholds.

    Args:
        pred_boxes (list of tuples of floats): A list of predicted bounding boxes,
            each represented as a tuple of (x_1, y_1, x_2, y_2, confidence)
            coordinates where (x_1, y_1) and (x_2, y_2) are the coordinates of the
            top-left and bottom-right corners of the bounding box. Here confidence is
            a float value indicating the confidence of the detector that the bounding
            box contains the object of interest.
        gt_boxes (list of tuples of floats): A list of ground-truth bounding boxes,
            each represented as a tuple of (x_1, y_1, x_2, y_2, confidence)
            coordinates where (x_1, y_1) and (x_2, y_2) are the coordinates of the
            top-left and bottom-right corners of the bounding box.
        iou_threshold (float): A float to define the IoU value that will be used to
            determine whether a predicted bounding box is a true positive or a
            false positive.

    Returns:
        average_precision (np.ndarray): The average precision for object detection.
    """
    # Sort the predicted bounding boxes by confidence score in descending order
    pred_boxes.sort(key=lambda x: x[4], reverse=True)

    num_pred_boxes = len(pred_boxes)
    num_gt_boxes = len(gt_boxes)

    true_positives = np.zeros(num_pred_boxes)
    false_positives = np.zeros(num_pred_boxes)
    matched_gt_boxes = set()

    for i, pred_box in enumerate(pred_boxes):
        best_iou = -float("inf")
        best_gt_index = -1
        for j, gt_box in enumerate(gt_boxes):
            if j in matched_gt_boxes:
                continue
            iou = bbox_intersection_over_union_score(pred_box[:4], gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_index = j

        if best_iou >= iou_threshold and best_gt_index != -1:
            true_positives[i] = 1
            matched_gt_boxes.add(best_gt_index)
        else:
            false_positives[i] = 1

    cum_true_positives = np.cumsum(true_positives)
    cum_false_positives = np.cumsum(false_positives)
    precision = cum_true_positives / (cum_true_positives + cum_false_positives)
    recall = cum_true_positives / num_gt_boxes

    # Calculate the average precision using the precision-recall curve
    precisions_np = np.concatenate(([0.0], precision.tolist(), [0.0]))
    recalls_np = np.concatenate(([0.0], recall.tolist(), [1.0]))
    for i in range(len(precisions_np) - 2, -1, -1):
        precisions_np[i] = max(precisions_np[i], precisions_np[i + 1])

    # Find indices where recall changes
    change_indices = np.where(recalls_np[1:] != recalls_np[:-1])[0]
    average_precision = np.sum(
        (recalls_np[change_indices + 1] - recalls_np[change_indices])
        * precisions_np[change_indices + 1]
    )
    return average_precision


def matched_boxes(
    pred_boxes: List[Tuple[float, float, float, float, float]],
    gt_boxes: List[Tuple[float, float, float, float]],
    iou_threshold: float,
) -> List[int]:
    """
    Get a list of ground truth box idxs that match a predicted bounding box.

    Args:
        pred_boxes (list of tuples of floats): A list of predicted bounding boxes,
            each represented as a tuple of (x_1, y_1, x_2, y_2, confidence)
            coordinates where (x_1, y_1) and (x_2, y_2) are the coordinates of the
            top-left and bottom-right corners of the bounding box. Here confidence is
            a float value indicating the confidence of the detector that the bounding
            box contains the object of interest.
        gt_boxes (list of tuples of floats): A list of ground-truth bounding boxes,
            each represented as a tuple of (x_1, y_1, x_2, y_2, confidence)
            coordinates where (x_1, y_1) and (x_2, y_2) are the coordinates of the
            top-left and bottom-right corners of the bounding box.
        iou_threshold (float): A float to define the IoU value that will be used to
            determine whether a predicted bounding box is a true positive or a
            false positive.

    Returns:
        List[int]: The idxs of ground truth boxes with a matching predicted box.
    """
    # Sort the predicted bounding boxes by confidence score in descending order
    pred_boxes.sort(key=lambda x: x[4], reverse=True)

    num_pred_boxes = len(pred_boxes)

    true_positives = np.zeros(num_pred_boxes)
    matched_gt_boxes = set()

    for i, pred_box in enumerate(pred_boxes):
        best_iou = -float("inf")
        best_gt_index = -1
        for j, gt_box in enumerate(gt_boxes):
            if j in matched_gt_boxes:
                continue
            iou = bbox_intersection_over_union_score(pred_box[:4], gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_index = j

        if best_iou >= iou_threshold and best_gt_index != -1:
            true_positives[i] = 1
            matched_gt_boxes.add(best_gt_index)
    return list(matched_gt_boxes)


def best_iou_scores_for_gt_boxes(
    pred_boxes: list[tuple[float, float, float, float, float]],
    gt_boxes: list[tuple[float, float, float, float]],
) -> list[float]:
    """For every ground truth box, returns the highest IoU with a predicted box."""
    best_iou_scores = []

    for gt_box in gt_boxes:
        best_iou = 0.0
        for pred_box in pred_boxes:
            iou = bbox_intersection_over_union_score(pred_box[:4], gt_box)
            best_iou = max(best_iou, iou)
        best_iou_scores.append(best_iou)

    return best_iou_scores


def best_iou_scores_for_gt_masks(
    pred_masks: list[np.ndarray],
    gt_masks: list[np.ndarray],
) -> list[float]:
    """
    Args:
        pred_masks (List[np.ndarray]): A list of predicted masks,
            each represented as a np.ndarray.

            gt_masks (List[np.ndarray]): A list of ground-truth masks,
            each represented as a np.ndarray.

    Returns:
        List[float]: best iou score per GT mask.
    """

    best_iou_scores = []
    for gt_mask in gt_masks:
        best_iou = 0.0
        for pred_mask in pred_masks:
            iou = segmentation_intersection_over_union_score(pred_mask, gt_mask)
            best_iou = max(best_iou, iou)
        best_iou_scores.append(best_iou)
    return best_iou_scores


def percentage_correct_keypoints_score(
    pred_keypoints: np.ndarray,
    gt_keypoints: np.ndarray,
    face_bbox: Tuple[int, int, int, int],
    thresholds: List[float],
    visible: np.ndarray,
) -> Union[List[float], float]:
    """
    Compute the Percentage of Correct Keypoints (PCK) given the predicted and
    ground-truth keypoints for a single image and a list of thresholds.

    Args:
        pred_keypoints (np.ndarray): A NumPy array of shape (num_keypoints, 2)
            containing the predicted keypoints.
        gt_keypoints (np.ndarray): A NumPy array of shape (num_keypoints, 2)
            containing the ground-truth keypoints.
        face_bbox (tuple of ints): A tuple (x_1, y_1, x_2, y_2) representing the
            bounding box of the face in the image.
        thresholds (list of floats): A list of float values representing the PCK
            thresholds.
        visible (np.ndarray): A NumPy array of shape (num_keypoints, ) indicating
            which keypoints are visible in the ground truth.

    Returns:
        pck_scores (list of floats or float): A list of PCK scores for each
            threshold value in `thresholds`.
    """
    # Euclidean distance between the predicted keypoints and ground-truth keypoints
    distances = np.linalg.norm(pred_keypoints - gt_keypoints, axis=1)

    # Threshold distance based on the face bounding box's diagonal length
    diagonal_length = np.sqrt(
        (face_bbox[2] - face_bbox[0]) ** 2 + (face_bbox[3] - face_bbox[1]) ** 2
    )
    threshold_distances = [threshold * diagonal_length for threshold in thresholds]

    # Number of keypoints that are correctly predicted within each threshold distance
    num_correct = [
        np.sum(distances[visible] <= threshold) for threshold in threshold_distances
    ]

    # Compute the PCK scores for each threshold value
    pck_scores = [num / np.sum(visible) for num in num_correct]

    if len(pck_scores) == 1:
        return pck_scores[0]
    else:
        return pck_scores


def best_oks_scores_for_gt_keypoints(
    pred_keypoints: List[np.ndarray],
    gt_keypoints: List[np.ndarray],
    gt_persona_segment_areas: List[int],
    kpt_oks_sigmas: np.ndarray,
) -> list[float]:
    """For every ground truth keypoints set, returns the highest IoU(OKS) with a predicted set of keypoints."""
    best_iou_scores = []

    for gt, gt_persona_segment_area in zip(gt_keypoints, gt_persona_segment_areas):
        best_iou = None
        for pred in pred_keypoints:
            iou = object_keypoint_similarity(
                dt=pred,
                gt=gt,
                gt_persona_segment_area=gt_persona_segment_area,
                kpt_oks_sigmas=kpt_oks_sigmas,
            )
            best_iou = max(best_iou, iou) if best_iou is not None else iou
        best_iou_scores.append(best_iou)

    return best_iou_scores


def object_keypoint_similarity(
    dt: np.ndarray,
    gt: np.ndarray,
    gt_persona_segment_area: int,
    kpt_oks_sigmas: np.ndarray,
):
    """
    Adjust from pycocotools:
        https://github.com/cocodataset/cocoapi/blob/8c9bcc3cf640524c4c20a9c40e89cb6a2f2fa0e9/PythonAPI/pycocotools/cocoeval.py#L192-L233
    Compute the Object Keypoint Similarity (OKS) given the predicted and
    ground-truth keypoints for a single image and a list of thresholds.
    OKS plays the same role in pose estimation as the IoU in detection/pasring tasks.

    Args:
        dt (list of np.ndarray): A NumPy array of shape (num_keypoints, 2)
            containing the predicted keypoints.
        gt (list of np.ndarray): A NumPy array of shape (num_keypoints, 3)
            containing the ground-truth keypoints and visibility.
        gt_persona_segment_area (int): the pixels this subject takes (not the bbox but segment).
        kpt_oks_sigmas (np.ndarray): Per-keypoint standard deviation, used to scale
            the distance of different keypoints: some keypoints has higher varaince
            of annotations than others, like shoulders have high variance than eyes.

    Returns:
        pck_scores (list of floats or float): A list of PCK scores for each
            threshold value in `thresholds`.
    """
    sigmas = kpt_oks_sigmas

    vars = (sigmas * 2) ** 2

    # compute oks between each detection and ground truth object
    g = np.array(gt)
    xg = np.array([kpt[0] for kpt in g])
    yg = np.array([kpt[1] for kpt in g])
    vg = np.array([kpt[2] for kpt in g])
    k1 = np.count_nonzero(vg > 0)

    # compute iou for prediction
    d = np.array(dt)
    xd = np.array([kpt[0] for kpt in d])
    yd = np.array([kpt[1] for kpt in d])
    if k1 > 0:
        # measure the per-keypoint distance if keypoints visible
        dx = xd - xg
        dy = yd - yg

    e = (dx**2 + dy**2) / vars / (gt_persona_segment_area + np.spacing(1)) / 2
    if k1 > 0:
        e = e[vg > 0]
    iou = np.sum(np.exp(-e)) / e.shape[0]
    return iou


def average_precision(recalls: np.ndarray, precisions: np.ndarray, mode: str = "area"):
    """Calculate average precision (for single or multiple scales).
    Adopted from MMDetection.

    Args:
        recalls (ndarray): shape (num_scales, num_dets) or (num_dets, )
        precisions (ndarray): shape (num_scales, num_dets) or (num_dets, )
        mode (str): 'area' or '11points', 'area' means calculating the area
            under precision-recall curve, '11points' means calculating
            the average precision of recalls at [0, 0.1, ..., 1]

    Returns:
        float or ndarray: calculated average precision
    """
    no_scale = False
    if recalls.ndim == 1:
        no_scale = True
        recalls = recalls[np.newaxis, :]
        precisions = precisions[np.newaxis, :]
    assert recalls.shape == precisions.shape and recalls.ndim == 2
    num_scales = recalls.shape[0]
    ap = np.zeros(num_scales, dtype=np.float32)
    if mode == "area":
        zeros = np.zeros((num_scales, 1), dtype=recalls.dtype)
        ones = np.ones((num_scales, 1), dtype=recalls.dtype)
        mrec = np.hstack((zeros, recalls, ones))
        mpre = np.hstack((zeros, precisions, zeros))
        for i in range(mpre.shape[1] - 1, 0, -1):
            mpre[:, i - 1] = np.maximum(mpre[:, i - 1], mpre[:, i])
        for i in range(num_scales):
            ind = np.where(mrec[i, 1:] != mrec[i, :-1])[0]
            ap[i] = np.sum((mrec[i, ind + 1] - mrec[i, ind]) * mpre[i, ind + 1])
    elif mode == "11points":
        for i in range(num_scales):
            for thr in np.arange(0, 1 + 1e-3, 0.1):
                precs = precisions[i, recalls[i, :] >= thr]
                prec = precs.max() if precs.size > 0 else 0
                ap[i] += prec
            ap /= 11
    else:
        raise ValueError('Unrecognized mode, only "area" and "11points" are supported')
    if no_scale:
        ap = ap[0]
    return ap


def average_precision_per_iouthres(
    ious: np.ndarray,
    iou_thresholds: List[float],
    ap_mode: str = "area",
):
    """
    Compute Average Precision (AP) with the pre-computed ious and given iou_thresholds.

    Args:
        ious (ndarray): shape (1, num_dets) or (num_dets, )
        iou_thresholds (list of floats)
    Returns:
        ap
    """
    ious = np.array([iou if iou is not None else np.nan for iou in ious], dtype=float)

    num_iou_thresholds = len(list(iou_thresholds))
    precisions = np.zeros(num_iou_thresholds, dtype=np.float32)
    recalls = np.zeros(num_iou_thresholds, dtype=np.float32)
    for threshold_idx, iou_threshold in enumerate(iou_thresholds):
        true_positive = np.sum(ious >= iou_threshold)
        false_positive = np.sum(ious < iou_threshold)
        false_negative = np.sum(np.isnan(ious))

        precisions[threshold_idx] = true_positive / (true_positive + false_positive)
        recalls[threshold_idx] = true_positive / (true_positive + false_negative)
    ap = average_precision(recalls=recalls, precisions=precisions, mode=ap_mode)
    print(
        f"IoU thresholds: {iou_thresholds}, Average Precision={ap} (mode={ap_mode!r})"
    )
    return ap
