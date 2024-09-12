# ©2024 Sony AI America, Inc.
# All rights reserved.
import os

import numpy as np
from PIL import Image, ImageOps
import torch
import torchvision.transforms as transforms
import json
import requests
import hashlib
import glob
import html
import re
import io
import uuid
import boto3
import pandas as pd
import logging
from funcy import log_durations

from typing import Any, Optional


@log_durations(logging.info)
def read_json_file(filepath: str) -> dict[Any, Any]:
    """Read data from a JSON file.

    Args:
        filepath (str): The path to the JSON file.

    Returns:
        Dict[Any, Any]: The data loaded from the JSON file.
    """
    with open(filepath, "r") as json_file:
        data = json.load(json_file)
    return data


@log_durations(logging.info)
def save_json_file(
    filepath: str, data: dict[Any, Any], indent: Optional[int | str | None] = None
) -> None:
    """Save data to a JSON file.

    Args:
        filepath (str): The path to the JSON file.
        data (Dict[Any, Any]): The data to be saved.

    Returns:
        None
    """
    with open(filepath, "w") as json_file:
        json.dump(data, json_file, indent=indent)


@log_durations(logging.info)
def save_df_to_csv(df: pd.DataFrame, path: str, index: bool):
    df.to_csv(path, index=index)


@log_durations(logging.info)
def save_df_to_latex(df: pd.DataFrame, path: str, index: bool):
    latex_code = df.to_latex(index=index)
    # Write the LaTeX code to a .tex file
    with open(path, "w") as file:
        file.write(latex_code)


def open_image_with_pil(
    image_path: str, exif_transpose: bool = True, grayscale: bool = False
) -> Optional[Image.Image]:
    """
    Opens an image file using the PIL library and optionally applies EXIF orientation
    correction.

    Args:
        image_path (str): A string representing the path to the image file.
        exif_transpose (bool): A boolean indicating whether to apply EXIF orientation
            correction. Default is True.
        grayscale (bool): A boolean indicating whether to convert the image to
            grayscale. Default is False, which converts the image to RGB.

    Returns:
        Optional[Image.Image]: An Image object with three channels (RGB) if grayscale
            is set to False or one channel (L) if grayscale is set to True. Returns
            None if the image file cannot be opened.
    """
    try:
        pil_image = Image.open(image_path)
        converted_pil_image = pil_image.convert("RGB" if not grayscale else "L")
    except IOError:
        print(ValueError(f"Failed to open image file {image_path}"))
        return None
    return (
        ImageOps.exif_transpose(converted_pil_image)
        if exif_transpose
        else converted_pil_image
    )


def pil_to_np(pil_image: Image.Image) -> np.ndarray:
    """
    Convert a PIL image to a NumPy array.

    Args:
        pil_image (Image.Image): A PIL image object.

    Returns:
        np.ndarray: A NumPy array of the PIL image object.

    Raises:
        TypeError: If the input is not a PIL image.
    """
    if not isinstance(pil_image, Image.Image):
        raise TypeError("Input must be a PIL Image object")
    np_array = np.array(pil_image)

    return np_array


def pil_to_tensor(pil_image: Image.Image) -> torch.Tensor:
    """
    Convert a PIL image to a PyTorch Tensor.

    Args:
        pil_image (PIL.Image): A PIL image object.

    Returns:
        torch.Tensor: A PyTorch Tensor  of the PIL image object.

    Raises:
        TypeError: If the input is not a PIL image.
    """
    if not isinstance(pil_image, Image.Image):
        raise TypeError("Input must be a PIL Image object")

    transform = transforms.Compose([transforms.ToTensor()])

    tensor = transform(pil_image)
    return tensor


def check_uint8_dtype(np_array_1: np.ndarray, np_array_2: np.ndarray) -> None:
    """
    Checks that both NumPy arrays are of uint8 data type.

    Args:
        np_array_1 (np.ndarray): A NumPy array representing the first image.
        np_array_2 (np.ndarray): A NumPy array representing the second image.

    Raises:
        ValueError: If either NumPy array is not of uint8 data type.
    """
    if np_array_1.dtype != "uint8" or np_array_2.dtype != "uint8":
        raise ValueError("Both NumPy arrays must be of uint8 data type.")


def check_np_shapes_match(np_array_1: np.ndarray, np_array_2: np.ndarray) -> None:
    """
    Check that the shapes of two NumPy arrays match.

    Args:
        np_array_1 (np.ndarray): The first NumPy array.
        np_array_2 (np.ndarray): The second NumPy array.

    Raises:
        ValueError: If the two arrays do not have the same shape.
    """
    if np_array_1.shape != np_array_2.shape:
        raise ValueError("Both NumPy arrays must have the same shape.")


def check_torch_shapes_match(
    torch_tensor_1: torch.Tensor, torch_tensor_2: torch.Tensor
) -> None:
    """
    Check that the shapes of two PyTorch tensors match.

    Args:
        torch_tensor_1 (torch.Tensor): The first PyTorch tensor.
        torch_tensor_2 (torch.Tensor): The second PyTorch tensor.

    Raises:
        ValueError: If the two tensors do not have the same shape.
    """
    if torch_tensor_1.shape != torch_tensor_2.shape:
        raise ValueError("Both PyTorch tensors must have the same shape.")


def check_list_lengths(list_1: list[Any], list_2: list[Any]) -> None:
    """
    Raises a ValueError if the length of list_1 and list_2 are different.

    Args:
        list_1 (list): First list to compare.
        list_2 (list): Second list to compare.
    """
    if len(list_1) != len(list_2):
        raise ValueError(
            f"Length of list_1 ({len(list_1)}) and list_2 ({len(list_2)}) are "
            f"different."
        )


def create_folders(filepath: str) -> None:
    """Create folders for the given file path if they don't exist.

    Args:
        filepath (str): The path of the file.

    Returns:
        None
    """
    file_dir = os.path.dirname(filepath)
    if not os.path.exists(file_dir):
        os.makedirs(file_dir, exist_ok=True)


def is_url(obj: Any) -> bool:
    """Determine whether the given object is a valid URL string."""
    if not isinstance(obj, str) or "://" not in obj:
        return False
    try:
        res = requests.compat.urlparse(obj)
        if not res.scheme or not res.netloc or "." not in res.netloc:
            return False
        res = requests.compat.urlparse(requests.compat.urljoin(obj, "/"))
        if not res.scheme or not res.netloc or "." not in res.netloc:
            return False
    except Exception as e:
        print(f"Exception: {e}")
        return False
    return True


def open_url(
    url: str,
    cache_dir: str = None,
    num_attempts: int = 10,
    verbose: bool = True,
    return_path: bool = False,
) -> Any:
    """Download the given URL and return a binary-mode file object to access the data.

    Borrowed from https://github.com/adamian98/pulse/blob/master/drive.py

    """
    script_directory = os.getcwd()

    cache_dir = os.path.abspath(cache_dir)
    cache_dir = script_directory + cache_dir

    assert is_url(url)
    assert num_attempts >= 1

    # Lookup from cache.
    url_md5 = hashlib.md5(url.encode("utf-8")).hexdigest()
    if cache_dir is not None:
        cache_files = glob.glob(os.path.join(cache_dir, url_md5 + "_*"))
        if len(cache_files) == 1:
            if return_path:
                return cache_files[0]
            else:
                return open(cache_files[0], "rb")

    # Download.
    url_name = None
    url_data = None
    with requests.Session() as session:
        if verbose:
            print("Downloading %s ..." % url, end="", flush=True)
        for attempts_left in reversed(range(num_attempts)):
            try:
                with session.get(url) as res:
                    res.raise_for_status()
                    if len(res.content) == 0:
                        raise IOError("No data received")

                    if len(res.content) < 8192:
                        content_str = res.content.decode("utf-8")
                        if "download_warning" in res.headers.get("Set-Cookie", ""):
                            links = [
                                html.unescape(link)
                                for link in content_str.split('"')
                                if "export=download" in link
                            ]
                            if len(links) == 1:
                                url = requests.compat.urljoin(url, links[0])
                                raise IOError("Google Drive virus checker nag")
                        if "Google Drive - Quota exceeded" in content_str:
                            raise IOError("Google Drive quota exceeded")

                    match = re.search(
                        r'filename="([^"]*)"',
                        res.headers.get("Content-Disposition", ""),
                    )
                    url_name = match[1] if match else url
                    url_data = res.content
                    if verbose:
                        print("done")
                    break
            except Exception as e:
                if not attempts_left:
                    if verbose:
                        print(f"failed {e}")
                    raise
                if verbose:
                    print(".", end="", flush=True)

    # Save to cache.
    if cache_dir is not None:
        safe_name = re.sub(r"[^0-9a-zA-Z-._]", "_", url_name)
        cache_file = os.path.join(cache_dir, url_md5 + "_" + safe_name)
        temp_file = os.path.join(
            cache_dir, "tmp_" + uuid.uuid4().hex + "_" + url_md5 + "_" + safe_name
        )
        print(cache_dir)

        with open(temp_file, "wb") as f:
            f.write(url_data)
        os.replace(temp_file, cache_file)  # atomic
        if return_path:
            return cache_file

    # Return data as file object.
    return io.BytesIO(url_data)


def get_project_root() -> str:
    utility_path = __file__
    while "/utility_evaluation" in utility_path:
        utility_path = os.path.dirname(utility_path)

    return utility_path


def convert_bbox_LTWH_to_LTRB(bbox: Optional[list[int]]) -> Optional[list[int]]:
    """
    Converts a bounding box from [left, top, width, height] to [left, top, right, bottom].
    Assumes valid input.

    Returns:
        The converted bounding box in the format [left, top, right, bottom].
        Returns None if the input bounding box is None.
    """
    if bbox is None:
        return None
    left, top, width, height = bbox
    return [left, top, left + width, top + height]


def save_results_and_detailed_results(
    annotations_dataframe: pd.DataFrame,
    gt_iou_scores: np.array,
    results_path: str,
    detailed_results_path: str,
) -> dict[str, Any]:
    results: dict[str, Any] = dict()
    detailed_results: dict[str, list] = {}
    # This can happen when running mini experiments.
    if len(annotations_dataframe) == 0:
        logging.warning("Length of annotations DF is 0")

    for iou_threshold in np.arange(0.5, 1, 0.05):
        threshold_key = f"{iou_threshold:.2f}"
        results[threshold_key] = {
            int(k): int(v >= iou_threshold)
            for k, v in zip(annotations_dataframe.index.tolist(), gt_iou_scores)
        }

        detailed_results[threshold_key] = {
            "summary": "0.0",
            "individual_results": [],
        }
        correct = 0
        for idx, iou in zip(annotations_dataframe.index.tolist(), gt_iou_scores):
            current_gt = {
                "idx": idx,
                "iou": iou,
                "accept": int(iou >= iou_threshold),
            }
            if iou >= iou_threshold:
                correct += 1
            for key in (
                "image_id",  # fhibe
                "subject_id",  # fhibe and coco
                "filepath",  # all
                "person_id",  # facet
                "filename",  # facet
                "annId",  # coco
                "uid_ori",  # coco
                "ImageID",  # open_images_miap
            ):
                if key in annotations_dataframe.columns:
                    if isinstance(annotations_dataframe.iloc[idx][key], np.int64):
                        current_gt[key] = int(annotations_dataframe.iloc[idx][key])
                    else:
                        current_gt[key] = annotations_dataframe.iloc[idx][key]

            detailed_results[threshold_key]["individual_results"].append(current_gt)

        # N/A can happen if annotations_dataframe is empty (e.g. running mini experiments)
        detailed_results[threshold_key]["summary"] = (
            f"{(float(correct) / len(annotations_dataframe)):.2f}"
            if len(annotations_dataframe) > 0
            else "N/A"
        )

    save_json_file(filepath=results_path, data=results)

    # different file for compatibility with existing code.
    save_json_file(
        filepath=detailed_results_path,
        data=detailed_results,
    )
    return results


def read_csv_from_s3(s3_bucket: str, s3_filepaths_csv: str) -> pd.DataFrame:
    # Read CSV from S3 bucket
    client = boto3.client("s3")
    result = client.get_object(Bucket=s3_bucket, Key=s3_filepaths_csv)
    df = pd.read_csv(io.BytesIO(result["Body"].read()))
    client.close()
    return df
