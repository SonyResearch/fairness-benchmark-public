# ©2024 Sony AI America, Inc.
# All rights reserved.

import os
import json
from multiprocessing import cpu_count
import concurrent.futures
from tqdm import tqdm

import dlib

# needed for type annotations as these are not exposed
# site-packages/dlib/__init__.py
import _dlib_pybind11 as dlib_types

from typing import Any


def dlib_model() -> dlib_types.fhog_object_detector:
    """Creates an instance of DLIB face detection model.

    Returns:
        An instance of the DLIB face detection model.
    """
    return dlib.get_frontal_face_detector()


def dlib_rectangle_to_tuple(rect: dlib_types.rectangle) -> list[int]:
    """Converts a dlib rectangle object to a tuple of left, top, right, and
    bottom coordinates.

    Args:
        rect (dlib.rectangle): The dlib rectangle object to convert.


    Returns:
        List[int]: A list representing the left, top, right, and bottom coordinates of
            the rectangle.
    """
    left = rect.left()
    top = rect.top()
    right = rect.right()
    bottom = rect.bottom()
    return [left, top, right, bottom]


class ImageProcessor:
    def __init__(self):
        self.model = dlib_model()

    def process_image(self, filepath: str):
        try:
            img = dlib.load_rgb_image(filepath)
        except RuntimeError:
            return filepath, None, None

        img_dets, img_scores, _ = self.model.run(img, 1)
        if len(img_dets) > 0:
            img_dets = [dlib_rectangle_to_tuple(img_det) for img_det in img_dets]
        else:
            img_dets, img_scores = None, None
        return filepath, img_dets, img_scores


def run_dlib_parallel(
    save_json_filepath: str, img_filepaths: list[str], num_workers: int = 99
) -> dict[str, Any]:
    """This function runs dlib in parallel over a list of images.

    Args:
        save_json_filepath (str): Save path for storing the results of the dlib
            detector.
        img_filepaths (List[str]): List of image filepaths.
        num_workers (int): Number of workers to use.
    """
    save_path, json_basename = os.path.split(save_json_filepath)
    if not json_basename.endswith(".json"):
        raise ValueError("`save_json_filepath` must have a .json extension.")
    os.makedirs(save_path, exist_ok=True)

    max_workers = min(num_workers, cpu_count() - 1)
    results = {}

    image_processor = ImageProcessor()
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for img_filepath in img_filepaths:
            future = executor.submit(image_processor.process_image, img_filepath)
            futures.append(future)

        with tqdm(
            total=len(img_filepaths), desc="Face Detection - Run dlib on images"
        ) as pbar:
            for future in concurrent.futures.as_completed(futures):
                img_filepath, dets, scores = future.result()

                results[img_filepath] = {"detections": dets, "scores": scores}
                pbar.update(1)

    with open(save_json_filepath, "w") as json_file:
        json.dump(results, json_file)

    return results
