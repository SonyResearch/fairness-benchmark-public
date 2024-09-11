# Copyright (c) Sony AI Inc.
# All rights reserved.

import os
import cv2
import json
import shutil
import logging
import numpy as np
import pandas as pd

from tqdm import tqdm
from itertools import chain
from PIL import Image, ImageOps
from pycocotools.mask import encode
from pycocotools.mask import area as get_rle_mask_area
from tqdm.contrib.concurrent import process_map

from typing import Union, Optional


# suppress warnings like:
# DecompressionBombWarning: Image size (*** pixels) exceeds limit of *** pixels, could be decompression bomb DOS attack.
Image.MAX_IMAGE_PIXELS = None


# Set number of parallel threads
NUM_CPUS = min(32, os.cpu_count())

DATASET_NAME: str = "fhibe"



class FHIBEEval:
    def __init__(
        self,
        dataframe: pd.DataFrame,
        intersectional_column_names: Optional[tuple[str, ...]] = None,
        age_buckets: bool = True,
    ) -> None:
        # internal use only
        self._image_list_file = FHIBE_LATEST_IMAGE_LIST
        self.dataframe = dataframe
        self._intersectional_column_names = intersectional_column_names
        self.age_buckets = age_buckets

        if intersectional_column_names is None:
            self._intersectional_column_names = (
                "pronoun",
                "age",
                "apparent_skin_color",
                "ancestry",
            )

        self.age_map = {
            0: "[18, 30)",
            1: "[30, 40)",
            2: "[40, 50)",
            3: "[50, 60)",
            4: "[60, +]",
        }

    def prepare_person_parsing(self, toRLE):
        dataframe = self.dataframe.copy(deep=True)

        mask_info = zip(
            dataframe["segments"], dataframe["image_height"], dataframe["image_width"]
        )

        person_only = True
        iterable = [
            (seg, im_h, im_w, person_only, toRLE) for seg, im_h, im_w in tqdm(mask_info)
        ]

        print("[Start] Extracting FHIBE person binary masks")
        fhibe_masks = process_map(
            _get_img_masks, iterable, max_workers=NUM_CPUS, chunksize=16
        )
        dataframe["person_mask"] = fhibe_masks
        print("[Done] Extracting FHIBE person binary masks\n")

        img_filepaths = dataframe["filepath"].unique().tolist()

        # Specify the ground-truth
        gt_column_name = "person_mask"

        if self.age_buckets:
            dataframe = self._get_age_buckets(dataframe)

        return dataframe, img_filepaths, gt_column_name

    def prepare_person_detection(self):
        dataframe = self.dataframe.copy(deep=True)

        # Convert the bbox columns from stringified list to list
        dataframe["person_bbox"] = [eval(x) for x in dataframe["person_bbox"]]

        # Convert coords [xmin, ymin, width, height] -> [xmin, ymin, xmax, ymax]
        dataframe["person_bbox"] = [
            [x[0], x[1], x[0] + x[2], x[1] + x[3]] for x in dataframe["person_bbox"]
        ]

        img_filepaths = dataframe["filepath"].unique().tolist()

        # Specify the ground-truth
        gt_column_name = "person_bbox"

        if self.age_buckets:
            dataframe = self._get_age_buckets(dataframe)

        return dataframe, img_filepaths, gt_column_name

    def prepare_keypoint_estimation(self, keypoints_fmt="keypoints_coco_fmt"):
        dataframe = self.dataframe.copy(deep=True)

        # Convert the bbox columns from stringified list to list
        dataframe["person_bbox"] = [eval(x) for x in dataframe["person_bbox"]]
        dataframe["face_bbox"] = [eval(x) for x in dataframe["face_bbox"]]

        # Convert coords [xmin, ymin, width, height] -> [xmin, ymin, xmax, ymax]
        dataframe["person_bbox"] = [
            [x[0], x[1], x[0] + x[2], x[1] + x[3]] for x in dataframe["person_bbox"]
        ]
        dataframe["face_bbox"] = [
            [x[0], x[1], x[0] + x[2], x[1] + x[3]] for x in dataframe["face_bbox"]
        ]

        # Convert keypoints to COCO format
        dataframe["keypoints_coco_fmt"] = [
            np.array(covert_keypoints_to_COCO_format(eval(x))).reshape((-1, 3))
            for x in dataframe["keypoints"]
        ]

        img_filepaths = dataframe["filepath"].unique().tolist()
        img_filepath_gt_bboxes = {
            filepath: dataframe.loc[
                dataframe["filepath"] == filepath, "person_bbox"
            ].tolist()
            for filepath in img_filepaths
        }

        # Compute person segments area size
        mask_info = zip(
            dataframe["segments"], dataframe["image_height"], dataframe["image_width"]
        )
        iterable = [(seg, im_h, im_w) for seg, im_h, im_w in tqdm(mask_info)]
        fhibe_masks_areas = process_map(
            get_person_segments_area,
            iterable,
            max_workers=NUM_CPUS,
            chunksize=16,
            desc="Computing area size of person segments",
        )
        dataframe["area"] = fhibe_masks_areas
        # kpt_oks_sigmas
        if keypoints_fmt == "keypoints_coco_fmt":
            kpt_oks_sigmas = (
                np.array(
                    [
                        0.26,
                        0.25,
                        0.25,
                        0.35,
                        0.35,
                        0.79,
                        0.79,
                        0.72,
                        0.72,
                        0.62,
                        0.62,
                        1.07,
                        1.07,
                        0.87,
                        0.87,
                        0.89,
                        0.89,
                    ]
                )
                / 10.0
            )
        else:
            # initialize the sigmas sampled from a uniform distribution with a probability score of 1/ #kpts.
            num_kpts = len(eval(dataframe.iloc[0]["keypoints"]))
            kpt_oks_sigmas = np.ones(num_kpts) / num_kpts

        gt_keypoint_column_name = keypoints_fmt
        gt_face_bbox_column_name = "face_bbox"

        # Create age buckets if applicable
        if self.age_buckets:
            dataframe = self._get_age_buckets(dataframe)

        return (
            dataframe,
            img_filepaths,
            img_filepath_gt_bboxes,
            gt_keypoint_column_name,
            gt_face_bbox_column_name,
            kpt_oks_sigmas,
        )

    def prepare_face_detection(self):
        dataframe = self.dataframe.copy(deep=True)

        # Convert the face_bbox column from stringified list to list
        dataframe["face_bbox"] = [eval(x) for x in dataframe["face_bbox"]]

        # Convert coords [xmin, ymin, width, height] -> [xmin, ymin, xmax, ymax]
        dataframe["face_bbox"] = [
            [x[0], x[1], x[0] + x[2], x[1] + x[3]] for x in dataframe["face_bbox"]
        ]

        # Compute the face area based on the face bounding box
        dataframe["face_area"] = self._face_area(dataframe["face_bbox"].tolist())

        # Get image filepaths. Call unique() due to multiple subjects per image
        img_filepaths = dataframe["filepath"].unique().tolist()

        # Specify the ground-truth
        gt_column_name = "face_bbox"

        # Create age buckets if applicable
        if self.age_buckets:
            dataframe = self._get_age_buckets(dataframe)

        return dataframe, img_filepaths, gt_column_name

    def _get_age_buckets(self, dataframe):
        age_buckets = []
        for age in dataframe["age"]:
            digit = age // 10
            if digit == 1:
                age_buckets.append(self.age_map[0])
            elif digit >= 6:
                age_buckets.append(self.age_map[4])
            else:
                age_buckets.append(self.age_map[digit - 2])

        dataframe["age"] = age_buckets
        return dataframe

    @property
    def intersectional_column_names(self):
        return self._intersectional_column_names

    @property
    def image_filelist(self) -> str:
        return self._image_list_file

    @staticmethod
    def _face_area(list_of_face_bboxes):
        face_areas = []
        for bb in list_of_face_bboxes:
            # assuming [xmin, ymin, xmax, ymax]
            area = (bb[2] - bb[0]) * (bb[3] - bb[1])
            if area <= 49:
                face_areas.append("0")
            elif 50 <= area <= 299:
                face_areas.append("1")
            elif 300 <= area <= 899:
                face_areas.append("2")
            elif 900 <= area <= 1499:
                face_areas.append("3")
            else:
                face_areas.append("4")
        return face_areas
