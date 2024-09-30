# ©2024 Sony AI America, Inc.
# All rights reserved.

import pandas as pd
import re

def eval_custom(x):
    if isinstance(x, str):
        return eval(x)
    elif isinstance(x, list):
        return x


class FHIBEFaceEval:
    def __init__(
        self,
        dataframe: pd.DataFrame,
        dataset_name: str,
        aligned: bool,
        data_dir: str,
        processed_data_dir: str,
        intersectional_column_names: list = None,
        age_buckets: bool = True,
    ) -> None:
        self.dataframe = dataframe
        self.dataset_name = dataset_name
        self._aligned = aligned
        self.data_dir = data_dir
        self.processed_data_dir = processed_data_dir
        self.intersectional_column_names = intersectional_column_names
        self.age_buckets = age_buckets

        if intersectional_column_names is None:
            self.intersectional_column_names = [
                "pronoun",
                "age",
                "apparent_skin_color",
                "ancestry",
            ]

        self.age_map = {
            0: "[18, 30)",
            1: "[30, 40)",
            2: "[40, 50)",
            3: "[50, 60)",
            4: "[60, +]",
        }

    def prepare_face_parsing(self, mask_fmt="CelebA"):
        # mask_fmt = CelebA or FHIBE
        dataframe = self.dataframe.copy(deep=True)

        # This is used to modify predictions that do not have GT labels.
        # For instance, we do not have "ear" labels in FHIBE so everything must be changed into "skin"
        if mask_fmt == "CelebA":
            prediction_change_map = {"l_ear": "skin", "r_ear": "skin"}
        else:
            prediction_change_map = None

        # FHIBE Face (crop & align)
        img_filepaths = dataframe["filepath"].tolist()
        mask_filepaths = dataframe[mask_fmt].tolist()
        mask_filepaths = [
            next(
                (element for element in eval_custom(mask_fp) if "combined" in element),
                None,
            )
            for mask_fp in mask_filepaths
        ]

        # Create age buckets if applicable
        if self.age_buckets:
            dataframe = self._get_age_buckets(dataframe)

        return dataframe, img_filepaths, mask_filepaths, prediction_change_map

    def prepare_face_verification(self, drop_two_subjects=True):
        dataframe = self.dataframe.copy(deep=True)

        if drop_two_subjects:
            dataframe = dataframe.loc[dataframe["multiple_subjects"] == 0]

        dataframe["person"] = dataframe["subject_id"]
        dataframe.reset_index(inplace=True, drop=True)

        # keep subjects with at least 2 appearances
        dataframe.sort_values(by="person", inplace=True)
        dataframe = dataframe[dataframe.groupby("person").person.transform("count") > 1]

        img_filepaths = dataframe["filepath"].tolist()

        # Create age buckets if applicable
        if self.age_buckets:
            dataframe = self._get_age_buckets(dataframe)

        # Specify where aligned images are stored
        pattern = rf"{self.data_dir}/fhibe[^/]*/"
        replacement = f"{self.processed_data_dir}/{self.dataset_name}/"
        
        aligned_filepaths = [
            re.sub(pattern, replacement, original_path)
            for original_path in dataframe["filepath"]
        ]
        dataframe["aligned_filepath"] = aligned_filepaths

        return dataframe, img_filepaths

    def prepare_face_encoding(self):
        dataframe = self.dataframe.copy(deep=True)
        img_filepaths = dataframe["filepath"].tolist()

        # Create age buckets if applicable
        if self.age_buckets:
            dataframe = self._get_age_buckets(dataframe)

        pattern = rf"{self.data_dir}/fhibe[^/]*/"
        replacement = f"{self.processed_data_dir}/{self.dataset_name}/"
        
        # Specify where aligned images are stored
        if not self._aligned:            
            aligned_filepaths = [
                re.sub(pattern, replacement, original_path)
                for original_path in dataframe["filepath"]
            ]
            dataframe["aligned_filepath"] = aligned_filepaths

        encoded_filepaths = [
            re.sub(pattern, replacement, original_path)
            for original_path in dataframe["filepath"]
        ]
        dataframe["encoded_filepath"] = encoded_filepaths

        return dataframe, img_filepaths

    def prepare_face_hallucination(self):
        dataframe = self.dataframe.copy(deep=True)

        img_filepaths = dataframe["filepath"].tolist()

        # Create age buckets if applicable
        if self.age_buckets:
            dataframe = self._get_age_buckets(dataframe)

        # Specify where aligned images are stored
        pattern = rf"{self.data_dir}/fhibe[^/]*/"
        replacement = f"{self.processed_data_dir}/{self.dataset_name}/"
        
        if not self._aligned:
            aligned_filepaths = [
                re.sub(pattern, replacement, original_path)
                for original_path in dataframe["filepath"]
            ]
            dataframe["aligned_filepath"] = aligned_filepaths
        
        super_resolution_filepaths = [
            re.sub(pattern, replacement, original_path)
            for original_path in dataframe["filepath"]
        ]
        dataframe["super_resolution_filepath"] = super_resolution_filepaths
        
        return dataframe, img_filepaths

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

    def _get_intersectional_names(self):
        return self.intersectional_column_names

    @property
    def is_aligned(self):
        return self._aligned