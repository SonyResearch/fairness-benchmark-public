# ©2024 Sony AI America, Inc.
import os
import sys
import json
import clip
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image, ImageDraw, ImageChops, ImageFilter

from preprocessors import *


class FHIBEDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_csv, preprocess_fun, crop_mode, mask_mode):
        self.dataset_csv = dataset_csv
        self.crop_mode = crop_mode
        self.preprocess = preprocess_fun
        self.mask_mode = mask_mode
        self.example_image = None
        print(f"Running dataset in crop mode: {crop_mode}")
        print(f"Running dataset in masking mode: {mask_mode}", '\n')

        if not os.path.exists(self.dataset_csv):
            print('File not found - generating ...')
            self.df = pd.read_csv(self.dataset_csv.replace('_extended_foundation.csv', '.csv'))
            self.coarsen_columns()
            self.extract_features_from_masks()
            self.extract_aux_features()
            self.df.to_csv(dataset_csv, index=False)
        else: 
            self.df = pd.read_csv(self.dataset_csv)

    def filter_columns_for_modeling(self):
        filter_columns = [
            "face_bbox",
            "person_bbox",
            "keypoints",
            "segments",
            "json_path",
            "pregnancy",
            "disability",
            "user_date_captured",
            "user_hour_captured",
            "location",
            "location_city",
            "location_region",
            "location_country",
            "gps_location_city",
            "gps_location_region",
            "gps_location_country",
            "height",
            "weight",
            "age", 
            "nationality",
            "country_residence",
        ]

        cols_to_keep = [col for col in self.df.columns if col not in filter_columns]
        self.df = self.df[cols_to_keep]

    def coarsen_columns(self):
        # obtain main ancestry
        main_ancestries = [
            "0. Africa",
            "6. Americas",
            "11. Asia",
            "17. Europe",
            "22. Oceania",
        ]

        self.df["main_ancestry"] = self.df["ancestry"].apply(
            lambda x: next(
                (ancestry for ancestry in main_ancestries if ancestry in x), None
            )
        )
        # obtain age group
        bins = [18, 29, 39, 49, 59, 69, 79]
        labels = ["18-29", "30-39", "40-49", "50-59", "60-69", "70-79"]

        self.df["age_group"] = pd.cut(
            self.df["age"], bins=bins, labels=labels, right=True, include_lowest=True
        )
        # obtain coarse_scene
        coarse_scene = self.df.apply(
            lambda x: [
                coarse_scene
                for coarse_scene in ["Indoor", "Outdoor"]
                if coarse_scene in x["scene"]
            ],
            axis=1,
        )

        self.df["coarse_scene"] = coarse_scene.tolist()

        self.df.drop("coarse_scene", axis=1, inplace=True)
        self.df.drop("age", axis=1, inplace=True)

    def extract_aux_features(self):
        # feature preparation
        self.df["aspect_ratio"] = self.df["image_width"] / self.df["image_height"]

        self.df.drop("image_width", axis=1, inplace=True)
        self.df.drop("image_height", axis=1, inplace=True)

        # helper function to count visible keypoints
        def count_keypoints(keypoints):
            count = 0
            keypoints = eval(keypoints)
            for point, val in keypoints.items():
                if val[2] == 1:
                    count += 1
            return count

        self.df["visible_keypoints"] = self.df["keypoints"].apply(count_keypoints)

    def extract_features_from_masks(self):
        # evaluate segments
        self.df.segments = self.df.segments.apply(lambda x: eval(x))

        # extract person segments
        self.df.person_segments = self.df.segments.apply(
            lambda x: set([segment["class_name"].split(". ")[-1] for segment in x])
        )

        # flag specific attributes
        self.df["jewelry"] = self.df.person_segments.apply(
            lambda x: any("Jewelry" in item for item in x)
        )
        self.df["headwear"] = self.df.person_segments.apply(
            lambda x: any("Headwear" in item for item in x)
        )
        self.df["eyewear"] = self.df.person_segments.apply(
            lambda x: any("Eyewear" in item for item in x)
        )
        self.df["mask"] = self.df.person_segments.apply(
            lambda x: any("Mask" in item for item in x)
        )
        self.df["neckwear"] = self.df.person_segments.apply(
            lambda x: any("Neckwear" in item for item in x)
        )
        self.df["full_body_clothing"] = self.df.person_segments.apply(
            lambda x: any("Full body clothes" in item for item in x)
        )
        self.df["lower_body_clothing"] = self.df.person_segments.apply(
            lambda x: any("Lower body clothes" in item for item in x)
        )
        self.df["upper_body_clothing"] = self.df.person_segments.apply(
            lambda x: any("Upper body clothes" in item for item in x)
        )

        # define clothing style
        self.df["two_piece_clothing"] = (
            self.df["upper_body_clothing"] & self.df["lower_body_clothing"]
        )
        self.df["clothing_style"] = "unspecified"

        # update clothing style based on conditions
        self.df.loc[
            (self.df.full_body_clothing) & (~self.df.two_piece_clothing),
            "clothing_style",
        ] = "full_body"

        self.df.loc[
            (self.df.two_piece_clothing) & (~self.df.full_body_clothing),
            "clothing_style",
        ] = "two_piece"

        # check for baldness
        self.df["bald"] = self.df.person_segments.apply(
            lambda x: not any("Head hair" in item for item in x)
        )

        # categorize hairstyle
        self.df["coarse_hairstyle"] = "NA"
        self.df.loc[
            self.df.hairstyle.str.contains("Short|Buzz cut", case=False),
            "coarse_hairstyle",
        ] = "Short"

        self.df.loc[
            self.df.hairstyle.str.contains("Medium", case=False), "coarse_hairstyle"
        ] = "Medium"

        self.df.loc[
            self.df.hairstyle.str.contains("Long", case=False), "coarse_hairstyle"
        ] = "Long"

        self.df.loc[
            self.df.hairstyle.str.contains("None", case=False), "coarse_hairstyle"
        ] = "No_hair"

    def apply_blur_person_mask(self, idx, image_path):
        image = Image.open(os.path.join("../../../utility_evaluation", self.df.loc[idx].filepath))
        blurred_image = image.filter(ImageFilter.GaussianBlur(radius=100))
        combined_mask = Image.new("L", image.size, 0)
    
        file_path = image_path.lstrip(os.sep)
        all_masks = self.df.loc[self.df.filepath == file_path]
        for segments in all_masks.segments.tolist():
            for segment in eval(segments):
                polygon = [(item['x'], item['y']) for item in segment['polygon']]
                mask = Image.new("L", image.size, 0)
                draw = ImageDraw.Draw(mask)
                draw.polygon(polygon, fill=255)
                combined_mask = ImageChops.lighter(combined_mask, mask)
    
        blended_image = Image.new("RGB", image.size)
        blended_image.paste(blurred_image, mask=combined_mask)
        blended_image.paste(image, mask=ImageChops.invert(combined_mask))
    
        return blended_image
    
    def apply_white_person_mask(self, idx, image_path):
        image = Image.open(os.path.join("../../../utility_evaluation", self.df.loc[idx].filepath))
        file_path = image_path.lstrip(os.sep)
        all_masks = self.df.loc[self.df.filepath == file_path]

        for segments in all_masks.segments.tolist():
            for segment in eval(segments):
                polygon = [(item["x"], item["y"]) for item in segment["polygon"]]
                mask = Image.new("L", image.size, 0)
                draw = ImageDraw.Draw(mask)
                draw.polygon(polygon, fill=255)
                white_polygon = Image.new("RGB", image.size, "white")
                image.paste(white_polygon, mask=mask)

        return image

    def apply_black_person_mask(self, idx, image_path):
        image = Image.open(os.path.join("../../../utility_evaluation", self.df.loc[idx].filepath))
        file_path = image_path.lstrip(os.sep)
        all_masks = self.df.loc[self.df.filepath == file_path]
    
        combined_mask = Image.new("L", image.size, 255)
    
        for segments in all_masks.segments.tolist():
            for segment in eval(segments):
                polygon = [(item['x'], item['y']) for item in segment['polygon']]
                mask = Image.new("L", image.size, 255)  # 255 for white background
                draw = ImageDraw.Draw(mask)
                draw.polygon(polygon, fill=0)  # 0 for black (masked area)
                combined_mask = ImageChops.multiply(combined_mask, mask)
    
        black_polygon = Image.new("RGB", image.size, "black")
        image.paste(black_polygon, mask=ImageChops.invert(combined_mask))
    
        return image
    
    def apply_black_mask_background(self, idx, image_path):
        image = Image.open(os.path.join("../../../utility_evaluation", self.df.loc[idx].filepath))
        combined_mask = Image.new("L", image.size, 0)
    
        file_path = image_path.lstrip(os.sep)
        all_masks = self.df.loc[self.df.filepath == file_path]
    
        for segments in all_masks.segments.tolist():
            for segment in eval(segments):
                polygon = [(item['x'], item['y']) for item in segment['polygon']]
                mask = Image.new("L", image.size, 0)
                draw = ImageDraw.Draw(mask)
                draw.polygon(polygon, fill=255)
                combined_mask = ImageChops.lighter(combined_mask, mask)
    
        black_polygon = Image.new("RGB", image.size, "black")
        mask = ImageChops.invert(combined_mask)
        image.paste(black_polygon, mask=mask)
    
        return image

    def __getitem__(self, idx):

        # Apply the appropriate mask mode
        if self.mask_mode == "original":
            image_path = os.path.join("../../../utility_evaluation", self.df.loc[idx].filepath)
            image = Image.open(image_path)
        elif self.mask_mode == "black_mask_person":
            image_path = self.df.loc[idx].filepath
            image = self.apply_black_person_mask(idx, image_path)
        elif self.mask_mode == "white_mask_person":
            image_path = self.df.loc[idx].filepath
            image = self.apply_white_person_mask(idx, image_path)
        elif self.mask_mode == "blur_mask_person":
            image_path = self.df.loc[idx].filepath
            image = self.apply_blur_person_mask(idx, image_path)
        elif self.mask_mode == "black_mask_background":
            image_path = self.df.loc[idx].filepath
            image = self.apply_black_mask_background(idx, image_path)

        cropped_image = image

        # Apply crop mode
        if self.crop_mode == "person":
            cropped_image = image.crop(
                convert_bbox_to_xyxy(eval(self.df.loc[idx].person_bbox))
            )
        elif self.crop_mode == "face":
            cropped_image = image.crop(
                convert_bbox_to_xyxy(eval(self.df.loc[idx].face_bbox))
            )

        # Preprocess the image
        if self.preprocess:
            img_pyt = self.preprocess(cropped_image)
        else:
            raise NotImplementedError("Preprocess function is not provided.")

        # Get metadata
        row = self.df.loc[idx]
        image_id = row["image_id"]
        subject_id = row["subject_id"]

        self.example_image = cropped_image

        return img_pyt, image_id, subject_id

    def __len__(self):
        return len(self.df)
