# ©2024 Sony AI America, Inc.
# All rights reserved.

import os
import torch
import pandas as pd
from PIL import Image, ImageDraw, ImageChops, ImageFilter
from preprocessors import convert_bbox_to_xyxy


class FHIBEDataset(torch.utils.data.Dataset):
    def __init__(
        self, datadir, dataset_csv, selected_csv, preprocess_fun, crop_mode=None
    ):
        self.datadir = datadir
        self.dataset_csv = dataset_csv
        self.selected_csv = selected_csv
        self.crop_mode = crop_mode
        if self.crop_mode:
            print(f"Running dataset in crop mode: {crop_mode}")
        df = pd.read_csv(self.dataset_csv)
        p1_df = pd.read_csv(self.selected_csv)
        p1_df.rename(columns={"uid": "image_id"}, inplace=True)
        df = df.merge(p1_df, on=["image_id", "subject_id"], suffixes=("", "_y"))
        df.drop(df.filter(regex="_y$").columns, axis=1, inplace=True)
        self.df = df
        self.preprocess = preprocess_fun

    def __getitem__(self, idx):
        image_path = os.path.join("/", self.df.loc[idx].filepath)
        original_image = Image.open(image_path)
        cropped_image = original_image
        if self.crop_mode == "person":
            cropped_image = original_image.crop(
                convert_bbox_to_xyxy(eval(self.df.iloc[idx].person_bbox))
            )
        elif self.crop_mode == "face":
            cropped_image = original_image.crop(
                convert_bbox_to_xyxy(eval(self.df.iloc[idx].face_bbox))
            )
        img_pyt = self.preprocess(cropped_image)
        image_id = self.df.iloc[idx]["image_id"]
        subject_id = self.df.iloc[idx]["subject_id"]
        return img_pyt, image_id, subject_id, idx

    def __len__(self):
        return len(self.df)
