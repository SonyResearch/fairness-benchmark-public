# Copyright (c) Sony AI Inc.
# All rights reserved.

import os
import torch
import pandas as pd
from PIL import Image, ImageDraw, ImageChops, ImageFilter
from preprocessors import convert_bbox_to_xyxy


class FHIBEMaskedDataset(torch.utils.data.Dataset):
    def __init__(self, datadir, dataset_csv, selected_csv, 
                 preprocess_fun, 
                 crop_mode=None, 
                 masked=False):
        
        self.datadir = datadir
        self.dataset_csv = dataset_csv
        self.selected_csv = selected_csv
        self.crop_mode = crop_mode
        if self.crop_mode:
            print(f'Running dataset in crop mode: {crop_mode}')
        df = pd.read_csv(self.dataset_csv)
        p1_df = pd.read_csv(self.selected_csv)
        p1_df.rename(columns={'uid': 'image_id'}, inplace=True)
        df = df.merge(p1_df, on=['image_id', 'subject_id'], suffixes=('', '_y'))
        df.drop(df.filter(regex='_y$').columns, axis=1, inplace=True)
        self.df = df
        self.preprocess = preprocess_fun
        self.masked = masked

    def apply_person_blur(self, idx, image_path):
        image = Image.open(image_path)
        
        blurred_image = image.filter(ImageFilter.GaussianBlur(radius=70))  # Adjust the radius for desired blur level
        combined_mask = Image.new("L", image.size, 0)
        
        for segment in eval(self.df.iloc[idx].segments):
            polygon = [(item['x'], item['y']) for item in segment['polygon']]
            mask = Image.new("L", image.size, 0)  
            draw = ImageDraw.Draw(mask)
            draw.polygon(polygon, fill=255)  
            combined_mask = ImageChops.lighter(combined_mask, mask)
        
        blended_image = Image.new("RGB", image.size)
        blended_image.paste(blurred_image, mask=combined_mask)  # Paste the blurred image where the mask is white
        blended_image.paste(image, mask=ImageChops.invert(combined_mask))  # Paste the original image in the non-masked area
        return blended_image
    
    def apply_person_mask(self, idx, image_path):
        image = Image.open(image_path)
        
        for segment in eval(self.df.iloc[idx].segments):
            polygon = [(item['x'], item['y']) for item in segment['polygon']]        
            mask = Image.new("L", image.size, 0)  
            draw = ImageDraw.Draw(mask)
            draw.polygon(polygon, fill=255)
            white_polygon = Image.new("RGB", image.size, "white")
            image.paste(white_polygon, mask=mask)
        return image

    def apply_background_mask(self, idx, image_path):
        image = Image.open(image_path)
        combined_mask = Image.new("L", image.size, 0)

        for segment in eval(self.df.iloc[idx].segments):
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
        image_path = os.path.join('/', self.df.loc[idx].filepath)
        if not self.masked:
            original_image = Image.open(image_path)
        else:
            original_image = self.apply_person_blur(idx, image_path)

        cropped_image = original_image
        if self.crop_mode == 'person':
            cropped_image = original_image.crop(convert_bbox_to_xyxy(eval(self.df.loc[idx].person_bbox)))
        elif self.crop_mode == 'face':
            cropped_image = original_image.crop(convert_bbox_to_xyxy(eval(self.df.loc[idx].face_bbox)))

        if self.preprocess:
            img_pyt = self.preprocess(cropped_image)
        else: 
            raise NotImplementedError('preprocess function is not provided.')
        image_id = self.df.loc[idx]['image_id'] 
        subject_id = self.df.loc[idx]['subject_id'] 
        return img_pyt, image_id, subject_id

    def __len__(self):
        return len(self.df)


class FHIBEDataset(torch.utils.data.Dataset):
    def __init__(self, datadir, dataset_csv, selected_csv, preprocess_fun, crop_mode=None):
        self.datadir = datadir
        self.dataset_csv = dataset_csv
        self.selected_csv = selected_csv
        self.crop_mode = crop_mode
        if self.crop_mode:
            print(f'Running dataset in crop mode: {crop_mode}')
        df = pd.read_csv(self.dataset_csv)
        p1_df = pd.read_csv(self.selected_csv)
        p1_df.rename(columns={'uid': 'image_id'}, inplace=True)
        df = df.merge(p1_df, on=['image_id', 'subject_id'], suffixes=('', '_y'))
        df.drop(df.filter(regex='_y$').columns, axis=1, inplace=True)
        self.df = df
        self.preprocess = preprocess_fun

    def __getitem__(self, idx):
        image_path = os.path.join('/', self.df.loc[idx].filepath)
        original_image = Image.open(image_path)
        cropped_image = original_image
        if self.crop_mode == 'person':
            cropped_image = original_image.crop(convert_bbox_to_xyxy(eval(self.df.iloc[idx].person_bbox)))
        elif self.crop_mode == 'face':
            cropped_image = original_image.crop(convert_bbox_to_xyxy(eval(self.df.iloc[idx].face_bbox)))
        img_pyt = self.preprocess(cropped_image)
        image_id = self.df.iloc[idx]['image_id'] 
        subject_id = self.df.iloc[idx]['subject_id'] 
        return img_pyt, image_id, subject_id, idx

    def __len__(self):
        return len(self.df)


class FACETDataset(torch.utils.data.Dataset):
    def __init__(self, datadir, dataset_csv, preprocess_fun, crop_mode=None):
        self.datadir = datadir
        self.dataset_csv = dataset_csv
        self.df = pd.read_csv(self.dataset_csv)
        self.preprocess = preprocess_fun
        self.crop_mode = crop_mode
        if self.crop_mode:
            print(f'Running dataset in crop mode: {crop_mode}')
            
    def __getitem__(self, idx):
        image_path = os.path.join(self.datadir, self.df.loc[idx].filename)
        original_image = Image.open(image_path)
        cropped_image = original_image
        if self.crop_mode == 'person':
            bbox = convert_bbox_to_xyxy(list(eval(self.df.iloc[idx]['bounding_box']).values())[:-1])
            cropped_image = original_image.crop(bbox)
        img_pyt = self.preprocess(cropped_image)
        return img_pyt, self.df.loc[idx].person_id

    def __len__(self):
        return len(self.df)

class CCv2Dataset(torch.utils.data.Dataset):
    def __init__(self, datadir, dataset_csv, preprocess_fun):
        self.datadir = datadir
        self.dataset_csv = dataset_csv
        self.df = pd.read_csv(self.dataset_csv)
        self.preprocess = preprocess_fun

    def __getitem__(self, idx):
        image_path = os.path.join(self.datadir, self.df.loc[idx].filename)
        original_image = Image.open(image_path)
        img_pyt = self.preprocess(original_image)
        return img_pyt, self.df.loc[idx].image_id

    def __len__(self):
        return len(self.df)

class MIAPDataset(torch.utils.data.Dataset):
    def __init__(self, datadir, dataset_csv, preprocess_fun):
        self.datadir = datadir
        self.dataset_csv = dataset_csv
        self.df = pd.read_csv(self.dataset_csv)
        self.preprocess = preprocess_fun

    def __getitem__(self, idx):
        image_path = self.df.loc[idx].filename
        original_image = Image.open(image_path).convert('RGB')
        img_pyt = self.preprocess(original_image)
        return img_pyt, f"{self.df.loc[idx]['image_id']}_{self.df.loc[idx]['person_id']}"

    def __len__(self):
        return len(self.df)

class CCv1Dataset(torch.utils.data.Dataset):
    def __init__(self, datadir, dataset_csv, preprocess_fun):
        self.datadir = datadir
        self.dataset_csv = dataset_csv
        self.df = pd.read_csv(self.dataset_csv)
        self.preprocess = preprocess_fun

    def __getitem__(self, idx):
        image_path = self.df.loc[idx].filepath
        original_image = Image.open(image_path).convert('RGB')
        img_pyt = self.preprocess(original_image)
        return img_pyt, f"{image_path.split('/')[-1].split('.')[0]}"

    def __len__(self):
        return len(self.df)