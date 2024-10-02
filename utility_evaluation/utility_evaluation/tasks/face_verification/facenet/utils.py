# ©2024 Sony AI America, Inc.
# All rights reserved.

import os
import torch

from utility_evaluation.common.utils import create_folders
from utility_evaluation.common.loaders import image_data_loader_from_paths
from utility_evaluation.common.data import pil_image_collate_function

from facenet_pytorch import MTCNN

from tqdm import tqdm

from typing import List


def align_faces(
    img_filepaths: List[str],
    aligned_img_filepaths: List[str],
    batch_size: int,
    num_workers: int,
    cuda: bool,
) -> List[bool]:
    if len(img_filepaths) != len(aligned_img_filepaths):
        raise ValueError("len(img_filepaths) != len(aligned_img_filepaths)")

    detector = MTCNN(
        image_size=160,
        margin=14,
        device="cuda" if cuda else "cpu",
        selection_method="center_weighted_size",
    )

    detector_transform = None
    dataset_loader = image_data_loader_from_paths(
        image_paths_1=img_filepaths,
        transform=detector_transform,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=pil_image_collate_function,
    )

    for aligned_img_filepath in aligned_img_filepaths:
        create_folders(filepath=aligned_img_filepath)

    success = []
    idx = 0
    with tqdm(total=len(img_filepaths), desc="Processing Images") as pbar:
        with torch.no_grad():
            for _, batch in enumerate(dataset_loader):
                batch_images = batch["images"]
                batch_filepaths = batch["image_paths"]

                already_aligned_idx = []
                failed_to_align_idx = []
                to_align_idx = []
                for align_idx, aligned_img_filepath in enumerate(aligned_img_filepaths[idx : idx + len(batch_filepaths)]):
                    if os.path.isfile(aligned_img_filepath):
                        already_aligned_idx.append(align_idx)
                    elif os.path.isdir(aligned_img_filepath):
                        failed_to_align_idx.append(align_idx)
                    else:
                        to_align_idx.append(align_idx)
                
                if len(to_align_idx) == 0:
                    if len(failed_to_align_idx) == 0:
                        for _ in to_align_idx:
                            success.append(True)
                    else:
                        local_success = len(batch_images) * [True]
                        for failed_idx in failed_to_align_idx:
                            local_success[failed_idx] = False
                        success += local_success
                else:
                    aligned_img_filepaths_batch = aligned_img_filepaths[idx : idx + len(batch_filepaths)]
                    detected_faces = detector(
                        [batch_images[i] for i in to_align_idx],
                        save_path=[aligned_img_filepaths_batch[i] for i in to_align_idx],
                        return_prob=False,
                    )

                    local_success = len(batch_images) * [False]
                    for i in already_aligned_idx:
                        local_success[i] = True
                    
                    for face, i in zip(detected_faces, to_align_idx):
                        if face is None:
                            local_success[i] = False
                            os.makedirs(os.path.dirname(aligned_img_filepaths_batch[i]), exist_ok=True)
                            continue
                        else:
                            local_success[i] = True
                    
                    success += local_success
                    
                idx += len(batch_filepaths)
                pbar.update(len(batch_filepaths))
    return success
