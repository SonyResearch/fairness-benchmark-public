# Copyright (c) Sony AI Inc.
# All rights reserved.

import os
from pycocotools.coco import COCO
import pandas as pd
import concurrent.futures
from multiprocessing import cpu_count
from tqdm import tqdm

from utility_evaluation.common.download_utils import download_from_url, unzip_file
from utility_evaluation.datasets.coco_caption_bias import (
    download_coco_caption_bias_dataset,
)


def download_coco_image(
    image_id: int, coco: COCO, image_dir: str, chunk_size: int = 8192
) -> None:
    """Download a single COCO image using its ID and save it to the specified directory.

    Args:
        image_id (int): The ID of the image to be downloaded.
        coco (COCO): An instance of the COCO class representing the dataset annotations.
        image_dir (str): The directory where the downloaded image will be saved.
        chunk_size (int): The size of each chunk to download at a time.
            Default is 8192.

    Raises:
        requests.HTTPError: If there is an issue with the HTTP request.

    Returns:
        None
    """
    image_info = coco.loadImgs(image_id)[0]
    image_url = image_info["coco_url"]
    filename = os.path.join(image_dir, f"{image_info['file_name']}")
    if not os.path.isfile(filename):
        download_from_url(
            download_url=image_url, save_filepath=filename, chunk_size=chunk_size
        )


def download_coco_dataset(
    data_dir: str = "data/raw",
    max_workers: int = 10,
    sai_aws: bool = True,
    chunk_size: int = 8192,
) -> None:
    """
    Downloads the COCO dataset samples that were annotated in the COCO caption bias
    paper and stores the dataset in the specified data directory.

    Args:
        data_dir (str): Path to the directory where the data will be stored.
            Default is "data/raw".
        max_workers (int): Maximum number of worker threads. Default is 10.
        sai_aws (bool): Whether to download the annotations from the SAI S3 bucket
            (for internal use only, remove in public version). Default is True.
        chunk_size (int): The size of each chunk to download at a time.
            Default is 8192.

    Returns:
        None: Downloads and saves the COCO dataset.
    """
    max_workers = min(max_workers, cpu_count() - 1)
    year = 2014

    coco_data_dir = os.path.join(data_dir, f"coco_{year}")
    coco_caption_bias_data_dir = os.path.join(data_dir, "coco_caption_bias")
    os.makedirs(coco_data_dir, exist_ok=True)
    os.makedirs(coco_caption_bias_data_dir, exist_ok=True)

    download_coco_caption_bias_dataset(
        data_dir=coco_caption_bias_data_dir, sai_aws=sai_aws, extract=True
    )

    # Get image ids of annotated images from COCO caption bias dataset.
    coco_caption_bias_csv_filename = os.path.join(
        coco_caption_bias_data_dir, "images_val2014.csv"
    )
    captions_image_ids = pd.read_csv(coco_caption_bias_csv_filename, usecols=["id"])[
        "id"
    ].tolist()

    # URL to download the dataset annotations based on the year argument.
    url = f"http://images.cocodataset.org/annotations/annotations_trainval{year}.zip"
    annotations_zipfile = os.path.join(coco_data_dir, f"annotations_trainval{year}.zip")
    if not os.path.isfile(annotations_zipfile):
        print(f"COCO - Download annotation files from {url}")
        download_from_url(
            download_url=url, save_filepath=annotations_zipfile, chunk_size=chunk_size
        )
    else:
        print(
            f"COCO - Annotation file {annotations_zipfile!r} already exists. Skip Download."
        )
    if os.path.isfile(annotations_zipfile):
        print(
            f"COCO - Extract annotation files from {annotations_zipfile!r} to {coco_data_dir}"
        )
        unzip_file(filepath=annotations_zipfile, data_dir=coco_data_dir)

    # Load the COCO annotations file.
    annotations_dir = os.path.join(coco_data_dir, "annotations")
    annotations_filename = f"instances_val{year}.json"
    coco = COCO(os.path.join(annotations_dir, annotations_filename))

    # Download each image.
    print("COCO - Download images")
    image_dir = os.path.join(coco_data_dir, "images")
    os.makedirs(image_dir, exist_ok=True)

    # Concurrent download.
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for image_id in tqdm(captions_image_ids, desc="Downloading COCO images"):
            future = executor.submit(
                download_coco_image, image_id, coco, image_dir, chunk_size
            )
            futures.append(future)
        for future in concurrent.futures.as_completed(futures):
            future.result()

    print("COCO - Download finished.")
