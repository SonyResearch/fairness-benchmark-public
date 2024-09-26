# Copyright (c) Sony AI Inc.
# All rights reserved.

#

import os
import boto3
import requests
import zipfile
import tarfile
import py7zr
import bz2
from tqdm import tqdm


def download_from_url(download_url: str, save_filepath: str, chunk_size: int = 8192):
    """Downloads a file from the given URL and saves it to the specified filepath.

    Args:
        download_url (str): The URL of the file to download.
        save_filepath (str): The filepath to save the downloaded file to.
        chunk_size (int): The size of each chunk to download at a time.
            Default is 8192.

    Returns:
        None

    Raises:
        Exception: If the download fails.
    """
    try:
        with requests.get(download_url, stream=True) as r:
            total_size = int(r.headers.get("content-length", 0))
            tqdm_progress_bar = tqdm(
                total=total_size,
                unit="B",
                unit_scale=True,
                desc=f"DL {os.path.basename(save_filepath)}",
            )

            r.raise_for_status()
            with open(save_filepath, "wb") as f:
                for chunk in r.iter_content(chunk_size=chunk_size):
                    tqdm_progress_bar.update(len(chunk))
                    f.write(chunk)
            tqdm_progress_bar.close()
    except requests.exceptions.HTTPError:
        # Request to the URL failed.
        raise Exception(f"Failed to download from URL: {download_url}")


def unbz2_file(filepath: str, output_filepath: str, chunk_size: int = 8192) -> None:
    with bz2.open(filepath, "rb") as f_in:
        with open(output_filepath, "wb") as f_out:
            for chunk in iter(lambda: f_in.read(chunk_size), b""):
                f_out.write(chunk)
