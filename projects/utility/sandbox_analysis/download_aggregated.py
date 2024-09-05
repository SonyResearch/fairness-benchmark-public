import boto3
import os


def download_s3_folder(bucket_name: str, s3_folder: str, local_dir: str) -> None:
    s3 = boto3.client("s3")

    # Ensure the local directory exists
    if not os.path.exists(local_dir):
        os.makedirs(local_dir)

    # List objects within the specified S3 folder
    paginator = s3.get_paginator("list_objects_v2")
    pages = paginator.paginate(Bucket=bucket_name, Prefix=s3_folder)

    for page in pages:
        if "Contents" in page:
            for obj in page["Contents"]:
                s3_key = obj["Key"]
                local_file_path = os.path.join(
                    local_dir, os.path.relpath(s3_key, s3_folder)
                )

                # Ensure the local directory exists
                local_file_dir = os.path.dirname(local_file_path)
                if not os.path.exists(local_file_dir):
                    os.makedirs(local_file_dir)

                # Download the file
                s3.download_file(bucket_name, s3_key, local_file_path)
                print(f"Downloaded {s3_key} to {local_file_path}")


def download():
    bucket_name = "sai-ethics-ehcid"
    s3_folder = "utility_evaluation/aggregated_results/"
    local_dir = os.path.join(
        os.path.abspath(os.path.dirname(__file__)), "aggregated_results"
    )

    # Download the aggregated results
    download_s3_folder(bucket_name, s3_folder, local_dir)
