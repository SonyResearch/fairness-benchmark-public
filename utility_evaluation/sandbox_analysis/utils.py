import io
import boto3
import pandas as pd


def read_df_s3(bucket, fpath):
    s3_client = boto3.client("s3")

    response = s3_client.get_object(Bucket=bucket, Key=fpath)
    file_content = response["Body"].read().decode("utf-8")
    file_like_object = io.StringIO(file_content)
    df = pd.read_csv(file_like_object)
    return df


def get_p1_list(
    bucket="sai-ethics-ehcid", fpath="utility_evaluation/filelists/fhibe_20240510.csv"
):
    p1 = read_df_s3(bucket, fpath)
    return p1


def filter_p1(fhibe, face=False):

    fhibe["uid"] = fhibe["image_id"].copy()
    if face:
        fhibe["uid"] = fhibe["uid"].apply(lambda x: x.split("_")[0])

    p1 = get_p1_list()

    fhibe_filtered = fhibe.loc[fhibe["uid"].isin(p1["uid"])]
    fhibe_filtered.reset_index(inplace=True, drop=True)
    return fhibe_filtered
