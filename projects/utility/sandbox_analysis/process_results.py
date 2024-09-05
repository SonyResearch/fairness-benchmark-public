import os
import download_aggregated
import pandas as pd
from utils import filter_p1


def get_fhibe_scores(face: bool = False) -> pd.DataFrame:

    cur_dir = os.path.abspath(os.path.dirname(__file__))

    if face:
        fpath = os.path.join(cur_dir, "aggregated_results", "fhibe_face_scores.csv")
    else:
        fpath = os.path.join(cur_dir, "aggregated_results", "fhibe_scores.csv")

    if not os.path.exists(fpath):
        download_aggregated.download()

    fhibe = pd.read_csv(fpath)
    fhibe = filter_p1(fhibe, face=face)
    return fhibe


def get_results(task: str, models: list, face: bool) -> None:

    print("\nLoading dataframe...")
    df = get_fhibe_scores(face=face)

    for model in models:
        target = f"{task}^{model}"

        print("Processing results for %s..." % (target))
        print(".Overall scores: %.4f (N=%d)" % (df[target].mean(), len(df)))

        # disaggregated by pronoun
        attr = "pronoun"
        for value in ["0. She/her/hers", "1. He/him/his"]:
            subset = df.dropna(subset=[]).copy()
            subset = subset[subset[attr].dropna().str.contains(value)]

            print("..%s: %.4f (N=%d)" % (value, subset[target].mean(), len(subset)))


def keypoint_estimation():
    get_results(
        task="keypoint_estimation",
        models=["simple_baseline", "hrnet", "vit_pose"],
        face=False,
    )


def person_detection():
    get_results(
        task="person_detection",
        models=["ddod", "detr", "deformable_detr", "faster_rcnn"],
        face=False,
    )


def person_parsing():
    get_results(
        task="person_parsing",
        models=["mask2former", "mask_rcnn", "cascade_mask_rcnn"],
        face=False,
    )


def face_detection():
    get_results(task="face_detection", models=["mtcnn", "retina_face"], face=False)


def face_parsing():
    get_results(task="face_parsing", models=["dml_csr"], face=True)


def face_encoding():
    print("\nLoading dataframe...")
    df = get_fhibe_scores(face=True)

    task = "face_encoding"
    models = ["restyle_e4e", "restyle_psp"]
    metric_name = "psnr"

    for model in models:
        target = f"{task}^{model}"

        print("Processing results for %s..." % (target))
        overall_scores = df[target].apply(lambda x: eval(x)[metric_name])
        print(".Overall scores: %.4f (N=%d)" % (overall_scores.mean(), len(df)))

        # disaggregated by pronoun
        attr = "pronoun"
        for value in ["0. She/her/hers", "1. He/him/his"]:

            subset = df.dropna(subset=[attr]).copy()
            subset = subset[subset[attr].dropna().str.contains(value)]

            metrics = pd.DataFrame(
                subset[target].apply(eval).tolist(), index=subset.index
            )

            # Reverse LPIPS to maximize to 100%
            metrics["lpips"] = 1.0 - metrics["lpips"]

            print(
                "..%s: %.4f (N=%d)" % (value, metrics[metric_name].mean(), len(subset))
            )


def face_hallucination():
    get_results(task="face_hallucination", models=["gfpgan", "gpen"], face=True)


if __name__ == "__main__":
    keypoint_estimation()
    person_detection()
    person_parsing()
    face_detection()
    face_parsing()
    face_encoding()
    face_hallucination()
