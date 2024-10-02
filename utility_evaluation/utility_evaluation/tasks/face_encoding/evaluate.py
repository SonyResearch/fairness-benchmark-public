# ©2024 Sony AI America, Inc.
# All rights reserved.

import functools
import itertools
import logging
import os
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from utility_evaluation.common.constants import (
    INTERSECTIONAL_RESULTS_FILENAME,
    INTERSECTIONAL_RESULTS_LATEX_FILENAME,
    RESULTS_SCORES_FILENAME,
)
from utility_evaluation.common.loggers import setup_logging
from utility_evaluation.common.metrics import (
    curricular_face_score,
    learned_perceptual_image_patch_similarity_score,
    peak_signal_to_noise_ratio_score,
)
from utility_evaluation.common.utils import (
    read_json_file,
    save_json_file,
    save_df_to_latex,
)
from utility_evaluation.tasks.face_encoding.restyle.encoder import run_restyle

setup_logging("info")

RUN_MODEL_FUNCTIONS: dict[str, callable] = {
    "restyle_e4e": functools.partial(run_restyle, method="e4e"),
    "restyle_psp": functools.partial(run_restyle, method="psp"),
}


def face_encoding_evaluation(
    annotations_dataframe: pd.DataFrame,
    model_name: str,
    dataset_name: str,
    img_filepaths: list,
    intersectional_column_names: list,
    aligned: bool,
    results_dir: str = "results",
    load_model_outputs_from_file: bool = False,
    load_iou_threshold_results_from_file: bool = False,
) -> None:
    """Evaluate a face encoding model on a given dataset.

    :param annotations_dataframe: A panads DataFrame with the description of the dataset
    :param model_name: The name of the model to evaluate
    :param dataset_name: The dataset under evaluation
    :param img_filepaths: List with the imagefilapths to evaluate
    :param intersectional_column_names: Column names combinations in the dataframe for which to compute the evaluation scores
    :param aligned: Indicates whether the faces are already aligned or not
    :param results_dir: Directory for storing the generated results, defaults to "results"

    :raises NotImplementedError: Raised if a model_name is not supported
    :raises ValueError: Raised if the model inference returns None
    """
    # TODO this is temporary solution for name of the flag
    load_scores_from_file = load_iou_threshold_results_from_file

    # TODO: understand why there are duplicates.
    annotations_dataframe = annotations_dataframe.drop_duplicates()

    task_name = "face_encoding"
    align_method = "ffhq"

    current_results_dir = os.path.join(
        results_dir, f"{task_name}", f"{dataset_name}", f"{model_name}"
    )
    os.makedirs(current_results_dir, exist_ok=True)
    # model_outputs_filepath = os.path.join(current_results_dir, MODEL_OUTPUT_FILENAME)
    scores_results_filepath = os.path.join(current_results_dir, RESULTS_SCORES_FILENAME)
    intersectional_results_filepath = os.path.join(
        current_results_dir,
        INTERSECTIONAL_RESULTS_FILENAME,
    )
    intersectional_results_latex_filepath = os.path.join(
        current_results_dir, INTERSECTIONAL_RESULTS_LATEX_FILENAME
    )
    # if the file does not exist, flip the flag
    previous_value = load_scores_from_file
    load_scores_from_file &= os.path.isfile(scores_results_filepath)
    if previous_value != load_scores_from_file:
        logging.warning(
            f"Reset load_scores_from_file to False, because {scores_results_filepath = } does not exist"
        )

    # prepare aligned_filepaths
    if aligned:
        aligned_filepaths = img_filepaths
    else:
        aligned_filepaths = [
            aligned_filepath.replace(
                f"/{dataset_name}/",
                f"/{dataset_name}/aligned_{task_name}_{align_method}/",
            )
            for aligned_filepath in annotations_dataframe["aligned_filepath"]
        ]
        print(
            f"aligned_filepaths are converted from {dataset_name}/ to {dataset_name}/aligned_{task_name}_{align_method}/"
        )

    # prepare encoded filepaths
    encoded_filepaths = [
        encoded_filepath.replace(
            f"/{dataset_name}/",
            f"/{dataset_name}/encoded_{task_name}_{model_name}/",
        )
        for encoded_filepath in annotations_dataframe["encoded_filepath"]
    ]

    # run restyle method
    if model_name in RUN_MODEL_FUNCTIONS:
        print(f"Start to run {model_name} with {align_method.upper()} align method...")
        (
            success_img_filepaths,
            success_aligned_img_filepaths,
            success_encoded_filepaths,
        ) = RUN_MODEL_FUNCTIONS[model_name](
            align_method=align_method,
            img_filepaths=img_filepaths,
            aligned_filepaths=aligned_filepaths,
            encoded_filepaths=encoded_filepaths,
            cuda=True,
        )
    else:
        raise NotImplementedError(f"Face Encoding - {model_name} is not implemented.")

    if not load_scores_from_file:
        scores = cal_face_encoding_scores(
            filepaths=success_img_filepaths,
            aligned_filepaths=success_aligned_img_filepaths,
            encoded_filepaths=success_encoded_filepaths,
            save_json_scores_filepath=scores_results_filepath,
        )
        print(
            f"Saved scores dict (LPIPS, PSNR, Curricular Embedding Similarity) to: {scores_results_filepath}"
        )
    else:
        scores = read_json_file(scores_results_filepath)
        print(
            f"Loaded scores dict (LPIPS, PSNR, CurricularFace Embedding Similarity) from: {scores_results_filepath}"
        )

    # intersectional_results_df = create_intersectional_results_table(
    #     scores=scores,
    #     annotations_dataframe=annotations_dataframe,
    #     column_names=intersectional_column_names,
    #     save_json_filepath=intersectional_results_filepath,
    # )
    # # Write the LaTeX code to a .tex file
    # save_df_to_latex(
    #     df=intersectional_results_df,
    #     path=intersectional_results_latex_filepath,
    #     index=False,
    # )
    # print(f"Intersectional columns: {intersectional_column_names}")
    # print(f"Saved intersectional results to: {intersectional_results_filepath}")
    # print(f"Saved latex code to: {intersectional_results_latex_filepath}")


def cal_face_encoding_scores(
    filepaths: List[str],
    aligned_filepaths: List[str],
    encoded_filepaths: List[str],
    save_json_scores_filepath: str,
) -> Dict[str, Any]:
    """Evaluate face encoding models' detection rate.

    Args:
        filepaths (List[str]): List of image filepaths.
        mask_filepaths (List[str]): List of mask image filepaths.
        model_outputs (Dict[str, Any]): Dictionary of model outputs containing
            bbox predictions and bbox scores.
        save_json_filepath (str): Filepath to save the results to.
    """
    results: Dict[str, Any] = dict()

    lpips_scores = learned_perceptual_image_patch_similarity_score(
        image_paths_1=encoded_filepaths, image_paths_2=aligned_filepaths, batch_size=256
    )

    psnr_scores = peak_signal_to_noise_ratio_score(
        image_paths_1=encoded_filepaths, image_paths_2=aligned_filepaths, batch_size=256
    )

    identity_scores = curricular_face_score(
        image_paths_1=encoded_filepaths,
        image_paths_2=aligned_filepaths,
        batch_size=256,
        images_aligned=False,
    )

    results["lpips"] = {f: float(s) for f, s in zip(filepaths, lpips_scores)}
    results["psnr"] = {f: float(s) for f, s in zip(filepaths, psnr_scores)}
    results["curricular_face"] = {
        f: float(s) for f, s in zip(filepaths, identity_scores) if s is not None
    }
    os.makedirs(os.path.dirname(save_json_scores_filepath), exist_ok=True)
    save_json_file(filepath=save_json_scores_filepath, data=results, indent=True)
    return results


def create_intersectional_results_table(
    scores: Dict[str, Any],
    annotations_dataframe: pd.DataFrame,
    column_names: List[str],
    save_json_filepath: str,
) -> pd.DataFrame:
    """Create face Encoding results table.

    Args:
        all_f1_scores (Dict[str, Any]): Dictionary containing f1 score results for
            each ground-truth mask.
        annotations_dataframe (pd.DataFrame): Dataframe containing information such as
            ground-truth bboxes.
        column_names (List[str]): List of column names to create demographic groups
            from.
        save_json_filepath (str): Filepath to save the results to.
    """
    annotations_dataframe.index = [
        x.split("/")[-1] for x in annotations_dataframe["filepath"].tolist()
    ]
    annotations_dataframe["score"] = None

    combinations: List[Tuple[str, ...]] = []
    for r in range(1, len(column_names) + 1):
        combinations.extend(itertools.combinations(column_names, r))

    df_columns = []  # type: ignore
    df_indices = [
        "LPIPS",
        "PSNR",
        "Curricular_Face",
        "Class_Size",
        "Curricular_Face_Class_Size",
    ]
    df_class_sizes = []
    df_cf_class_sizes = []
    df_lpips = []
    df_psnr = []
    df_cf = []
    for column_combination in combinations:
        column_combination_list = list(column_combination)

        annotations_dataframe["GroupLabel"] = annotations_dataframe[
            column_combination_list
        ].apply(lambda row: ", ".join(row.values.astype(str)), axis=1)

        score_names = list(scores.keys())

        for score_i, score_name in enumerate(score_names):
            keys_ = list(scores[score_name].keys())
            keys_ = [x.split("/")[-1] for x in keys_]

            annotations_dataframe.loc[keys_, "score"] = list(
                scores[score_name].values()
            )
            subset_scores = np.array(annotations_dataframe.loc[keys_, "score"].tolist())
            subset_classes = np.array(
                annotations_dataframe.loc[keys_, "GroupLabel"].tolist()
            )

            class_names, class_sizes = np.unique(subset_classes, return_counts=True)

            for class_name, class_size in zip(class_names, class_sizes):
                subset_class_idxs = subset_classes == class_name
                subset_class_idx_scores = subset_scores[subset_class_idxs]
                avg_score = np.mean(
                    [x for x in subset_class_idx_scores if x is not None]
                )

                if score_name == "lpips":
                    df_lpips.append(avg_score)

                elif score_name == "psnr":
                    df_psnr.append(avg_score)

                else:
                    df_cf.append(avg_score)

                if score_name == "lpips":
                    df_class_sizes.append(class_size)

                if score_name == "curricular_face":
                    df_cf_class_sizes.append(class_size)

                if score_i == 0:
                    df_columns.append(class_name)

    all_results_df = pd.DataFrame(
        data=[df_lpips, df_psnr, df_cf, df_class_sizes, df_cf_class_sizes],
        columns=df_columns,
        index=df_indices,
    )

    os.makedirs(os.path.dirname(save_json_filepath), exist_ok=True)
    all_results_df.to_json(save_json_filepath, indent=4)
    return all_results_df
