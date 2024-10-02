# ©2024 Sony AI America, Inc.
# All rights reserved.

import itertools
import logging
import os
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd

from utility_evaluation.common.constants import (
    INTERSECTIONAL_RESULTS_FILENAME,
    INTERSECTIONAL_RESULTS_LATEX_FILENAME,
    MODEL_OUTPUT_FILENAME,
    RESULTS_SCORES_FILENAME,
)
from utility_evaluation.common.loggers import setup_logging
from utility_evaluation.common.metrics import (
    learned_perceptual_image_patch_similarity_score,
)
from utility_evaluation.common.utils import (
    read_json_file,
    save_json_file,
    save_df_to_latex,
)
from utility_evaluation.tasks.face_hallucination.gfpgan.hallucinator import (
    run_gfpgan_model,
)
from utility_evaluation.tasks.face_hallucination.gpen.hallucinator import run_gpen_model
from utility_evaluation.tasks.face_hallucination.pulse.hallucinator import (
    run_pulse_model,
)

setup_logging("info")

RUN_MODEL_FUNCTIONS: dict[str, callable] = {
    "gpen": run_gpen_model,  # TODO: align if not already?
    "gfpgan": run_gfpgan_model,  # TODO: align if not already?
    "pulse": run_pulse_model,
}


def face_hallucination_evaluation(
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
    """Evaluate a face hallucination model on a given dataset.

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

    task_name = "face_hallucination"

    current_results_dir = os.path.join(
        results_dir, f"{task_name}", f"{dataset_name}", f"{model_name}"
    )
    os.makedirs(current_results_dir, exist_ok=True)
    model_outputs_filepath = os.path.join(current_results_dir, MODEL_OUTPUT_FILENAME)
    scores_results_filepath = os.path.join(current_results_dir, RESULTS_SCORES_FILENAME)
    intersectional_results_filepath = os.path.join(
        current_results_dir, INTERSECTIONAL_RESULTS_FILENAME
    )
    intersectional_results_latex_filepath = os.path.join(
        current_results_dir, INTERSECTIONAL_RESULTS_LATEX_FILENAME
    )

    # prepare aligned_filepaths
    if aligned:
        aligned_filepaths = img_filepaths
        print(f"Dataset={dataset_name} is aligned. No change is required.")
    else:
        aligned_filepaths = [
            aligned_filepath.replace(
                f"/{dataset_name}/",
                f"/{dataset_name}/aligned_{task_name}_{model_name}/",
            )
            for aligned_filepath in annotations_dataframe["aligned_filepath"]
        ]
        print(
            f"Dataset={dataset_name} is not aligned. "
            + f"aligned_filepaths are converted from {dataset_name}/ to {dataset_name}/{model_name}_aligned/"
        )
        raise NotImplementedError("Input face images must be aligned. The task does not have a face-alignment implementation yet.")

    # prepare super-resolution filepaths
    super_resolution_filepaths = [
        encoded_filepath.replace(
            f"/{dataset_name}/",
            f"/{dataset_name}/super_resolution_{task_name}_{model_name}/",
        )
        for encoded_filepath in annotations_dataframe["super_resolution_filepath"]
    ]
    
    # if the file does not exist, flip the flag
    previous_value = load_model_outputs_from_file
    load_model_outputs_from_file &= os.path.isfile(model_outputs_filepath)
    if load_model_outputs_from_file != previous_value:
        logging.warning(
            f"Reset load_model_outputs_from_file to False, because {model_outputs_filepath = } does not exist"
        )
    # if the file does not exist, flip the flag
    previous_value = load_scores_from_file
    load_scores_from_file &= os.path.isfile(scores_results_filepath)
    if previous_value != load_scores_from_file:
        logging.warning(
            f"Reset load_scores_from_file to False, because {scores_results_filepath = } does not exist"
        )

    model_outputs: Optional[dict[str, Any]] = None
    if not load_model_outputs_from_file:
        model_outputs = RUN_MODEL_FUNCTIONS[model_name](
            save_json_filepath=model_outputs_filepath,
            img_filepaths=aligned_filepaths,
            super_resolution_filepaths=super_resolution_filepaths
        )
        print(f"Saved model outputs to: {model_outputs_filepath}")

    if not load_scores_from_file:
        if model_outputs is None:
            model_outputs = read_json_file(model_outputs_filepath)
            print(f"Loaded model outputs from: {model_outputs_filepath}")

        scores = calculate_face_hallucination_scores(
            model_output=model_outputs, save_json_filepath=scores_results_filepath
        )
        print(f"Saved scores dict (LPIPS) to: {scores_results_filepath}")
    else:
        scores = read_json_file(scores_results_filepath)
        print(f"Loaded scores dict (LPIPS) from: {scores_results_filepath}")

    # intersectional_results_df = create_intersectional_results_table(
    #     all_evaluation_results=scores,
    #     annotation_dataframe=annotations_dataframe,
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


def calculate_face_hallucination_scores(
    model_output: dict[str, str], save_json_filepath: str
) -> dict[str, any]:
    """
    Evaluate model output according to metrics (e.g. LPIPS).

    Args:
        model_output (dict[str, str]): dictionary containing original image path
        and super-resolution image path as key and value.
        save_json_filepath (str): Filepath to save the results to.

    Returns:

    """
    results: dict[str, any] = dict()

    origin_image_filepath = list(model_output.keys())
    super_image_filepath = list(model_output.values())

    LPIPS_values = learned_perceptual_image_patch_similarity_score(
        origin_image_filepath, super_image_filepath
    )

    results = dict(zip(origin_image_filepath, LPIPS_values))
    save_json_file(filepath=save_json_filepath, data=results, indent=True)

    return results


def create_intersectional_results_table(
    all_evaluation_results: dict[str, any],
    annotation_dataframe: pd.DataFrame,
    column_names: list[str],
    save_json_filepath: str,
) -> pd.DataFrame:
    """Create face hallucination results table for the intersectional groups.

    Args:
        all_scores (dict[str, any]): dictionary containing score results (e.g., LPIPS).
        annotations_dataframe (pd.DataFrame): Dataframe containing demographic information
        for each image.
        column_names (list[str]): list of column names to create demographic groups
            from.
        save_json_filepath (str): Filepath to save the results to.

    Returns:

    """
    annotation_dataframe = annotation_dataframe

    combinations: list[Tuple[str, ...]] = []
    for r in range(1, len(column_names) + 1):
        combinations.extend(itertools.combinations(column_names, r))

    df_columns = []
    df_indices = ["Result", "Class_Size"]
    df_class_sizes = []
    df_results = []

    for column_combination in combinations:
        results = []
        results_count = []

        column_combination_list = list(column_combination)

        annotation_dataframe["GroupLabel"] = annotation_dataframe[
            column_combination_list
        ].apply(lambda row: ", ".join(row.values.astype(str)), axis=1)

        unique_classes, class_sizes = np.unique(
            annotation_dataframe["GroupLabel"], return_counts=True
        )

        result_per_class = {
            ", ".join(column_combination_list) + ", " + class_name: {
                "cum_score": 0.0,
                "count": 0,
            }
            for class_name in unique_classes
        }

        class_names = result_per_class.keys()
        for val, class_name in zip(all_evaluation_results.values(), class_names):
            result_per_class[class_name]["cum_score"] += val
            result_per_class[class_name]["count"] += 1
        results.extend(
            [
                result_per_class[k]["cum_score"] / result_per_class[k]["count"]
                for k in result_per_class.keys()
            ]
        )
        results_count.extend(
            [result_per_class[k]["count"] for k in result_per_class.keys()]
        )

        df_columns.extend(class_names)
        df_class_sizes.extend(class_sizes)
        df_results.extend(results)

    all_results_df = pd.DataFrame(
        data=[df_results, df_class_sizes], columns=df_columns, index=df_indices
    )
    all_results_df.to_json(save_json_filepath, indent=4)

    return all_results_df
