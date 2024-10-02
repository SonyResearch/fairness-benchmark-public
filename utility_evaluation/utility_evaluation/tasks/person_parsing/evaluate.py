# ©2024 Sony AI America, Inc.
# All rights reserved.

import os
import pandas as pd
from tqdm import tqdm
import numpy as np
from pycocotools.mask import decode
import logging
from typing import Any, Optional

from utility_evaluation.tasks.person_parsing.cascade_mask_rcnn_instance.parser import (
    run_cascade_mask_rcnn,
)
from utility_evaluation.tasks.person_parsing.mask2former_instance.parser import (
    run_mask2former,
)
from utility_evaluation.tasks.person_parsing.mask_rcnn_instance.parser import (
    run_mask_rcnn,
)
from utility_evaluation.common.metrics import best_iou_scores_for_gt_masks
from utility_evaluation.common.utils import (
    read_json_file,
    save_df_to_latex,
    save_results_and_detailed_results,
)
from utility_evaluation.common.loggers import setup_logging

# Note: it's the same logic
from utility_evaluation.tasks.person_detection.evaluate import (
    create_intersectional_results_table,
)


from utility_evaluation.common.constants import (
    INTERSECTIONAL_RESULTS_FILENAME,
    INTERSECTIONAL_RESULTS_LATEX_FILENAME,
    MODEL_OUTPUT_FILENAME,
    RESULTS_IOU_FILENAME,
)


setup_logging()

RUN_MODEL_FUNCTIONS: dict[str, callable] = {
    "cascade_mask_rcnn": run_cascade_mask_rcnn,
    "mask2former": run_mask2former,
    "mask_rcnn": run_mask_rcnn,
}


def person_parsing_evaluation(
    annotations_dataframe: pd.DataFrame,
    model_name: str,
    dataset_name: str,
    img_filepaths: list,
    toRLE: bool,
    intersectional_column_names: list,
    gt_column_name: str = "person_mask",
    results_dir: str = "results",
    load_model_outputs_from_file: bool = False,
    load_iou_threshold_results_from_file: bool = False,
) -> None:
    """Evaluate a person parsing model on a given dataset.

    :param annotations_dataframe: A panads DataFrame with the description of the dataset
    :param model_name: The name of the model to evaluate
    :param dataset_name: The dataset under evaluation
    :param img_filepaths: List with the image filapths to evaluate
    :param toRLE: Specify if masks should be encoded using RLE
    :param intersectional_column_names: Column names combinations in the dataframe for which to compute the evaluation scores
    :param gt_column_name: Column name in the dataframe for obtaining the ground truth
    :param results_dir: Directory for storing the generated results, defaults to "results"
    :param from_file_results: Whether to load already computed results from file, defaults to False
    :param from_file_detections: Whether to load already computed detections from file, defaults to False
    """
    task_name = "person_parsing"

    if model_name not in RUN_MODEL_FUNCTIONS:
        logging.error(f"Model {model_name} is not implemented. Skipping.")
        return

    current_results_dir = os.path.join(
        results_dir, f"{task_name}", f"{dataset_name}", f"{model_name}"
    )
    os.makedirs(current_results_dir, exist_ok=True)
    model_outputs_filepath = os.path.join(current_results_dir, MODEL_OUTPUT_FILENAME)
    threshold_results_filepath = os.path.join(current_results_dir, RESULTS_IOU_FILENAME)
    intersectional_results_filepath = os.path.join(
        current_results_dir, INTERSECTIONAL_RESULTS_FILENAME
    )
    intersectional_results_latex_filepath = os.path.join(
        current_results_dir, INTERSECTIONAL_RESULTS_LATEX_FILENAME
    )

    model_outputs: Optional[dict[str, Any]] = None

    # if the file does not exist, flip the flag
    previous_value = load_iou_threshold_results_from_file
    load_iou_threshold_results_from_file &= os.path.isfile(threshold_results_filepath)
    if previous_value != load_iou_threshold_results_from_file:
        logging.warning(
            f"{load_iou_threshold_results_from_file = } changed from {previous_value = } because {threshold_results_filepath = } does not exist"
        )

    # if the file does not exist, flip the flag
    previous_value = load_model_outputs_from_file
    load_model_outputs_from_file &= os.path.isfile(model_outputs_filepath)
    if load_model_outputs_from_file != previous_value:
        logging.warning(
            f"{load_model_outputs_from_file = } changed from {previous_value = } because {model_outputs_filepath = } does not exist"
        )

    model_outputs = None
    if not load_model_outputs_from_file:
        model_outputs = RUN_MODEL_FUNCTIONS[model_name](
            save_json_filepath=model_outputs_filepath,
            img_filepaths=img_filepaths,
            cuda=True,
            toRLE=toRLE,
        )
        logging.info(f"Saved model outputs to: {model_outputs_filepath}")

    if not load_iou_threshold_results_from_file:
        if model_outputs is None:
            # The file should exist based on flow above.
            model_outputs = read_json_file(model_outputs_filepath)
            print(f"Loaded model outputs from: {model_outputs_filepath}")

        detections = person_parsing_true_matches(
            filepaths=img_filepaths,
            model_outputs=model_outputs,
            annotations_dataframe=annotations_dataframe,
            gt_mask_column_name=gt_column_name,
            save_json_filepath=threshold_results_filepath,
            toRLE=toRLE,
        )
        print(f"Saved results by IoU threshold to: {threshold_results_filepath}")

    # detections = read_json_file(threshold_results_filepath)
    # print(f"Loaded detections results from: {threshold_results_filepath}")

    # intersectional_results_df = create_intersectional_results_table(
    #     detections=detections,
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


def person_parsing_true_matches(
    filepaths: list[str],
    model_outputs: dict[str, Any],
    annotations_dataframe: pd.DataFrame,
    gt_mask_column_name: str,
    save_json_filepath: str,
    toRLE: bool = False,
) -> dict[str, Any]:
    """Evaluate person parsing models' detection rate.

    Args:
        filepaths (List[str]): List of image filepaths.
        model_outputs (Dict[str, Any]): Dictionary of model outputs containing
            masks and scores.
        annotations_dataframe (pd.DataFrame): Dataframe containing information such as
            ground-truth masks.
        gt_mask_column_name (str): The column name in the dataframe for containing the
            ground-truth masks.
        save_json_filepath (str): Filepath to save the results to.
        toRLE (bool): Whether the masks are in RLE format.
    """

    if gt_mask_column_name not in annotations_dataframe.columns:
        raise ValueError(
            f"{annotations_dataframe} is not a column in the provided " f"dataframe."
        )

    gt_iou_scores = np.array([0] * len(annotations_dataframe), dtype=float)
    with tqdm(
        total=len(filepaths),
        desc="[person_parsing_true_matches] Processing images:",
    ) as pbar:
        for filepath in filepaths:
            pred_masks = model_outputs[filepath]["detections"]

            if pred_masks is not None:
                annotations_dataframe_subset = annotations_dataframe[
                    annotations_dataframe["filepath"] == filepath
                ]
                if toRLE:
                    pred_masks = [decode(pm) for pm in pred_masks]

                    gt_masks = [
                        decode(gtm)
                        for gtm in annotations_dataframe_subset.loc[
                            :, gt_mask_column_name
                        ].tolist()
                    ]
                else:
                    gt_masks = [
                        gt_mask
                        for gt_mask in annotations_dataframe_subset.loc[
                            :, gt_mask_column_name
                        ].tolist()
                    ]

                best_iou_scores = best_iou_scores_for_gt_masks(pred_masks, gt_masks)
                gt_iou_scores[annotations_dataframe_subset.index.tolist()] = (
                    best_iou_scores
                )

                pbar.update(1)

    return save_results_and_detailed_results(
        annotations_dataframe=annotations_dataframe,
        gt_iou_scores=gt_iou_scores,
        results_path=save_json_filepath,
        detailed_results_path=save_json_filepath.replace("threshold", "detailed"),
    )
