# ©2024 Sony AI America, Inc.
# All rights reserved.

import os
import pandas as pd
from tqdm import tqdm
import numpy as np
import itertools
import logging
from typing import Any, Optional

from utility_evaluation.tasks.face_detection.dlib.detector import run_dlib_parallel
from utility_evaluation.tasks.face_detection.mtcnn.detector import run_mtcnn
from utility_evaluation.tasks.face_detection.retina_face.detector import (
    run_retina_face,
)

from utility_evaluation.common.metrics import best_iou_scores_for_gt_boxes
from utility_evaluation.common.utils import (
    read_json_file,
    save_df_to_latex,
    save_results_and_detailed_results,
)

from utility_evaluation.common.constants import (
    INTERSECTIONAL_RESULTS_FILENAME,
    INTERSECTIONAL_RESULTS_LATEX_FILENAME,
    MODEL_OUTPUT_FILENAME,
    RESULTS_IOU_FILENAME,
)
from utility_evaluation.common.loggers import setup_logging

setup_logging("info")

RUN_MODEL_FUNCTIONS: dict[str, callable] = {
    "dlib": run_dlib_parallel,
    "mtcnn": run_mtcnn,
    "retina_face": run_retina_face,
}


def face_detection_evaluation(
    annotations_dataframe: pd.DataFrame,
    model_name: str,
    dataset_name: str,
    img_filepaths: list,
    intersectional_column_names: list,
    gt_column_name: str = "face_bbox",
    results_dir: str = "results",
    load_model_outputs_from_file: bool = False,
    load_iou_threshold_results_from_file: bool = False,
) -> None:
    """Evaluate a face detection model on a given dataset.

    :param annotations_dataframe: A panads DataFrame with the description of the dataset
    :param model_name: The name of the model to evaluate
    :param dataset_name: The dataset under evaluation
    :param img_filepaths: List with the imagefilapths to evaluate
    :param intersectional_column_names: Column names combinations in the dataframe for which to compute the evaluation scores
    :param gt_column_name: Column name in the dataframe for obtaining the ground truth
    :param results_dir: Directory for storing the generated results, defaults to "results"

    :raises NotImplementedError: Raised if a model_name is not supported
    :raises ValueError: Raised if the model inference returns None
    """
    task_name: str = "face_detection"

    current_results_dir = os.path.join(
        results_dir, f"{task_name}", f"{dataset_name}", f"{model_name}"
    )
    os.makedirs(current_results_dir, exist_ok=True)
    model_outputs_filepath: str = os.path.join(
        current_results_dir, MODEL_OUTPUT_FILENAME
    )
    threshold_results_filepath: str = os.path.join(
        current_results_dir, RESULTS_IOU_FILENAME
    )
    intersectional_results_filepath = os.path.join(
        current_results_dir, INTERSECTIONAL_RESULTS_FILENAME
    )
    intersectional_results_latex_filepath = os.path.join(
        current_results_dir, INTERSECTIONAL_RESULTS_LATEX_FILENAME
    )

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

    model_outputs: Optional[dict[str, Any]] = None
    if not load_model_outputs_from_file:
        model_outputs = RUN_MODEL_FUNCTIONS[model_name](
            save_json_filepath=model_outputs_filepath,
            img_filepaths=img_filepaths,
        )
        print(f"Saved model outputs to: {model_outputs_filepath}")

    if not load_iou_threshold_results_from_file:
        if model_outputs is None:
            model_outputs = read_json_file(model_outputs_filepath)
            print(f"Loaded model outputs from: {model_outputs_filepath}")

        detections = face_detection_true_matches(
            filepaths=img_filepaths,
            model_outputs=model_outputs,
            annotations_dataframe=annotations_dataframe,
            gt_bbox_column_name=gt_column_name,
            save_json_filepath=threshold_results_filepath,
        )
        print(f"Saved IoU results to: {threshold_results_filepath}")

    # detections = read_json_file(threshold_results_filepath)
    # print(f"Loaded IoU results from: {threshold_results_filepath}")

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


def face_detection_true_matches(
    filepaths: list[str],
    model_outputs: dict[str, Any],
    annotations_dataframe: pd.DataFrame,
    gt_bbox_column_name: str,
    save_json_filepath: str,
) -> dict[str, Any]:
    """Evaluate face detection models' detection rate.

    Args:
        filepaths (List[str]): List of image filepaths.
        model_outputs (Dict[str, Any]): Dictionary of model outputs containing
            bbox predictions and bbox scores.
        annotations_dataframe (pd.DataFrame): Dataframe containing information such as
            ground-truth bboxes.
        gt_bbox_column_name (str): The column name in the dataframe for containing the
            ground-truth bboxes.
        save_json_filepath (str): Filepath to save the results to.
    """
    if gt_bbox_column_name not in annotations_dataframe.columns:
        raise ValueError(
            f"{annotations_dataframe} is not a column in the provided " f"dataframe."
        )

    gt_iou_scores = np.array([0] * len(annotations_dataframe), dtype=float)

    with tqdm(
        total=len(filepaths),
        desc="[face_detection_true_matches] Computing IoU for detections",
    ) as pbar:
        for filepath in filepaths:
            pred_boxes = model_outputs[filepath]["detections"]

            if pred_boxes is not None:
                annotations_dataframe_subset = annotations_dataframe[
                    annotations_dataframe["filepath"] == filepath
                ]
                gt_bboxes = annotations_dataframe_subset[gt_bbox_column_name].tolist()

                best_match_scores = best_iou_scores_for_gt_boxes(pred_boxes, gt_bboxes)
                gt_iou_scores[annotations_dataframe_subset.index.tolist()] = (
                    best_match_scores
                )

            pbar.update(1)

    return save_results_and_detailed_results(
        annotations_dataframe=annotations_dataframe,
        gt_iou_scores=gt_iou_scores,
        results_path=save_json_filepath,
        detailed_results_path=save_json_filepath.replace("_threshold", "_detailed"),
    )


def create_intersectional_results_table(
    detections: dict[str, Any],
    annotations_dataframe: pd.DataFrame,
    column_names: list[str],
    save_json_filepath: str,
) -> pd.DataFrame:
    """Create face detection results table.

    Args:
        detections (Dict[str, Any]): Dictionary containing results of whether a
            ground-truth bbox was detected.
        annotations_dataframe (pd.DataFrame): Dataframe containing information such as
            ground-truth bboxes.
        column_names (List[str]): List of column names to create demographic groups
            from.
        save_json_filepath (str): Filepath to save the results to.
    """
    combinations: list[tuple[str, ...]] = []
    for r in range(1, len(column_names) + 1):
        combinations.extend(itertools.combinations(column_names, r))

    df_columns = []
    df_indices = ["Result", "Class_Size"]
    df_class_sizes = []
    df_results = []

    for column_combination in combinations:
        column_combination_list = list(column_combination)

        ", ".join([str(c) for c in column_combination_list])

        annotations_dataframe["GroupLabel"] = annotations_dataframe[
            column_combination_list
        ].apply(lambda row: ", ".join(row.values.astype(str)), axis=1)

        class_names, class_sizes = np.unique(
            annotations_dataframe["GroupLabel"], return_counts=True
        )
        iou_thresholds = list(detections.keys())

        results = []
        for iou_threshold in iou_thresholds:
            demo_res = {
                class_name: {"correct": 0.0, "total": total}
                for class_name, total in zip(class_names, class_sizes)
            }

            for det, class_name in zip(
                detections[iou_threshold].values(),
                annotations_dataframe["GroupLabel"].tolist(),
            ):
                demo_res[class_name]["correct"] += float(det)

            results.append(
                [demo_res[k]["correct"] / demo_res[k]["total"] for k in demo_res.keys()]
            )

        # mean_results = [str(x) + " $\pm$ " + str(y)
        #                 for x, y in
        #                 zip(np.around(np.mean(np.array(results), axis=0), 2),
        #                     np.around(np.std(np.array(results), axis=0), 2))]
        mean_results = np.around(np.mean(np.array(results), axis=0), 2)
        df_columns.extend(class_names)
        df_class_sizes.extend(class_sizes)
        df_results.extend(mean_results)

    all_results_df = pd.DataFrame(
        data=[df_results, df_class_sizes], columns=df_columns, index=df_indices
    )

    all_results_df.to_json(save_json_filepath)
    return all_results_df
