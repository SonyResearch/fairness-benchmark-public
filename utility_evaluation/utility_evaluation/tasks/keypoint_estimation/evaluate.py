# ©2024 Sony AI America, Inc.
# All rights reserved.

import os
import pandas as pd
from tqdm import tqdm
import numpy as np
import itertools
import logging
from typing import Dict, Any, List, Tuple

from utility_evaluation.tasks.keypoint_estimation.hrnet.estimator import run_hrnet
from utility_evaluation.tasks.keypoint_estimation.simple_baseline.estimator import (
    run_simple_baseline,
)

from utility_evaluation.tasks.keypoint_estimation.vit_pose.estimator import (
    run_vit_pose,
)

from utility_evaluation.common.metrics import (
    percentage_correct_keypoints_score,
    best_oks_scores_for_gt_keypoints,
)
from utility_evaluation.common.utils import (
    read_json_file,
    save_json_file,
    save_df_to_latex,
)

from utility_evaluation.common.constants import (
    INTERSECTIONAL_RESULTS_FILENAME,
    INTERSECTIONAL_RESULTS_LATEX_FILENAME,
    MODEL_OUTPUT_FILENAME,
    RESULTS_IOU_FILENAME,
)


def keypoint_estimation_evaluation(
    annotations_dataframe: pd.DataFrame,
    model_name: str,
    dataset_name: str,
    img_filepaths: list,
    img_filepath_gt_bboxes: dict,
    gt_keypoint_column_name: str,
    gt_face_bbox_column_name: str,
    intersectional_column_names: list,
    kpt_oks_sigmas: np.ndarray,
    gt_person_segments_area_column_names: str = "area",
    results_dir: str = "results",
    load_model_outputs_from_file: bool = False,
    load_iou_threshold_results_from_file: bool = False,
) -> None:
    """Evaluate a keypoint estimation model on a given dataset.

    :param annotations_dataframe: A panads DataFrame with the description of the dataset
    :param model_name: The name of the model to evaluate
    :param dataset_name: The dataset under evaluation
    :param img_filepaths: List with the imagefilapths to evaluate
    :param img_filepath_gt_bboxes: Dictionary containing the person bounding boxes for each image
    :param gt_keypoint_column_name: Column name in the dataframe that corresponds to GT keypoints
    :param gt_face_bbox_column_name: Column name in the dataframe that corresponds to GT face bounding boxes
    :param intersectional_column_names: Column names combinations in the dataframe for which to compute the evaluation scores
    :param results_dir: Directory for storing the generated results, defaults to "results"
    :raises NotImplementedError: Raised if a model_name is not supported
    :raises ValueError: Raised if the model inference returns None
    """
    task_name = "keypoint_estimation"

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
        if model_name == "simple_baseline":
            model_outputs = run_simple_baseline(
                save_json_filepath=model_outputs_filepath,
                img_filepath_gt_bboxes=img_filepath_gt_bboxes,
                input_size=[288, 384],
                cuda=True,
            )
        elif model_name == "hrnet":
            model_outputs = run_hrnet(
                save_json_filepath=model_outputs_filepath,
                img_filepath_gt_bboxes=img_filepath_gt_bboxes,
                input_size=[288, 384],
                cuda=True,
            )
        elif model_name == "vit_pose":
            model_outputs = run_vit_pose(
                save_json_filepath=model_outputs_filepath,
                img_filepath_gt_bboxes=img_filepath_gt_bboxes,
                cuda=True,
            )
        else:
            raise NotImplementedError(f"{model_name} is not implemented.")
        print(f"Saved model outputs to: {model_outputs_filepath}")

    if not load_iou_threshold_results_from_file:
        if model_outputs is None:
            # The file should exist based on flow above.
            model_outputs = read_json_file(model_outputs_filepath)
            print(f"Loaded model outputs from: {model_outputs_filepath}")

        all_pck_scores = keypoint_estimation_percentage_correct_keypoints(
            filepaths=img_filepaths,
            model_outputs=model_outputs,
            annotations_dataframe=annotations_dataframe,
            gt_keypoint_column_name=gt_keypoint_column_name,
            gt_face_bbox_column_name=gt_face_bbox_column_name,
            gt_person_segments_area_column_names=gt_person_segments_area_column_names,
            kpt_oks_sigmas=kpt_oks_sigmas,
            save_json_filepath=threshold_results_filepath,
        )
        print(
            f"Saved percentage correct keypoints (PCK) to: {threshold_results_filepath}"
        )
    else:
        all_pck_scores = read_json_file(threshold_results_filepath)
        print(
            f"Loaded percentage correct keypoints (PCK) from: {threshold_results_filepath}"
        )

    # intersectional_results_df = create_intersectional_results_table(
    #     all_pck_scores=all_pck_scores,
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


def keypoint_estimation_percentage_correct_keypoints(
    filepaths: List[str],
    model_outputs: Dict[str, Any],
    annotations_dataframe: pd.DataFrame,
    gt_keypoint_column_name: str,
    gt_face_bbox_column_name: str,
    gt_person_segments_area_column_names: str,
    kpt_oks_sigmas: np.ndarray,
    save_json_filepath: str,
) -> Dict[int, float]:
    """Evaluate person detection models' detection rate.

    Args:
        filepaths (List[str]): List of image filepaths.
        model_outputs (Dict[str, Any]): Dictionary of model outputs containing
            bbox predictions and bbox scores.
        annotations_dataframe (pd.DataFrame): Dataframe containing information such as
            ground-truth bboxes.
        gt_keypoint_column_name (str): The column name in the dataframe for containing
            the ground-truth keypoints.
        gt_face_bbox_column_name (str): The column name in the dataframe for containing
            the ground-truth face bounding boxes.
        save_json_filepath (str): Filepath to save the results to.
    """
    if gt_keypoint_column_name not in annotations_dataframe.columns:
        raise ValueError(
            f"{gt_keypoint_column_name} is not a column in the provided dataframe."
        )
    if gt_face_bbox_column_name not in annotations_dataframe.columns:
        raise ValueError(
            f"{gt_face_bbox_column_name} is not a column in the provided dataframe."
        )
    if gt_person_segments_area_column_names not in annotations_dataframe.columns:
        raise ValueError(
            f"{gt_person_segments_area_column_names} is not a column in the provided dataframe."
        )

    pck_thresholds = [0.5]
    all_pck_scores = np.array([0] * len(annotations_dataframe), dtype=float)
    all_oks_scores = np.array([0] * len(annotations_dataframe), dtype=float)
    with tqdm(
        total=len(filepaths),
        desc="Keypoint estimation - Computing scores (PCK, OKS)",
    ) as pbar:
        for filepath in filepaths:
            pred_keypoints = model_outputs[filepath]["detections"]

            annotations_dataframe_subset = annotations_dataframe[
                annotations_dataframe["filepath"] == filepath
            ]
            gt_keypoints = [
                gt_keypoint
                for gt_keypoint in annotations_dataframe_subset.loc[
                    :, gt_keypoint_column_name
                ].tolist()
            ]
            # PCK score
            gt_face_bboxes = [
                gt_face_bbox
                for gt_face_bbox in annotations_dataframe_subset.loc[
                    :, gt_face_bbox_column_name
                ].tolist()
            ]
            pcks = []
            for pred_keypoints_n, gt_keypoints_n, gt_face_bboxes_n in zip(
                pred_keypoints, gt_keypoints, gt_face_bboxes
            ):
                pck = percentage_correct_keypoints_score(
                    pred_keypoints=pred_keypoints_n,
                    gt_keypoints=gt_keypoints_n[:, :2],
                    face_bbox=gt_face_bboxes_n,
                    thresholds=pck_thresholds,
                    visible=gt_keypoints_n[:, 2] == 2,
                )

                pcks.append(pck)

            all_pck_scores[annotations_dataframe_subset.index.tolist()] = pcks

            # OKS score
            gt_person_segments_areas = [
                gt_person_segments_area
                for gt_person_segments_area in annotations_dataframe_subset.loc[
                    :, gt_person_segments_area_column_names
                ].tolist()
            ]

            okss = best_oks_scores_for_gt_keypoints(
                pred_keypoints=pred_keypoints,
                gt_keypoints=gt_keypoints,
                gt_persona_segment_areas=gt_person_segments_areas,
                kpt_oks_sigmas=kpt_oks_sigmas,
            )
            all_oks_scores[annotations_dataframe_subset.index.tolist()] = okss

            pbar.update(1)

    results = {}
    for idx, pck, oks in zip(
        annotations_dataframe.index.tolist(), all_pck_scores, all_oks_scores
    ):
        results[idx] = {
            "percentage_correct_keypoints": float(pck),
            f"pck@{pck_thresholds[0] if len(pck_thresholds) == 1 else pck_thresholds}": float(
                pck
            ),
            "object_keypoint_similarity": float(oks),
        }
        for key in (
            "image_id",  # fhibe
            "subject_id",  # fhibe and coco
            "filepath",  # all
            "person_id",  # facet
            "filename",  # facet
            "annId",  # coco
            "uid_ori",  # coco
            "ImageID",  # open_images_miap
        ):
            if key in annotations_dataframe.columns:
                if isinstance(annotations_dataframe.iloc[idx][key], np.int64):
                    results[idx][key] = int(annotations_dataframe.iloc[idx][key])
                else:
                    results[idx][key] = annotations_dataframe.iloc[idx][key]
    save_json_file(filepath=save_json_filepath, data=results, indent=4)
    return results


def create_intersectional_results_table(
    all_pck_scores: Dict[int, Any],
    annotations_dataframe: pd.DataFrame,
    column_names: List[str],
    save_json_filepath: str,
) -> Dict[str, Any]:
    """Create keypoint estimation results table.

    Args:
        all_pck_scores (Dict[str, Any]): Dictionary containing results of whether a
            ground-truth bbox was detected.
        annotations_dataframe (pd.DataFrame): Dataframe containing information such as
            ground-truth bboxes.
        column_names (List[str]): List of column names to create demographic groups
            from.
        save_json_filepath (str): Filepath to save the results to.
    """
    combinations: List[Tuple[str, ...]] = []
    for r in range(1, len(column_names) + 1):
        combinations.extend(itertools.combinations(column_names, r))

    df_columns = []
    df_indices = ["Result", "Class_Size"]
    df_class_sizes = []
    df_results = []

    for column_combination in combinations:
        column_combination_list = list(column_combination)

        annotations_dataframe["GroupLabel"] = annotations_dataframe[
            column_combination_list
        ].apply(lambda row: ", ".join(row.values.astype(str)), axis=1)

        class_names, class_sizes = np.unique(
            annotations_dataframe["GroupLabel"], return_counts=True
        )

        results = []

        demo_res = {
            class_name: {"cum_sum": 0.0, "total": total}
            for class_name, total in zip(class_names, class_sizes)
        }

        for pck_score, class_name in zip(
            all_pck_scores.values(),
            annotations_dataframe["GroupLabel"].tolist(),
        ):
            demo_res[class_name]["cum_sum"] += float(
                pck_score["percentage_correct_keypoints"]
            )

        results.extend(
            [demo_res[k]["cum_sum"] / demo_res[k]["total"] for k in demo_res.keys()]
        )

        df_columns.extend(class_names.tolist())
        df_class_sizes.extend(class_sizes.tolist())
        df_results.extend(list(np.around(np.array(results), 2)))

    all_results_df = pd.DataFrame(
        data=[df_results, df_class_sizes],
        columns=df_columns,
        index=df_indices,
    )

    all_results_df.to_json(save_json_filepath)
    return all_results_df
