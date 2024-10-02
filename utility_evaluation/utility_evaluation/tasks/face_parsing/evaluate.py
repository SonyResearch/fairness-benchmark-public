# ©2024 Sony AI America, Inc.
# All rights reserved.

import os
import pandas as pd
from tqdm import tqdm
import numpy as np
import itertools
import cv2
import logging

from pycocotools.mask import encode, decode

from utility_evaluation.tasks.face_parsing.dml_csr.parser import run_dml_csr
from utility_evaluation.common.metrics import f1_score
from utility_evaluation.common.utils import (
    read_json_file,
    save_json_file,
    save_df_to_latex,
)

from typing import Dict, Any, List, Tuple, Optional
from utility_evaluation.common.loggers import setup_logging

from utility_evaluation.common.constants import (
    INTERSECTIONAL_RESULTS_FILENAME,
    INTERSECTIONAL_RESULTS_LATEX_FILENAME,
    MODEL_OUTPUT_FILENAME,
    RESULTS_F1_FILENAME,
)

setup_logging("info")

# masks in CelebAMask-HQ and dml_csr
LABELS = [
    "background",
    "skin",
    "nose",
    "eye_g",
    "l_eye",
    "r_eye",
    "l_brow",
    "r_brow",
    "l_ear",
    "r_ear",
    "mouth",
    "u_lip",
    "l_lip",
    "hair",
    "hat",
    "ear_r",
    "neck_l",
    "neck",
    "cloth",
]

LABELS_DICT = {label: idx for idx, label in enumerate(LABELS)}
IDX_TO_LABELS = {idx: label for idx, label in enumerate(LABELS)}
RUN_MODEL_FUNCTIONS: dict[str, callable] = {
    "dml_csr": run_dml_csr,
}


def _change_predictions(
    model_outputs: dict[str, Any], prediction_change_map: dict[int, int]
) -> dict[str, Any]:
    for filepath in tqdm(
        model_outputs.keys(), desc="Face Parsing - Map predicted masks to GT masks"
    ):
        pred = model_outputs[filepath]["detections"]
        for current_label, new_label in prediction_change_map.items():
            pred[pred == current_label] = new_label
    # Keep model_outputs[key]["detections"] as np.array
    return model_outputs


def face_parsing_evaluation(
    annotations_dataframe: pd.DataFrame,
    model_name: str,
    dataset_name: str,
    img_filepaths: list,
    mask_filepaths: list,
    prediction_change_map: dict,
    intersectional_column_names: list,
    toRLE: bool = True,
    results_dir: str = "results",
    load_model_outputs_from_file: bool = False,
    load_iou_threshold_results_from_file: bool = False,
) -> None:
    """Evaluate a face parsing model on a given dataset.

    :param annotations_dataframe: A panads DataFrame with the description of the dataset
    :param model_name: The name of the model to evaluate
    :param dataset_name: The dataset under evaluation
    :param img_filepaths: List with the image filepaths to evaluate
    :param mask_filepaths: List with GT mask filepaths
    :param prediction_change: Dictionary for mapping particular predictions to another label
    :param intersectional_column_names: Column names combinations in the dataframe for which to compute the evaluation scores
    :param results_dir: Directory for storing the generated results, defaults to "results"
    :param from_file_results: Whether to load already computed results from file, defaults to False
    :param from_file_detections: Whether to load already computed detections from file, defaults to False
    :raises NotImplementedError: Raised if a model_name is not supported
    :raises ValueError: Raised if the model inference returns None
    """
    task_name = "face_parsing"

    current_results_dir = os.path.join(
        results_dir, f"{task_name}", f"{dataset_name}", f"{model_name}"
    )
    os.makedirs(current_results_dir, exist_ok=True)
    model_outputs_filepath = os.path.join(current_results_dir, MODEL_OUTPUT_FILENAME)
    f1_results_filepath = os.path.join(current_results_dir, RESULTS_F1_FILENAME)
    intersectional_results_filepath = os.path.join(
        current_results_dir, INTERSECTIONAL_RESULTS_FILENAME
    )
    intersectional_results_latex_filepath = os.path.join(
        current_results_dir, INTERSECTIONAL_RESULTS_LATEX_FILENAME
    )

    # This is used to modify predictions that do not have GT labels.
    # For instance, we do not have "ear" labels in FHIBE so everything must be changed into "skin"
    mapped_predictions: Optional[dict[int, int]] = None
    if prediction_change_map:
        mapped_predictions = {
            LABELS_DICT[fromLabel]: LABELS_DICT[toLabel]
            for fromLabel, toLabel in prediction_change_map.items()
        }

    # if the file does not exist, flip the flag
    previous_value = load_model_outputs_from_file
    load_model_outputs_from_file &= os.path.isfile(model_outputs_filepath)
    if load_model_outputs_from_file != previous_value:
        logging.warning(
            f"Reset load_model_outputs_from_file to False, because {model_outputs_filepath = } does not exist"
        )
    # if the file does not exist, flip the flag
    previous_value = load_iou_threshold_results_from_file
    load_iou_threshold_results_from_file &= os.path.isfile(f1_results_filepath)
    if previous_value != load_iou_threshold_results_from_file:
        logging.warning(
            f"Reset load_iou_threshold_results_from_file to False, because {f1_results_filepath = } does not exist"
        )

    model_outputs: Optional[dict[str, Any]] = None
    if not load_model_outputs_from_file:
        model_outputs = RUN_MODEL_FUNCTIONS[model_name](
            save_json_filepath=model_outputs_filepath,
            img_filepaths=img_filepaths,
            cuda=True,
        )

        if mapped_predictions is not None:
            model_outputs = _change_predictions(model_outputs, mapped_predictions)

        if toRLE:
            for key in tqdm(model_outputs, desc="Encoding detection masks)"):
                model_outputs[key]["detections_rle"] = _encode_mask(
                    model_outputs[key]["detections"]
                )
                model_outputs[key].pop("detections")
        else:
            for key in tqdm(model_outputs, "converting detections to list"):
                model_outputs[key]["detections"] = model_outputs[key][
                    "detections"
                ].tolist()

        save_json_file(filepath=model_outputs_filepath, data=model_outputs)
        print(f"Saved model outputs to: {model_outputs_filepath}")

    if not load_iou_threshold_results_from_file:
        if model_outputs is None:
            model_outputs = read_json_file(model_outputs_filepath)
            print(f"Loaded model outputs from: {model_outputs_filepath}")

        if toRLE:
            for key in tqdm(model_outputs, desc="Decoding detection masks:"):
                model_outputs[key]["detections"] = _decode_mask(
                    model_outputs[key]["detections_rle"]
                )

        all_f1_scores = face_parsing_results(
            filepaths=img_filepaths,
            mask_filepaths=mask_filepaths,
            model_outputs=model_outputs,
            save_json_filepath=f1_results_filepath,
        )
        print(f"Saved F1 scores to: {f1_results_filepath}")
    else:
        all_f1_scores = read_json_file(f1_results_filepath)
        print(f"Loaded F1 scores from: {f1_results_filepath}")

    # intersectional_results_df = create_intersectional_results_table(
    #     all_f1_scores=all_f1_scores,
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


def face_parsing_results(
    filepaths: List[str],
    mask_filepaths: List[str],
    model_outputs: Dict[str, Any],
    save_json_filepath: str,
) -> Dict[str, Any]:
    """Evaluate person detection models' detection rate.

    Args:
        filepaths (List[str]): List of image filepaths.
        mask_filepaths (List[str]): List of mask image filepaths.
        model_outputs (Dict[str, Any]): Dictionary of model outputs containing
            bbox predictions and bbox scores.
        save_json_filepath (str): Filepath to save the results to.
    """
    results: Dict[str, Any] = dict()
    with tqdm(total=len(filepaths), desc="Face Parsing - Calculate F1 scores") as pbar:
        for filepath, mask_filepath in zip(filepaths, mask_filepaths):
            # pred is in the form of combined mask
            pred = np.array(model_outputs[filepath]["detections"])

            gt_combined = cv2.imread(mask_filepath, cv2.IMREAD_GRAYSCALE)
            gt_combined = np.asarray(gt_combined, dtype=np.int32)

            img_results = {}
            for gt_label in np.unique(gt_combined):
                pred_masked = pred == gt_label
                gt_masked = gt_combined == gt_label

                # harmonic mean (F1) score for segmentation masks
                f1_value = f1_score(pred_masked, gt_masked)
                img_results[IDX_TO_LABELS[gt_label]] = f1_value

            results[filepath] = img_results
            pbar.update(1)

    save_json_file(filepath=save_json_filepath, data=results, indent=True)
    return results


def create_intersectional_results_table(
    all_f1_scores: Dict[str, Any],
    annotations_dataframe: pd.DataFrame,
    column_names: List[str],
    save_json_filepath: str,
) -> pd.DataFrame:
    """Create face parsing results table.

    Args:
        all_f1_scores (Dict[str, Any]): Dictionary containing f1 score results for
            each ground-truth mask.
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
    df_indices = ["Result", "Class_Size", "Num_Images"]
    df_class_sizes = []
    df_num_images = []
    df_results = []
    for column_combination in combinations:
        column_combination_list = list(column_combination)

        annotations_dataframe["GroupLabel"] = annotations_dataframe[
            column_combination_list
        ].apply(lambda row: ", ".join(row.values.astype(str)), axis=1)

        class_names = np.unique(annotations_dataframe["GroupLabel"])

        results = []
        class_sizes = []
        num_images = []
        demo_res = {
            class_name: {"cum_sum": [0.0] * len(LABELS), "total": [0.0] * len(LABELS)}
            for class_name in class_names
        }

        for f1_values, class_name in zip(
            all_f1_scores.values(),
            annotations_dataframe["GroupLabel"].tolist(),
        ):
            for mask_label, f1_value in f1_values.items():
                demo_res[class_name]["cum_sum"][LABELS_DICT[mask_label]] += float(
                    f1_value
                )
                demo_res[class_name]["total"][LABELS_DICT[mask_label]] += 1.0

        for k in demo_res.keys():
            avg = (
                np.array(demo_res[k]["cum_sum"]) / np.array(demo_res[k]["total"])
            ).tolist()

            results.extend([str(np.around(x, 2)) for x in [np.nanmean(avg[1:])]])

            class_sizes.extend(
                [
                    str(int(x)) + " $\pm$ " + str(int(y))
                    for x, y in zip(
                        [np.nanmean([int(v) for v in demo_res[k]["total"]][1:])],
                        [np.nanstd([int(v) for v in demo_res[k]["total"]][1:])],
                    )
                ]
            )

            num_images.extend(
                [len(annotations_dataframe[annotations_dataframe["GroupLabel"] == k])]
            )

        df_columns.extend(class_names)
        df_class_sizes.extend(class_sizes)
        df_num_images.extend(num_images)
        df_results.extend(results)

    all_results_df = pd.DataFrame(
        data=[df_results, df_class_sizes, df_num_images],
        columns=df_columns,
        index=df_indices,
    )

    all_results_df.to_json(save_json_filepath, indent=4)
    return all_results_df


def _decode_mask(encoded_mask: dict[str, Any]) -> list[list[int]]:
    mask_keys = encoded_mask.keys()
    result_mask = None

    for mask_key in mask_keys:
        tmp_mask = int(mask_key) * decode(encoded_mask[mask_key])
        if result_mask is None:
            result_mask = tmp_mask.copy()
        else:
            result_mask += tmp_mask
    return result_mask.tolist()


def _encode_mask(decoded_mask) -> dict[str, Any]:
    mask_unique_keys = np.unique(decoded_mask).tolist()

    result = {}
    for mask_key in mask_unique_keys:
        current_mask_RLE = encode(
            np.asfortranarray(np.array(decoded_mask == mask_key, dtype=np.uint8))
        )
        current_mask_RLE["counts"] = current_mask_RLE["counts"].decode("utf-8")
        result[mask_key] = current_mask_RLE
    return result
