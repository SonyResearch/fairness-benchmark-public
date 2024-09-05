# Copyright (c) Sony AI Inc.
# All rights reserved.

import os
import mmcv
import click
import pandas as pd


from typing import Callable
import logging

from utility_evaluation.datasets.fhibe import FHIBEEval
from utility_evaluation.datasets.fhibe_face import FHIBEFaceEval
from utility_evaluation.datasets.coco_wholebody import COCOWholebodyEval
from utility_evaluation.datasets.widerface import WiderFaceEval
from utility_evaluation.datasets.bdd100k import BDD100kEval
from utility_evaluation.datasets.celeba_hq_mask import CelebAHQMaskEval
from utility_evaluation.datasets.celeba_hq import CelebAHQEval
from utility_evaluation.datasets.imdb_wiki import IMDBWikiEval
from utility_evaluation.datasets.lfw_attributes import LFWAttributesEval
from utility_evaluation.datasets.open_images_miap import OpenImagesMIAPEval
from utility_evaluation.datasets.facet import FacetEval

from utility_evaluation.common.utils import get_project_root

from utility_evaluation.tasks.eval_tasks import EVAL_TASKS
from utility_evaluation.common.constants import (
    MINI_DATASET_SIZE,
    DEFAULT_RANDOM_STATE,
)

from utility_evaluation.common.loggers import setup_logging


# This doesn't work yet.
# from utility_evaluation.tasks.face_hallucination.evaluate import (
#     face_hallucination_evaluation,
# )

setup_logging()
# TODO: Clean up and use only one version of MMCV.
mmcv_version = mmcv.__version__

logging.info(f"MMCV Version: {mmcv_version}")


def get_evaluation_API(
    dataset_name: str,
    data_dir: str,
    processed_data_dir: str,
    intersectional_column_names: list = None,
    age_buckets: bool = True,
    use_mini_dataset: bool = False,
) -> Callable:
    # Dataset base applies only to FHIBE.
    # We use several versions of FHIBE, including mini (200) and 2k.

    dataset_base = dataset_name
    if dataset_name.startswith("fhibe"):
        if "_crop" in dataset_name or "_align" in dataset_name:
            dataset_base = "fhibe_face"
        else:
            dataset_base = "fhibe"

    if dataset_name.startswith("coco"):
        # TODO: fix coco_wholebody saving name
        dataframe = pd.read_csv(
            os.path.join(processed_data_dir, "coco_2014", "coco.csv")
        )
    else:
        dataframe = pd.read_csv(
            os.path.join(processed_data_dir, dataset_name, f"{dataset_name}.csv")
        )

    if use_mini_dataset:
        dataframe = dataframe.sample(
            n=MINI_DATASET_SIZE,
            random_state=DEFAULT_RANDOM_STATE,
        ).reset_index()

    if dataset_base == "fhibe":
        evalAPI = FHIBEEval(
            dataframe=dataframe,
            age_buckets=age_buckets,
            intersectional_column_names=intersectional_column_names,
        )
        logging.info(f"FHIBE image_list={evalAPI.image_filelist}")
    elif dataset_base == "fhibe_face":
        evalAPI = FHIBEFaceEval(
            dataframe=dataframe,
            aligned="align" in dataset_name,
            data_dir=data_dir,
            processed_data_dir=processed_data_dir,
            age_buckets=age_buckets,
            intersectional_column_names=intersectional_column_names,
        )
        logging.info(f"FHIBE Face image_list={evalAPI.image_filelist}")
    elif dataset_name == "coco_wholebody" or dataset_name == "coco":
        annotations_path = os.path.join(
            data_dir, "coco_2014", "annotations", "instances_val2014.json"
        )

        evalAPI = COCOWholebodyEval(
            dataframe=dataframe,
            annotations_path=annotations_path,
            intersectional_column_names=intersectional_column_names,
        )
    elif dataset_name == "widerface":
        evalAPI = WiderFaceEval(
            dataframe=dataframe,
            intersectional_column_names=intersectional_column_names,
        )
    elif dataset_name == "bdd100k":
        evalAPI = BDD100kEval(
            dataframe=dataframe,
            intersectional_column_names=intersectional_column_names,
        )
    elif dataset_name == "celeba_hq_mask":
        evalAPI = CelebAHQMaskEval(
            dataframe=dataframe,
            aligned=True,
            data_dir=data_dir,
            processed_data_dir=processed_data_dir,
            intersectional_column_names=intersectional_column_names,
        )
    elif dataset_name == "celeba_hq":
        evalAPI = CelebAHQEval(
            dataframe=dataframe,
            aligned=True,
            data_dir=data_dir,
            processed_data_dir=processed_data_dir,
            intersectional_column_names=intersectional_column_names,
        )
    elif dataset_name == "imdb_wiki":
        evalAPI = IMDBWikiEval(
            dataframe=dataframe,
            aligned=False,
            data_dir=data_dir,
            processed_data_dir=processed_data_dir,
            intersectional_column_names=intersectional_column_names,
        )
    elif dataset_name == "lfw_attributes":
        evalAPI = LFWAttributesEval(
            dataframe=dataframe,
            aligned=False,
            data_dir=data_dir,
            processed_data_dir=processed_data_dir,
            intersectional_column_names=intersectional_column_names,
        )
    elif dataset_name == "open_images_miap":
        evalAPI = OpenImagesMIAPEval(
            dataframe=dataframe,
            masks_path=os.path.join(data_dir, dataset_name, "test_masks"),
            intersectional_column_names=intersectional_column_names,
        )
    elif dataset_name == "facet":
        evalAPI = FacetEval(dataframe=dataframe)
    else:
        raise NotImplementedError(f"{dataset_name} is not supported.")

    return evalAPI


@click.command()
@click.option(
    "-r",
    "--reuse-results",
    default=False,
    is_flag=True,
    help="Read results from file if these exist.",
)
@click.option(
    "-d",
    "--reuse-detections",
    default=False,
    is_flag=True,
    help="Read results from file if these exist.",
)
@click.option(
    "-t",
    "--tasks",
    multiple=True,
    default=list(EVAL_TASKS.keys()),
)
@click.option(
    "-m",
    "--mini",
    is_flag=True,
    default=False,
    help="Run on a small subset. Saves the results in results_mini subfolder.",
)
@click.option(
    "-d",
    "--datasets",
    multiple=True,
    default=[],
    help="Filter by dataset. Works with partial substrings",
)
def main(
    reuse_results: bool = False,
    reuse_detections: bool = False,
    tasks: list[str] = [],
    mini: bool = False,
    datasets: list[str] = [],
) -> None:
    # TODO: add the config variables in a config file
    # -- Configs -- #
    task_name = "person_detection"

    age_buckets = True
    # ------------- #
    logging.info(
        f"Run utility tasks: {tasks}. ({reuse_results = }, {reuse_detections = })"
    )

    project_root = get_project_root()

    data_dir = os.path.join("data", "raw")
    processed_data_dir = os.path.join("data", "processed")

    results_dir = os.path.join(project_root, "results")
    if mini:
        results_dir = os.path.join(results_dir, "mini")

    for task_name in tasks:
        if task_name not in EVAL_TASKS:
            logging.error(
                f"Task {task_name} not in the list of supported tasks. Skipping."
            )
            continue

        for dataset_name in EVAL_TASKS[task_name]["datasets"]:
            if datasets:
                keep_dataset = False
                for dataset_part in datasets:
                    if dataset_part in dataset_name:
                        keep_dataset = True
                if not keep_dataset:
                    continue

            evalAPI = get_evaluation_API(
                dataset_name=dataset_name,
                data_dir=data_dir,
                processed_data_dir=processed_data_dir,
                age_buckets=age_buckets,
                use_mini_dataset=mini,
            )

            if task_name == "person_detection":
                annotations_dataframe, img_filepaths, gt_column_name = (
                    evalAPI.prepare_person_detection()
                )
                other_args = {"gt_column_name": gt_column_name}
            elif task_name == "person_parsing":
                annotations_dataframe, img_filepaths, gt_column_name = (
                    evalAPI.prepare_person_parsing(toRLE=True)
                )
                other_args = {
                    "toRLE": True,
                    "gt_column_name": gt_column_name,
                }
            elif task_name == "keypoint_estimation":
                (
                    annotations_dataframe,
                    img_filepaths,
                    img_filepath_gt_bboxes,
                    gt_keypoint_column_name,
                    gt_face_bbox_column_name,
                    kpt_oks_sigmas,
                ) = evalAPI.prepare_keypoint_estimation()
                other_args = {
                    "img_filepath_gt_bboxes": img_filepath_gt_bboxes,
                    "gt_keypoint_column_name": gt_keypoint_column_name,
                    "gt_face_bbox_column_name": gt_face_bbox_column_name,
                    "kpt_oks_sigmas": kpt_oks_sigmas,
                }
            elif task_name == "face_detection":
                annotations_dataframe, img_filepaths, gt_column_name = (
                    evalAPI.prepare_face_detection()
                )
                other_args = {"gt_column_name": gt_column_name}
            elif task_name == "face_parsing":
                (
                    annotations_dataframe,
                    img_filepaths,
                    mask_filepaths,
                    prediction_change_map,
                ) = evalAPI.prepare_face_parsing()
                other_args = {
                    "mask_filepaths": mask_filepaths,
                    "prediction_change_map": prediction_change_map,
                }
            elif task_name == "face_encoding":
                annotations_dataframe, img_filepaths = evalAPI.prepare_face_encoding()
                other_args = {
                    "aligned": evalAPI.is_aligned,
                }
            elif task_name == "face_verification":
                # Hardcode to _aligned=False
                _aligned = evalAPI._aligned
                evalAPI._aligned = False

                annotations_dataframe, img_filepaths = (
                    evalAPI.prepare_face_verification()
                )
                other_args = {
                    "aligned": evalAPI.is_aligned,
                }

                # Revert hardcoding
                evalAPI._aligned = _aligned

            elif task_name == "face_hallucination":
                annotations_dataframe, img_filepaths = (
                    evalAPI.prepare_face_hallucination()
                )
                other_args = {
                    "aligned": evalAPI.is_aligned,
                }
            else:
                logging.error("Task not supported.")

            logging.info(f"Running task {task_name} for dataset {dataset_name}:")
            for model_name in EVAL_TASKS[task_name]["models"]:
                logging.info(
                    f"{task_name} - Evaluating dataset: {dataset_name} * model: {model_name}"
                )

                if "fhibe" in dataset_name:
                    dataset_dir = os.path.join(results_dir, task_name, dataset_name)
                    os.makedirs(dataset_dir, exist_ok=True)

                    with open(os.path.join(dataset_dir, "fhibe_version.txt"), "w") as f:
                        f.write(f"FHIBE Version: {evalAPI.image_filelist}")

                EVAL_TASKS[task_name]["eval_func"](
                    annotations_dataframe=annotations_dataframe.copy(deep=True),
                    model_name=model_name,
                    dataset_name=dataset_name,
                    img_filepaths=img_filepaths,
                    intersectional_column_names=evalAPI.intersectional_column_names,
                    results_dir=results_dir,
                    load_model_outputs_from_file=reuse_detections,
                    load_iou_threshold_results_from_file=reuse_results,
                    **other_args,
                )


if __name__ == "__main__":
    main()
