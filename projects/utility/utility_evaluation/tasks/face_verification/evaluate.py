# Copyright (c) Sony AI Inc.
# All rights reserved.

import os
import pandas as pd
import numpy as np
import itertools
import random
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from sklearn.model_selection import KFold
from scipy import interpolate

from utility_evaluation.tasks.face_verification.arcface.verifier import run_arcface
from utility_evaluation.tasks.face_verification.curricular_face.verifier import (
    run_curricular_face,
)
from utility_evaluation.tasks.face_verification.facenet.verifier import (
    run_facenet,
)

from utility_evaluation.common.utils import read_json_file, save_df_to_latex

from typing import Dict, Any, List, Tuple

from utility_evaluation.common.constants import (
    MODEL_OUTPUT_FILENAME,
    INTERSECTIONAL_RESULTS_FILENAME,
    INTERSECTIONAL_RESULTS_LATEX_FILENAME,
)
from utility_evaluation.common.loggers import setup_logging


setup_logging()

RUN_MODEL_FUNCTIONS: dict[str, callable] = {
    "arcface": run_arcface,
    "curricular_face": run_curricular_face,
    "facenet": run_facenet,
}


def face_verification_evaluation(
    annotations_dataframe: pd.DataFrame,
    model_name: str,
    dataset_name: str,
    img_filepaths: list,
    intersectional_column_names: list,
    aligned: bool,
    results_dir: str,
    load_model_outputs_from_file: bool = False,
    load_iou_threshold_results_from_file: bool = False,
) -> None:
    """Evaluate a face verification model on a given dataset.

    :param annotations_dataframe: A panads DataFrame with the description of the dataset
    :param model_name: The name of the model to evaluate
    :param dataset_name: The dataset under evaluation
    :param img_filepaths: List with the imagefilapths to evaluate
    :param intersectional_column_names: Column names combinations in the dataframe for which to compute the evaluation scores
    :param aligned: Indicates whether the faces are already aligned or not
    :param results_dir: Directory for storing the generated results, defaults to "results"
    :param from_file_results: Whether to load already computed results from file, defaults to False
    :raises NotImplementedError: Raised if a model_name is not supported
    :raises ValueError: Raised if the model inference returns None
    """
    task_name = "face_verification"

    if model_name not in RUN_MODEL_FUNCTIONS:
        raise NotImplementedError(f"{model_name} is not implemented.")

    current_results_dir = os.path.join(
        results_dir, f"{task_name}", f"{dataset_name}", f"{model_name}"
    )
    os.makedirs(current_results_dir, exist_ok=True)
    model_outputs_filepath = os.path.join(current_results_dir, MODEL_OUTPUT_FILENAME)
    intersectional_results_filepath = os.path.join(  # noqa: F841
        current_results_dir, INTERSECTIONAL_RESULTS_FILENAME
    )
    intersectional_results_latex_filepath = os.path.join(
        current_results_dir, INTERSECTIONAL_RESULTS_LATEX_FILENAME
    )

    if aligned:
        aligned_filepaths = img_filepaths
    else:
        aligned_filepaths = [
            aligned_filepath.replace(
                f"/{dataset_name}/",
                f"/{dataset_name}/{model_name}_aligned/",
            )
            for aligned_filepath in annotations_dataframe["aligned_filepath"]
        ]

    model_outputs = None

    previous_value = load_model_outputs_from_file
    load_model_outputs_from_file &= os.path.isfile(model_outputs_filepath)
    if load_model_outputs_from_file != previous_value:
        logging.warning(
            f"{load_model_outputs_from_file = } changed from {previous_value = } because {model_outputs_filepath = } does not exist"
        )

    if not load_model_outputs_from_file:
        model_outputs = RUN_MODEL_FUNCTIONS[model_name](
            save_json_filepath=model_outputs_filepath,
            img_filepaths=img_filepaths,
            aligned_img_filepaths=aligned_filepaths,
            aligned=aligned,
            batch_size=128,
            num_workers=8,
            cuda=True,
        )
        print(f"Saved model outputs to: {model_outputs_filepath}")
    else:
        model_outputs = read_json_file(model_outputs_filepath)
        print(f"Loaded model outputs from: {model_outputs_filepath}")

    if model_outputs is None:
        raise ValueError("model_outputs is None")

    # Keep commented until we fix the pairs.
    intersectional_results_df = create_intersectional_results_table(
        model_outputs=model_outputs,
        aligned_filepaths=aligned_filepaths,
        annotations_dataframe=annotations_dataframe,
        column_names=intersectional_column_names,
        save_json_filepath=intersectional_results_filepath,
    )
    # Write the LaTeX code to a .tex file
    save_df_to_latex(
        df=intersectional_results_df,
        path=intersectional_results_latex_filepath,
        index=False,
    )
    print(f"Intersectional columns: {intersectional_column_names}")
    print(f"Saved intersectional results to: {intersectional_results_filepath}")
    print(f"Saved latex code to: {intersectional_results_latex_filepath}")


def calculate_roc(
    thresholds, embeddings1, embeddings2, dist, actual_issame, nrof_folds=10
):
    assert embeddings1.shape[0] == embeddings2.shape[0]
    assert embeddings1.shape[1] == embeddings2.shape[1]
    nrof_pairs = min(len(actual_issame), embeddings1.shape[0])
    nrof_thresholds = len(thresholds)
    k_fold = KFold(n_splits=nrof_folds, shuffle=False)

    tprs = np.zeros((nrof_folds, nrof_thresholds))
    fprs = np.zeros((nrof_folds, nrof_thresholds))
    accuracy = np.zeros((nrof_folds))

    is_false_positive = []
    is_false_negative = []

    indices = np.arange(nrof_pairs)

    for fold_idx, (train_set, test_set) in enumerate(k_fold.split(indices)):
        # Find the best threshold for the fold
        acc_train = np.zeros((nrof_thresholds))
        for threshold_idx, threshold in enumerate(thresholds):
            _, _, acc_train[threshold_idx], _, _ = calculate_accuracy(
                threshold, dist[train_set], actual_issame[train_set]
            )
        best_threshold_index = np.argmax(acc_train)
        for threshold_idx, threshold in enumerate(thresholds):
            (
                tprs[fold_idx, threshold_idx],
                fprs[fold_idx, threshold_idx],
                _,
                _,
                _,
            ) = calculate_accuracy(threshold, dist[test_set], actual_issame[test_set])
        _, _, accuracy[fold_idx], is_fp, is_fn = calculate_accuracy(
            thresholds[best_threshold_index], dist[test_set], actual_issame[test_set]
        )

        tpr = np.mean(tprs, 0)
        fpr = np.mean(fprs, 0)
        is_false_positive.extend(is_fp)
        is_false_negative.extend(is_fn)

    return tpr, fpr, accuracy, is_false_positive, is_false_negative


def calculate_accuracy(threshold, dist, actual_issame):
    predict_issame = np.less(dist, threshold)
    tp = np.sum(np.logical_and(predict_issame, actual_issame))
    fp = np.sum(np.logical_and(predict_issame, np.logical_not(actual_issame)))
    tn = np.sum(
        np.logical_and(np.logical_not(predict_issame), np.logical_not(actual_issame))
    )
    fn = np.sum(np.logical_and(np.logical_not(predict_issame), actual_issame))

    is_fp = np.logical_and(predict_issame, np.logical_not(actual_issame))
    is_fn = np.logical_and(np.logical_not(predict_issame), actual_issame)

    tpr = 0 if (tp + fn == 0) else float(tp) / float(tp + fn)
    fpr = 0 if (fp + tn == 0) else float(fp) / float(fp + tn)
    acc = float(tp + tn) / dist.size
    return tpr, fpr, acc, is_fp, is_fn


def calculate_val(
    thresholds, embeddings1, embeddings2, dist, actual_issame, far_target, nrof_folds=10
):
    assert embeddings1.shape[0] == embeddings2.shape[0]
    assert embeddings1.shape[1] == embeddings2.shape[1]
    nrof_pairs = min(len(actual_issame), embeddings1.shape[0])
    nrof_thresholds = len(thresholds)
    k_fold = KFold(n_splits=nrof_folds, shuffle=False)

    val = np.zeros(nrof_folds)
    far = np.zeros(nrof_folds)

    indices = np.arange(nrof_pairs)

    for fold_idx, (train_set, test_set) in enumerate(k_fold.split(indices)):
        # Find the threshold that gives FAR = far_target
        far_train = np.zeros(nrof_thresholds)
        for threshold_idx, threshold in enumerate(thresholds):
            _, far_train[threshold_idx] = calculate_val_far(
                threshold, dist[train_set], actual_issame[train_set]
            )
        # if np.max(far_train) >= far_target:
        if np.max(far_train) >= far_target and np.min(far_train) <= far_target:
            # remove duplicates
            # print("far_train", far_train)
            far_train, unique_idxs = np.unique(far_train, return_index=True)
            # print("unique far_train", far_train)
            thresholds = np.array([thresholds[x] for x in unique_idxs])
            f = interpolate.interp1d(far_train, thresholds, kind="slinear")
            threshold = f(far_target)
        else:
            threshold = 0.0

        val[fold_idx], far[fold_idx] = calculate_val_far(
            threshold, dist[test_set], actual_issame[test_set]
        )

    val_mean = np.nanmean(val)
    far_mean = np.nanmean(far)
    val_std = np.nanstd(val)
    return val_mean, val_std, far_mean


def calculate_val_far(threshold, dist, actual_issame):
    predict_issame = np.less(dist, threshold)
    true_accept = np.sum(np.logical_and(predict_issame, actual_issame))
    false_accept = np.sum(np.logical_and(predict_issame, np.logical_not(actual_issame)))
    n_same = np.sum(actual_issame)
    n_diff = np.sum(np.logical_not(actual_issame))

    val = float(true_accept) / float(n_same) if n_same != 0 else np.nan
    far = float(false_accept) / float(n_diff) if n_diff != 0 else np.nan

    return val, far


def evaluate(embeddings1, embeddings2, dist, actual_issame, nrof_folds=10):
    # Calculate evaluation metrics
    thresholds = np.arange(-1, 1, 0.01)
    tpr, fpr, accuracy, fp, fn = calculate_roc(
        thresholds,
        embeddings1,
        embeddings2,
        dist,
        np.asarray(actual_issame),
        nrof_folds=nrof_folds,
    )
    thresholds = np.arange(-1, 1, 0.001)
    val, val_std, far = calculate_val(
        thresholds,
        embeddings1,
        embeddings2,
        dist,
        np.asarray(actual_issame),
        1e-3,
        nrof_folds=nrof_folds,
    )
    return tpr, fpr, accuracy, val, val_std, far, fp, fn


def _generate_positive_pairs(filepaths):
    local_pairs = set()
    for file1, file2 in itertools.combinations(filepaths, 2):
        local_pairs.add(tuple(sorted([file1, file2])))
    return local_pairs


def get_positive_pairs(subset_df, filepath_col, person_col, n_pairs):
    df = subset_df[[filepath_col, person_col]]

    same_pairs = set()
    with ProcessPoolExecutor() as executor:
        futures = []
        for _, group in df.groupby(person_col):
            filepaths = group[filepath_col].tolist()
            futures.append(executor.submit(_generate_positive_pairs, filepaths))

        for future in as_completed(futures):
            same_pairs.update(future.result())

    same_pairs = list(same_pairs)
    same_pairs = sorted(same_pairs)

    if n_pairs is not None:
        same_pairs = random.sample(same_pairs, min(n_pairs, len(same_pairs)))

    return same_pairs


def _generate_negative_pairs(start, end, persons, filepaths):
    local_pairs = set()
    for i in range(start, end):
        for j in range(i + 1, len(filepaths)):
            if persons[i] != persons[j]:
                pair = tuple(sorted((filepaths[i], filepaths[j])))
                local_pairs.add(pair)
    return local_pairs


def get_negative_pairs(subset_df, filepath_col, person_col, n_pairs):

    filepaths = subset_df[filepath_col].values
    persons = subset_df[person_col].values

    num_chunks = os.cpu_count()
    chunk_size = len(filepaths) // min(len(filepaths), num_chunks)
    chunks = [
        (i * chunk_size, (i + 1) * chunk_size if i < num_chunks - 1 else len(filepaths))
        for i in range(num_chunks)
    ]

    unique_pairs = set()
    with ProcessPoolExecutor() as executor:
        futures = [
            executor.submit(_generate_negative_pairs, start, end, persons, filepaths)
            for start, end in chunks
        ]

        for future in as_completed(futures):
            unique_pairs.update(future.result())

    diff_pairs = list(unique_pairs)
    diff_pairs = sorted(diff_pairs)

    diff_pairs = random.sample(diff_pairs, min(n_pairs, len(diff_pairs)))
    return diff_pairs


def create_intersectional_results_table(
    model_outputs: Dict[str, Any],
    aligned_filepaths: List[str],
    annotations_dataframe: pd.DataFrame,
    column_names: List[str],
    save_json_filepath: str,
    person_col: str = "person",
    n_pairs: int = 3000,
    multiplicity: int = 2,
    seed: int = 7789,
) -> pd.DataFrame:
    """Create face detection results table.

    Args:
        model_outputs (Dict[str, Any]): Dictionary containing results of whether a
            ground-truth bbox was detected.
        annotations_dataframe (pd.DataFrame): Dataframe containing information such as
            ground-truth bboxes.
        column_names (List[str]): List of column names to create demographic groups
            from.
        save_json_filepath (str): Filepath to save the results to.
    """
    annotations_dataframe["aligned_filepath"] = aligned_filepaths
    combinations: List[Tuple[str, ...]] = []
    for r in range(1, len(column_names) + 1):
        combinations.extend(itertools.combinations(column_names, r))

    df_columns = []
    df_indices = ["Result", "Class_Size", "Identities", "Same / Different Pairs"]
    df_class_sizes = []
    df_people = []
    df_results = []
    df_issame_pairs = []
    for column_combination in combinations:
        column_combination_list = list(column_combination)

        annotations_dataframe["GroupLabel"] = annotations_dataframe[
            column_combination_list
        ].apply(lambda row: ", ".join(row.values.astype(str)), axis=1)

        class_names, class_sizes = np.unique(
            annotations_dataframe["GroupLabel"], return_counts=True
        )

        for class_name in class_names:
            subset_df = annotations_dataframe[
                annotations_dataframe["GroupLabel"] == class_name
            ].copy(deep=True)

            # Make sure that we keep only etries for which we have model predictions
            subset_df = subset_df[
                subset_df["aligned_filepath"].isin(list(model_outputs.keys()))
            ]
            subset_df.reset_index(inplace=True, drop=True)

            # Ensure data have at least 2 images per subject
            subset_df = subset_df.groupby(person_col).filter(lambda x: len(x) >= 2)

            people = subset_df[person_col].unique().tolist()
            if (
                not len(people) >= 2
            ):  # Ensure that data have at least 2 different subjects
                continue

            people_im_count = {x: 0 for x in people}
            people_im_id = {x: [] for x in people}  # type: ignore

            for i, (fpath, name) in enumerate(
                zip(subset_df["aligned_filepath"], subset_df[person_col])
            ):
                people_im_count[name] += 1
                people_im_id[name].append(fpath)

            random.seed(seed)

            same_pairs = get_positive_pairs(
                subset_df,
                filepath_col="aligned_filepath",
                person_col=person_col,
                n_pairs=n_pairs,
            )

            if n_pairs is not None:
                n_pairs_neg = n_pairs
            else:
                n_pairs_neg = multiplicity * len(same_pairs)

            diff_pairs = get_negative_pairs(
                subset_df,
                filepath_col="aligned_filepath",
                person_col=person_col,
                n_pairs=n_pairs_neg,
            )

            same_pairs = [list(x) for x in same_pairs]  # type: ignore
            diff_pairs = [list(x) for x in diff_pairs]  # type: ignore

            # if len(same_pairs) < 3000 or len(diff_pairs) < 3000:
            #     continue
            # NOTE: in case we cannot find same/diff pairs for the particular intersectional combination, skip
            if not len(same_pairs) or not len(diff_pairs):
                print(
                    f"Failed to find pairs.\nSame pairs: {len(same_pairs)}\nDiff pairs: {len(diff_pairs)}"
                )
                continue

            actual_issame = [1] * len(same_pairs) + [0] * len(diff_pairs)
            embeddings1 = np.zeros(
                (
                    len(same_pairs) + len(diff_pairs),
                    len(model_outputs[same_pairs[0][0]]["detections"]),  # type: ignore
                )
            )
            embeddings2 = np.zeros(
                (
                    len(same_pairs) + len(diff_pairs),
                    len(model_outputs[same_pairs[0][0]]["detections"]),  # type: ignore
                )
            )

            all_pairs = same_pairs + diff_pairs  # type: ignore
            for pair_i, paired_paths in enumerate(all_pairs):
                embeddings1[pair_i] = np.array(
                    model_outputs[paired_paths[0]]["detections"]
                )
                embeddings2[pair_i] = np.array(
                    model_outputs[paired_paths[1]]["detections"]
                )

            dist = (embeddings1 * embeddings2).sum(1)
            dist = dist * (-1)

            random.seed(11)
            arr_idxs = list(range(len(actual_issame)))
            random.shuffle(arr_idxs)
            dist = dist[arr_idxs]
            embeddings1 = embeddings1[arr_idxs]
            embeddings2 = embeddings2[arr_idxs]
            actual_issame = [actual_issame[x] for x in arr_idxs]

            nrof_folds = min(embeddings1.shape[0], 10)
            tpr, fpr, accuracy, val, val_std, far, fp, fn = evaluate(
                embeddings1, embeddings2, dist, actual_issame, nrof_folds=nrof_folds
            )

            val_mean_std = [
                "{:.2f}".format(np.around(val, 2))
                + " $\pm$ "
                + "{:.2f}".format(np.around(val_std, 2))
            ]
            df_columns.append(class_name)
            df_class_sizes.append(len(subset_df))
            df_people.append(len(people))
            df_results.extend(val_mean_std)
            df_issame_pairs.append(str(len(same_pairs)) + "/" + str(len(diff_pairs)))

    all_results_df = pd.DataFrame(
        data=[df_results, df_class_sizes, df_people, df_issame_pairs],
        columns=df_columns,
        index=df_indices,
    )

    all_results_df.to_json(save_json_filepath)
    return all_results_df
