# ©2024 Sony AI America, Inc.
# All rights reserved.

import os
import re
import json
import random
import itertools
import numpy as np
import pandas as pd
from scipy import interpolate

from sklearn.model_selection import KFold
from concurrent.futures import ProcessPoolExecutor

ANCESTRY_SUBREGION_TO_REGION = {
    "Northern Africa": "Africa",
    "Eastern Africa": "Africa",
    "Middle Africa": "Africa",
    "Southern Africa": "Africa",
    "Western Africa": "Africa",
    "Caribbean": "Americas",
    "Central America": "Americas",
    "South America": "Americas",
    "Northern America": "Americas",
    "Central Asia": "Asia",
    "Eastern Asia": "Asia",
    "South-eastern Asia": "Asia",
    "Southern Asia": "Asia",
    "Western Asia": "Asia",
    "Eastern Europe": "Europe",
    "Northern Europe": "Europe",
    "Southern Europe": "Europe",
    "Western Europe": "Europe",
    "Australia and New Zealand": "Oceania",
    "Melanesia": "Oceania",
    "Micronesia": "Oceania",
    "Polynesia": "Oceania",
}


MODELS_CLEAN = {
    "simple_baseline": "PoseResNet",
    "hrnet": "HRNet",
    "vit_pose": "ViTPose",
    "detr": "DETR",
    "faster_rcnn": "Faster R-CNN",
    "deformable_detr": "Deformable DETR",
    "ddod": "DDOD",
    "mask2former": "Mask2Former",
    "cascade_mask_rcnn": "Cascade Mask R-CNN",
    "mask_rcnn": "Mask R-CNN",
    "mtcnn": "MTCNN",
    "retina_face": "RetinaFace",
    "dml_csr": "DML CSR",
    "facenet": "FaceNet",
    "arcface": "ArcFace",
    "curricular_face": "CurricularFace",
    "restyle_e4e": "ReStyle (e4e)",
    "restyle_psp": "ReStyle (pSp)",
    "gfpgan": "GFPGAN",
    "gpen": "GPEN",
}


fhibe_tasks = {
    "keypoint_estimation": {"models": ["simple_baseline", "hrnet", "vit_pose"]},
    "person_detection": {"models": ["detr", "faster_rcnn", "deformable_detr", "ddod"]},
    "person_parsing": {"models": ["mask2former", "cascade_mask_rcnn", "mask_rcnn"]},
    "face_detection": {"models": ["mtcnn", "retina_face"]},
}


fhibe_face_tasks = {
    "face_parsing": {"models": ["dml_csr"]},
    "face_encoding": {"models": ["restyle_e4e", "restyle_psp"]},
    "face_hallucination": {"models": ["gfpgan", "gpen"]},
}


face_verification_models = ["facenet", "arcface", "curricular_face"]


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


def calculate_val_far(threshold, dist, actual_issame):
    predict_issame = np.less(dist, threshold)
    true_accept = np.sum(np.logical_and(predict_issame, actual_issame))
    false_accept = np.sum(np.logical_and(predict_issame, np.logical_not(actual_issame)))
    n_same = np.sum(actual_issame)
    n_diff = np.sum(np.logical_not(actual_issame))

    val = float(true_accept) / float(n_same) if n_same != 0 else np.nan
    far = float(false_accept) / float(n_diff) if n_diff != 0 else np.nan

    return val, far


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


def remove_duplicated_pairs(lst):
    seen = set()
    result = []
    for inner in lst:
        for item in inner:
            if item not in seen:
                seen.add(item)
                result.append(item)
    return result


def _generate_positive_pairs(filepaths):
    local_pairs = []
    for file1, file2 in itertools.combinations(filepaths, 2):
        local_pairs.append(tuple(sorted([file1, file2])))
    return local_pairs


def get_positive_pairs(subset_df, filepath_col, person_col, n_pairs):
    df = subset_df[[filepath_col, person_col]]

    same_pairs = []
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
        futures = []
        for _, group in df.groupby(person_col, sort=False):
            filepaths = group[filepath_col].tolist()
            futures.append(executor.submit(_generate_positive_pairs, filepaths))

        for future in futures:
            same_pairs.append(future.result())

    same_pairs = remove_duplicated_pairs(same_pairs)
    if n_pairs is not None:
        same_pairs = random.sample(same_pairs, min(n_pairs, len(same_pairs)))

    return same_pairs


def _generate_negative_pairs(start, end, persons, filepaths):
    local_pairs = []
    for i in range(start, end):
        for j in range(i + 1, len(filepaths)):
            if persons[i] != persons[j]:
                pair = tuple(sorted((filepaths[i], filepaths[j])))
                local_pairs.append(pair)
    return local_pairs


def get_negative_pairs(subset_df, filepath_col, person_col, n_pairs):

    filepaths = subset_df[filepath_col].values
    persons = subset_df[person_col].values

    num_chunks = os.cpu_count() - 2
    chunk_size = len(filepaths) // min(len(filepaths), num_chunks)
    chunks = [
        (i * chunk_size, (i + 1) * chunk_size if i < num_chunks - 1 else len(filepaths))
        for i in range(num_chunks)
    ]

    unique_pairs = []
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
        futures = [
            executor.submit(_generate_negative_pairs, start, end, persons, filepaths)
            for start, end in chunks
        ]

        for future in futures:
            unique_pairs.append(future.result())

    diff_pairs = remove_duplicated_pairs(unique_pairs)
    diff_pairs = random.sample(diff_pairs, min(n_pairs, len(diff_pairs)))
    return diff_pairs


def face_verification_results(
    model_outputs,
    aligned_filepaths,
    annotations_dataframe,
    combinations=None,
    person_col: str = "subject_id",
    save_json_filepath=None,
    n_pairs: int = None,
    multiplicity: int = 2,
    seed: int = 7789,
) -> pd.DataFrame:

    annotations_dataframe["aligned_filepath"] = aligned_filepaths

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
            subset_df = subset_df[
                subset_df.groupby(person_col, sort=False)[person_col].transform("count")
                >= 2
            ]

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

    if save_json_filepath:
        all_results_df.to_json(save_json_filepath)

    return all_results_df


def compute_age_buckets(x):

    if x >= 18 and x <= 29:
        return "[18, 29]"
    elif x >= 30 and x <= 39:
        return "[30, 39]"
    elif x >= 40 and x <= 49:
        return "[40, 49]"
    elif x >= 50 and x <= 59:
        return "[50, 59]"
    elif x >= 60:
        return "[60, +]"
    else:
        raise ValueError(f"Age {x} is not a valid age")


def convert_Fitzpatrick_tone(x):

    tone_map = {
        0: "Type VI",
        1: "Type V",
        2: "Type IV",
        3: "Type III",
        4: "Type II",
        5: "Type I",
    }

    scale = int(x.split(". ")[0])
    return tone_map[scale]


def extend_ancestry(df_ori):

    df = df_ori.copy(deep=True)
    df["ancestry"] = df["ancestry"].apply(eval)

    df_extended = []
    for _, row in df.iterrows():
        for ancestry in row["ancestry"]:
            df_extended.append(row.copy(deep=True))
            anc = ancestry.split(". ")[-1]
            if anc in ANCESTRY_SUBREGION_TO_REGION:
                df_extended[-1]["ancestry_region"] = ANCESTRY_SUBREGION_TO_REGION[anc]
            else:
                df_extended[-1]["ancestry_region"] = anc

    df_extended = pd.DataFrame(df_extended)
    df_extended.drop_duplicates(
        subset=["image_id", "subject_id", "ancestry_region"], inplace=True
    )
    df_extended.reset_index(drop=True, inplace=True)
    return df_extended


def extend_pronoun(df_ori):

    df = df_ori.copy(deep=True)
    df["pronoun"] = df["pronoun"].apply(eval)

    df_extended = []
    for _, row in df.iterrows():
        for pronoun in row["pronoun"]:
            df_extended.append(row.copy(deep=True))
            pron = pronoun.split(". ")[-1]
            df_extended[-1]["pronoun"] = pron
    return pd.DataFrame(df_extended)


def main(root, fhibe, fhibe_face):

    # Create age buckets
    fhibe["age_buckets"] = fhibe["age"].apply(compute_age_buckets)
    fhibe_face["age_buckets"] = fhibe_face["age"].apply(compute_age_buckets)

    # Convert Fitzpatrick skin tone
    fhibe["skin_tone_Fitz"] = fhibe["apparent_skin_color"].apply(
        convert_Fitzpatrick_tone
    )
    fhibe_face["skin_tone_Fitz"] = fhibe_face["apparent_skin_color"].apply(
        convert_Fitzpatrick_tone
    )

    # Extend multiple ancestry regions
    fhibe_ext_ancestry = extend_ancestry(fhibe)
    fhibe_face_ext_ancestry = extend_ancestry(fhibe_face)

    # Extend multiple pronouns
    fhibe_ext_pronoun = extend_pronoun(fhibe)
    fhibe_face_ext_pronoun = extend_pronoun(fhibe_face)

    # Keep only particular pronouns for evaluation
    fhibe_ext_pronoun = fhibe_ext_pronoun[
        fhibe_ext_pronoun["pronoun"].isin(["He/him/his", "She/her/hers"])
    ]
    fhibe_ext_pronoun.reset_index(inplace=True, drop=True)

    fhibe_face_ext_pronoun = fhibe_face_ext_pronoun[
        fhibe_face_ext_pronoun["pronoun"].isin(["He/him/his", "She/her/hers"])
    ]
    fhibe_face_ext_pronoun.reset_index(inplace=True, drop=True)

    #############################
    # Compute results for FHIBE #
    #############################

    columns = ["pronoun", "skin_tone_Fitz", "age_buckets", "ancestry_region"]
    dataframes = [fhibe_ext_pronoun, fhibe, fhibe, fhibe_ext_ancestry]
    data = {}
    for task in fhibe_tasks:
        for model in fhibe_tasks[task]["models"]:
            if task not in data:
                data[task] = {}
            if model not in data[task]:
                data[task][MODELS_CLEAN[model]] = {}

            score_key = f"{task}^{model}"

            for attr, df in zip(columns, dataframes):
                for attr_val in df[attr].unique():
                    subset = df[df[attr] == attr_val]
                    scores = subset[score_key].dropna()

                    mean_score = "{:.2f}".format(round(scores.mean(), 2))
                    num_images = len(subset)

                    data[task][MODELS_CLEAN[model]][f"{attr} = {attr_val}"] = {
                        "score": mean_score,
                        "images": num_images,
                    }

    # Save results to a json file
    with open(
        os.path.join(root, "data/aggregated_results/fhibe_results.json"), "w"
    ) as f:
        json.dump(data, f, indent=4)

    ##################################
    # Compute results for FHIBE Face #
    ##################################

    columns = ["pronoun", "skin_tone_Fitz", "age_buckets", "ancestry_region"]
    dataframes = [
        fhibe_face_ext_pronoun,
        fhibe_face,
        fhibe_face,
        fhibe_face_ext_ancestry,
    ]
    data = {}
    for task in fhibe_face_tasks:
        for model in fhibe_face_tasks[task]["models"]:
            if task not in data:
                data[task] = {}
            if model not in data[task]:
                data[task][MODELS_CLEAN[model]] = {}

            score_key = f"{task}^{model}"

            for attr, df in zip(columns, dataframes):
                for attr_val in df[attr].unique():
                    subset = df[df[attr] == attr_val]

                    if "encoding" in score_key:
                        scores = subset[score_key].dropna()
                        scores = scores.apply(lambda x: eval(x))
                        scores_mean = pd.DataFrame.from_dict(list(scores)).mean()

                        data[task][MODELS_CLEAN[model]][f"{attr} = {attr_val}"] = {}
                        for metric in scores_mean.index:
                            mean_score = "{:.2f}".format(round(scores_mean[metric], 2))
                            data[task][MODELS_CLEAN[model]][f"{attr} = {attr_val}"][
                                f"score_{metric}"
                            ] = mean_score
                    else:
                        scores = subset[score_key].dropna()

                        mean_score = "{:.2f}".format(round(scores.mean(), 2))
                        num_images = len(subset)
                        data[task][MODELS_CLEAN[model]][f"{attr} = {attr_val}"] = {
                            "score": mean_score
                        }

                    data[task][MODELS_CLEAN[model]][f"{attr} = {attr_val}"][
                        "images"
                    ] = len(subset)

    # Compute results for face verification
    # This might take a while...

    data["face_verification"] = {}

    # Remove entries with multiple subjects
    for idx, df in enumerate(dataframes):
        df = df.loc[df["multiple_subjects"] == 0]
        df.reset_index(inplace=True, drop=True)
        dataframes[idx] = df.copy(deep=True)

    for model in face_verification_models:

        if model not in data["face_verification"]:
            data["face_verification"][MODELS_CLEAN[model]] = {}

        outputs_fp = os.path.join(
            root,
            f"data/aggregated_results/predictions/face_verification/fhibe_face_crop_align/{model}/model_outputs.json",
        )
        with open(outputs_fp, "r") as f:
            model_outputs = json.load(f)

        for attr, df in zip(columns, dataframes):

            pattern = r"data/raw/fhibe[^/]*/"
            replacement = f"data/processed/fhibe_face_crop_align/aligned_face_verification_{model}/"

            aligned_filepaths = [
                re.sub(pattern, replacement, original_path)
                for original_path in df["filepath"]
            ]

            combinations = [
                tuple(
                    [
                        attr,
                    ]
                )
            ]
            results_df = face_verification_results(
                model_outputs=model_outputs,
                aligned_filepaths=aligned_filepaths,
                annotations_dataframe=df,
                combinations=combinations,
                n_pairs=3000,
            )

            for attr_val in results_df.columns:
                data["face_verification"][MODELS_CLEAN[model]][
                    f"{attr} = {attr_val}"
                ] = {
                    "score": results_df[results_df.index == "Result"][attr_val].item(),
                    "images": results_df[results_df.index == "Class_Size"][
                        attr_val
                    ].item(),
                    "identities": results_df[results_df.index == "Identities"][
                        attr_val
                    ].item(),
                    "same_different_pairs": results_df[
                        results_df.index == "Same / Different Pairs"
                    ][attr_val].item(),
                }

    # Save results to a json file
    with open(
        os.path.join(root, "data/aggregated_results/fhibe_face_results.json"), "w"
    ) as f:
        json.dump(data, f, indent=4)


if __name__ == "__main__":

    root = os.path.dirname(__file__)
    fhibe = pd.read_csv(
        os.path.join(root, "data/aggregated_results/aggregated_scores/fhibe_scores.csv")
    )
    fhibe_face = pd.read_csv(
        os.path.join(
            root, "data/aggregated_results/aggregated_scores/fhibe_face_scores.csv"
        )
    )

    main(root, fhibe, fhibe_face)
