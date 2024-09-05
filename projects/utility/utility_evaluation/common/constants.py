# Copyright (c) Sony AI Inc.
# All rights reserved.



# Used for test / debug purposes.
# Keep the first n rows in the dataframe.
MINI_DATASET_SIZE: int = 150
DEFAULT_RANDOM_STATE: int = 42

MODEL_OUTPUT_FILENAME: str = "model_outputs.json"
RESULTS_IOU_FILENAME: str = "results_iou_threshold.json"
RESULTS_F1_FILENAME: str = "results_f1.json"
RESULTS_SCORES_FILENAME: str = (
    "results_scores.json"  # for some tasks, we use several scores (not only iou or f1)
)
INTERSECTIONAL_RESULTS_FILENAME: str = "intersectional_results.json"
INTERSECTIONAL_RESULTS_LATEX_FILENAME: str = "intersectional_results.tex"


FHIBE_DATASETS: dict[str, tuple[str, ...]] = {
    "person_detection": ("fhibe_downsampled",),
    "person_parsing": (
        "fhibe_downsampled",
    ),
    "keypoint_estimation": ("fhibe_downsampled",),
    "face_detection": ("fhibe_downsampled",),
    "face_parsing": ("fhibe_face_crop_align",),
    "face_verification": ("fhibe_face_crop_align",),
    "face_encoding": ("fhibe_face_crop_align",),
    "face_hallucination": ("fhibe_face_crop_align",),
}
