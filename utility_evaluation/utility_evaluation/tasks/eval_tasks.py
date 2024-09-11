# Copyright (c) Sony AI Inc.
# All rights reserved.

from utility_evaluation.tasks.person_detection.evaluate import (
    person_detection_evaluation,
)
from utility_evaluation.tasks.person_parsing.evaluate import person_parsing_evaluation

from utility_evaluation.tasks.keypoint_estimation.evaluate import (
    keypoint_estimation_evaluation,
)

from utility_evaluation.tasks.face_detection.evaluate import face_detection_evaluation
from utility_evaluation.tasks.face_parsing.evaluate import face_parsing_evaluation
from utility_evaluation.tasks.face_encoding.evaluate import face_encoding_evaluation
from utility_evaluation.tasks.face_verification.evaluate import (
    face_verification_evaluation,
)
from utility_evaluation.tasks.face_hallucination.evaluate import (
    face_hallucination_evaluation,
)


EVAL_TASKS: dict[str, dict] = {
    "person_detection": {
        "models": ("ddod", "detr", "deformable_detr", "faster_rcnn"),
        "datasets": (
            "fhibe_downsampled",
        ),
        "eval_func": person_detection_evaluation,
    },
    "person_parsing": {
        "models": ("cascade_mask_rcnn", "mask2former", "mask_rcnn"),
        "datasets": (
            "fhibe_downsampled",
        ),
        "eval_func": person_parsing_evaluation,
    },
    "keypoint_estimation": {
        "models": ("simple_baseline", "hrnet", "vit_pose"),
        "datasets": (
            "fhibe_downsampled",
        ),
        "eval_func": keypoint_estimation_evaluation,
    },
    "face_detection": {
        "models": ("dlib", "mtcnn", "retina_face"),
        "datasets": (
            "fhibe_downsampled",
        ),
        "eval_func": face_detection_evaluation,
    },
    "face_parsing": {
        "models": ("dml_csr",),
        "datasets": (
            "fhibe_face_crop_align",
        ),
        "eval_func": face_parsing_evaluation,
    },
    "face_encoding": {
        "models": ("restyle_e4e", "restyle_psp"),
        "datasets": (
            "fhibe_face_crop_align",
        ),
        "eval_func": face_encoding_evaluation,
    },
    "face_verification": {
        "models": ("arcface", "curricular_face", "facenet"),
        "datasets": (
            "fhibe_face_crop_align",
        ),
        "eval_func": face_verification_evaluation,
    },
    "face_hallucination": {
        "models": (
            "gpen",
            "gfpgan",
        ),
        "datasets": (
            "fhibe_face_crop_align",
        ),
        "eval_func": face_hallucination_evaluation,
    },
}
