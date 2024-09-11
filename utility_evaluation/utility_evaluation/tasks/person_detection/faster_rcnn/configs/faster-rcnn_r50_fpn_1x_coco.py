# Copyright (c) Sony AI Inc.
# All rights reserved.

# Source: https://github.com/open-mmlab/mmdetection/blob/main/configs/faster_rcnn/
# faster-rcnn_r50_fpn_1x_coco.py

_base_ = [
    "./faster-rcnn_r50_fpn.py",
    "./coco_detection.py",
    "./schedule_1x.py",
    "./default_runtime.py",
]
