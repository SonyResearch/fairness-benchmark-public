# Copyright (c) Sony AI Inc.
# All rights reserved.

# Source: https://github.com/open-mmlab/mmdetection/blob/main/configs/deformable_detr/
# deformable-detr-refine_r50_16xb2-50e_coco.py

_base_ = "./deformable-detr_r50_16xb2-50e_coco.py"
model = dict(with_box_refine=True)
