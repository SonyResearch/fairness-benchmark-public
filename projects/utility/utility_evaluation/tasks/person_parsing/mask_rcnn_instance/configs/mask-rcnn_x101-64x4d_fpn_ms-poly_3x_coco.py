# Copyright (c) Sony AI Inc.
# All rights reserved.

# Source: https://github.com/open-mmlab/mmdetection/blob/main/configs/
# mask_rcnn/mask-rcnn_x101-64x4d_fpn_ms-poly_3x_coco.py

_base_ = ["./ms-poly_3x_coco-instance.py", "./mask-rcnn_r50_fpn.py"]

model = dict(
    backbone=dict(
        type="ResNeXt",
        depth=101,
        groups=64,
        base_width=4,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type="BN", requires_grad=True),
        style="pytorch",
        init_cfg=dict(type="Pretrained", checkpoint="open-mmlab://resnext101_64x4d"),
    )
)
