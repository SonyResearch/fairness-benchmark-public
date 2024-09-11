# Copyright (c) Sony AI Inc.
# All rights reserved.

# Source: https://github.com/open-mmlab/mmdetection/blob/master/configs/cascade_rcnn/
# cascade-mask-rcnn_x101-64x4d_fpn_ms-3x_coco.py

_base_ = "./cascade-mask-rcnn_r50_fpn_ms-3x_coco.py"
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
