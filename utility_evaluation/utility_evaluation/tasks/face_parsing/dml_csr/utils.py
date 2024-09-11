# Copyright (c) Sony AI Inc.
# All rights reserved.

# Source: https://github.com/deepinsight/insightface/blob/
# fc622003d5410a64c96024563d7a093b2a55487c/parsing/dml_csr/utils/transforms.py


import numpy as np
import cv2


def transform_parsing(pred, center, scale, width, height, input_size):
    if center is not None:
        trans = get_affine_transform(center, scale, 0, input_size, inv=1)
        target_pred = cv2.warpAffine(
            pred,
            trans,
            (int(width), int(height)),  # (int(width), int(height)),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0),
        )
    else:
        target_pred = cv2.resize(
            pred, (int(width), int(height)), interpolation=cv2.INTER_NEAREST
        )

    return target_pred


def get_affine_transform(
    center, scale, rot, output_size, shift=np.array([0, 0], dtype=np.float32), inv=0
):
    if not isinstance(scale, np.ndarray) and not isinstance(scale, list):
        scale = np.array([scale, scale])

    if not isinstance(shift, np.ndarray):
        shift = np.array(shift)

    if not isinstance(scale, np.ndarray):
        scale = np.array(scale)

    if not isinstance(center, np.ndarray):
        center = np.array(center)

    scale_tmp = scale

    src_w = scale_tmp[0]
    dst_w = output_size[1]
    dst_h = output_size[0]

    rot_rad = np.pi * rot / 180
    src_dir = get_dir([0, src_w * -0.5], rot_rad)
    if not isinstance(src_dir, np.ndarray):
        src_dir = np.array(src_dir)
    dst_dir = np.array([0, dst_w * -0.5], np.float32)

    src = np.zeros((3, 2), dtype=np.float32)
    dst = np.zeros((3, 2), dtype=np.float32)
    src[0, :] = center + scale_tmp * shift
    src[1, :] = center + src_dir + scale_tmp * shift
    dst[0, :] = [dst_w * 0.5, dst_h * 0.5]
    dst[1, :] = np.array([dst_w * 0.5, dst_h * 0.5]) + dst_dir

    src[2:, :] = get_3rd_point(src[0, :], src[1, :])
    dst[2:, :] = get_3rd_point(dst[0, :], dst[1, :])

    if inv:
        trans = cv2.getAffineTransform(np.float32(dst), np.float32(src))
    else:
        trans = cv2.getAffineTransform(np.float32(src), np.float32(dst))

    return trans


def get_3rd_point(a, b):
    direct = a - b
    return b + np.array([-direct[1], direct[0]], dtype=np.float32)


def get_dir(src_point, rot_rad):
    sn, cs = np.sin(rot_rad), np.cos(rot_rad)

    src_result = [0, 0]
    src_result[0] = src_point[0] * cs - src_point[1] * sn
    src_result[1] = src_point[0] * sn + src_point[1] * cs

    return src_result
