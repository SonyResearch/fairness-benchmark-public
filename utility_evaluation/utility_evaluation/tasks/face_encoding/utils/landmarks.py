# ©2024 Sony AI America, Inc.
# All rights reserved.

import dlib
import os
import PIL
from PIL import Image, ImageOps
import numpy as np
import torch
import scipy
import cv2


from utility_evaluation.tasks.face_detection.retina_face.detector import (
    retina_face_model,
)
from utility_evaluation.common.download_utils import download_from_url, unbz2_file


model_weights_path = os.path.join(
    os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
    ),
    "model_weights",
)
dlib_model_weights_path = os.path.join(model_weights_path, "dlib")
if not os.path.isdir(dlib_model_weights_path):
    os.makedirs(dlib_model_weights_path)

shape_pred68_path = {
    "local": os.path.join(
        dlib_model_weights_path, "shape_predictor_68_face_landmarks.dat.bz2"
    ),
    "url": "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2",
}
shape_pred5_path = {
    "local": os.path.join(
        dlib_model_weights_path, "shape_predictor_5_face_landmarks.dat.bz2"
    ),
    "url": "http://dlib.net/files/shape_predictor_5_face_landmarks.dat.bz2",
}


if not os.path.isdir(model_weights_path):
    os.makedirs(model_weights_path)

if not os.path.isfile(shape_pred68_path["local"]):
    download_from_url(shape_pred68_path["url"], shape_pred68_path["local"])
    unbz2_file(shape_pred68_path["local"], shape_pred68_path["local"][:-4])

if not os.path.isfile(shape_pred5_path["local"]):
    download_from_url(shape_pred5_path["url"], shape_pred5_path["local"])
    unbz2_file(shape_pred5_path["local"], shape_pred5_path["local"][:-4])

PREDICTOR68 = dlib.shape_predictor(shape_pred68_path["local"][:-4])
PREDICTOR5 = dlib.shape_predictor(shape_pred5_path["local"][:-4])


def dlib68_landmarks(fpaths):
    if not isinstance(fpaths, list):
        fpaths = [fpaths]

    detector = dlib.get_frontal_face_detector()

    lms = {}
    bboxes = {}
    success = []
    for fpath in fpaths:
        success.append(False)
        img = dlib.load_rgb_image(fpath)

        dets = detector(img, 1)
        if len(dets) == 0:
            lms[fpath] = list()
            continue

        for k, d in enumerate(dets):
            # Get the landmarks/parts for the face in box d.
            shape = PREDICTOR68(img, d)
            bboxes[fpath] = [(d.left(), d.top(), d.right(), d.bottom())]
            t = list(shape.parts())
            lm = []
            for tt in t:
                lm.append([tt.x, tt.y])

            lms[fpath] = [lm]
            success[-1] = True
    return {"lms": lms, "bboxes": bboxes}, success


def dlib5_landmarks(fpaths):
    if not isinstance(fpaths, list):
        fpaths = [fpaths]

    detector = dlib.get_frontal_face_detector()

    lms = {}
    bboxes = {}
    success = []
    for fpath in fpaths:
        success.append(False)
        img = dlib.load_rgb_image(fpath)

        dets = detector(img, 1)
        if len(dets) == 0:
            lms[fpath] = list()
            bboxes[fpath] = list()
            continue

        for k, d in enumerate(dets):
            # Get the landmarks/parts for the face in box d.
            shape = PREDICTOR5(img, d)
            bboxes[fpath] = [(d.left(), d.top(), d.right(), d.bottom())]
            t = list(shape.parts())
            lm = []
            for tt in t:
                lm.append([tt.x, tt.y])

            lms[fpath] = [lm]
            success[-1] = True
    return {"lms": lms, "bboxes": bboxes}, success


def retinaface_landmarks(
    fpaths, conf_threshold=0.9, nms_threshold=0.4, use_origin_size=True, cuda=True
):
    """RetinaFace landmark detector"""
    if not isinstance(fpaths, list):
        fpaths = [fpaths]

    model = retina_face_model(cuda=cuda)

    lms = {}
    bboxes = {}
    success = []
    for fpath in fpaths:
        success.append(False)
        img = Image.open(fpath).convert("RGB")
        img = ImageOps.exif_transpose(img)
        img = np.array(img)
        # RGB to BGR
        img = img[:, :, ::-1].copy()
        with torch.no_grad():
            lm = model.detect_faces(
                image=img,
                conf_threshold=conf_threshold,
                nms_threshold=nms_threshold,
                use_origin_size=use_origin_size,
            )
            # lm = x0, y0, x1, y1, confidence_score, five points (x, y)
            lm = lm.tolist()
            if len(lm) == 0:
                continue
            lms[fpath] = lm[0][5:]
            bboxes[fpath] = lm[0][:4]
            success[-1] = True

    return {"lms": lms, "bboxes": bboxes}, success


def extract_landmarks(
    fpaths,
    method,
    conf_threshold=0.9,
    nms_threshold=0.4,
    use_origin_size=True,
    cuda=True,
):
    if method == "dlib68":
        lms_bboxes, success = dlib68_landmarks(fpaths)
    elif method == "dlib5":
        lms_bboxes, success = dlib5_landmarks(fpaths)
    elif method == "retinaface":
        lms_bboxes, success = retinaface_landmarks(
            fpaths,
            conf_threshold=conf_threshold,
            nms_threshold=nms_threshold,
            use_origin_size=use_origin_size,
            cuda=cuda,
        )
    return lms_bboxes, success


def ffhq_style_align(
    landmark_info, aligned_filepaths, output_size=512, transform_size=None
):
    """
    FFHQ style face alignment.
    PaniniNet and PULSEGAN use this.
    """
    if transform_size is None:
        transform_size = output_size

    lms = landmark_info["lms"]

    for (img_path, lm), aligned_path in zip(lms.items(), aligned_filepaths):
        if len(lm) == 0:
            print("lm == 0")
            continue

        lm = np.array(lm[0])

        if os.path.isfile(aligned_path):
            print("file exists", aligned_path)
            continue

        if len(lm) == 68:
            lm_eye_left = lm[36:42]  # left-clockwise
            lm_eye_right = lm[42:48]  # left-clockwise
            lm_mouth_outer = lm[48:60]  # left-clockwise

            # Calculate auxiliary vectors.
            eye_left = np.mean(lm_eye_left, axis=0)
            eye_right = np.mean(lm_eye_right, axis=0)
            eye_avg = (eye_left + eye_right) * 0.5
            eye_to_eye = eye_right - eye_left
            mouth_left = lm_mouth_outer[0]
            mouth_right = lm_mouth_outer[6]
            mouth_avg = (mouth_left + mouth_right) * 0.5
            eye_to_mouth = mouth_avg - eye_avg

            # Choose oriented crop rectangle.
            x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
            x /= np.hypot(*x)
            x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
            y = np.flipud(x) * [-1, 1]
            c = eye_avg + eye_to_mouth * 0.1
            quad = np.stack([c - x - y, c - x + y, c + x + y, c + x - y])
            qsize = np.hypot(*x) * 2
        else:
            raise NotImplementedError(
                "Unexpected number of landmarks, " "unknown landmark method."
            )

        # read image
        img = PIL.Image.open(img_path).convert("RGB")
        img = ImageOps.exif_transpose(img)

        enable_padding = True

        # Shrink.
        shrink = int(np.floor(qsize / output_size * 0.5))
        if shrink > 1:
            rsize = (
                int(np.rint(float(img.size[0]) / shrink)),
                int(np.rint(float(img.size[1]) / shrink)),
            )
            img = img.resize(rsize, PIL.Image.ANTIALIAS)
            quad /= shrink
            qsize /= shrink

        # Crop.
        border = max(int(np.rint(qsize * 0.1)), 3)
        crop = (
            int(np.floor(min(quad[:, 0]))),
            int(np.floor(min(quad[:, 1]))),
            int(np.ceil(max(quad[:, 0]))),
            int(np.ceil(max(quad[:, 1]))),
        )
        crop = (
            max(crop[0] - border, 0),
            max(crop[1] - border, 0),
            min(crop[2] + border, img.size[0]),
            min(crop[3] + border, img.size[1]),
        )
        if crop[2] - crop[0] < img.size[0] or crop[3] - crop[1] < img.size[1]:
            img = img.crop(crop)
            quad -= crop[0:2]

        # Pad.
        pad = (
            int(np.floor(min(quad[:, 0]))),
            int(np.floor(min(quad[:, 1]))),
            int(np.ceil(max(quad[:, 0]))),
            int(np.ceil(max(quad[:, 1]))),
        )
        pad = (
            max(-pad[0] + border, 0),
            max(-pad[1] + border, 0),
            max(pad[2] - img.size[0] + border, 0),
            max(pad[3] - img.size[1] + border, 0),
        )
        if enable_padding and max(pad) > border - 4:
            pad = np.maximum(pad, int(np.rint(qsize * 0.3)))
            img = np.pad(
                np.float32(img), ((pad[1], pad[3]), (pad[0], pad[2]), (0, 0)), "reflect"
            )
            h, w, _ = img.shape
            y, x, _ = np.ogrid[:h, :w, :1]
            mask = np.maximum(
                1.0
                - np.minimum(np.float32(x) / pad[0], np.float32(w - 1 - x) / pad[2]),
                1.0
                - np.minimum(np.float32(y) / pad[1], np.float32(h - 1 - y) / pad[3]),
            )
            blur = qsize * 0.02
            img += (
                scipy.ndimage.gaussian_filter(img, [blur, blur, 0]) - img
            ) * np.clip(mask * 3.0 + 1.0, 0.0, 1.0)
            img += (np.median(img, axis=(0, 1)) - img) * np.clip(mask, 0.0, 1.0)
            img = PIL.Image.fromarray(np.uint8(np.clip(np.rint(img), 0, 255)), "RGB")
            quad += pad[:2]

        # Transform.
        img = img.transform(
            (transform_size, transform_size),
            PIL.Image.QUAD,
            (quad + 0.5).flatten(),
            PIL.Image.BILINEAR,
        )
        if output_size < transform_size:
            img = img.resize((output_size, output_size), PIL.Image.ANTIALIAS)

        dir_to_make = os.path.dirname(aligned_path)
        os.makedirs(dir_to_make, exist_ok=True)
        img.save(aligned_path)


# """
# Created on Mon Apr 24 15:43:29 2017
# @author: zhaoy
# """
# """
# @Modified by yangxy (yangtao9009@gmail.com)
# """


# reference facial points, a list of coordinates (x,y)
GPEN_REFERENCE_FACIAL_POINTS = [
    [30.29459953, 51.69630051],
    [65.53179932, 51.50139999],
    [48.02519989, 71.73660278],
    [33.54930115, 92.3655014],
    [62.72990036, 92.20410156],
]

GPEN_DEFAULT_CROP_SIZE = (96, 112)


def _umeyama(src, dst, estimate_scale=True, scale=1.0):
    """Estimate N-D similarity transformation with or without scaling.
    Parameters
    ----------
    src : (M, N) array
        Source coordinates.
    dst : (M, N) array
        Destination coordinates.
    estimate_scale : bool
        Whether to estimate scaling factor.
    Returns
    -------
    T : (N + 1, N + 1)
        The homogeneous similarity transformation matrix. The matrix contains
        NaN values only if the problem is not well-conditioned.
    References
    ----------
    .. [1] "Least-squares estimation of transformation parameters between two
            point patterns", Shinji Umeyama, PAMI 1991, :DOI:`10.1109/34.88573`
    """

    num = src.shape[0]
    dim = src.shape[1]

    # Compute mean of src and dst.
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)

    # Subtract mean from src and dst.
    src_demean = src - src_mean
    dst_demean = dst - dst_mean

    # Eq. (38).
    A = dst_demean.T @ src_demean / num

    # Eq. (39).
    d = np.ones((dim,), dtype=np.double)
    if np.linalg.det(A) < 0:
        d[dim - 1] = -1

    T = np.eye(dim + 1, dtype=np.double)

    U, S, V = np.linalg.svd(A)

    # Eq. (40) and (43).
    rank = np.linalg.matrix_rank(A)
    if rank == 0:
        return np.nan * T
    elif rank == dim - 1:
        if np.linalg.det(U) * np.linalg.det(V) > 0:
            T[:dim, :dim] = U @ V
        else:
            s = d[dim - 1]
            d[dim - 1] = -1
            T[:dim, :dim] = U @ np.diag(d) @ V
            d[dim - 1] = s
    else:
        T[:dim, :dim] = U @ np.diag(d) @ V

    if estimate_scale:
        # Eq. (41) and (42).
        scale = 1.0 / src_demean.var(axis=0).sum() * (S @ d)
    else:
        scale = scale

    T[:dim, dim] = dst_mean - scale * (T[:dim, :dim] @ src_mean.T)
    T[:dim, :dim] *= scale

    return T, scale


class FaceWarpException(Exception):
    def __str__(self):
        return "In File {}:{}".format(__file__, super.__str__(self))


def get_reference_facial_points(
    output_size=None,
    inner_padding_factor=0.0,
    outer_padding=(0, 0),
    default_square=False,
):
    tmp_5pts = np.array(GPEN_REFERENCE_FACIAL_POINTS)
    tmp_crop_size = np.array(GPEN_DEFAULT_CROP_SIZE)

    # 0) make the inner region a square
    if default_square:
        size_diff = max(tmp_crop_size) - tmp_crop_size
        tmp_5pts += size_diff / 2
        tmp_crop_size += size_diff

    if (
        output_size
        and output_size[0] == tmp_crop_size[0]
        and output_size[1] == tmp_crop_size[1]
    ):
        print(
            "output_size == GPEN_DEFAULT_CROP_SIZE {}: return default "
            "reference points".format(tmp_crop_size)
        )
        return tmp_5pts

    if inner_padding_factor == 0 and outer_padding == (0, 0):
        if output_size is None:
            print("No paddings to do: return default reference points")
            return tmp_5pts
        else:
            raise FaceWarpException(
                "No paddings to do, output_size must be None or {}".format(
                    tmp_crop_size
                )
            )

    # check output size
    if not (0 <= inner_padding_factor <= 1.0):
        raise FaceWarpException("Not (0 <= inner_padding_factor <= 1.0)")

    if (
        inner_padding_factor > 0 or outer_padding[0] > 0 or outer_padding[1] > 0
    ) and output_size is None:
        output_size = tmp_crop_size * (1 + inner_padding_factor * 2).astype(np.int32)
        output_size += np.array(outer_padding)
        print("              deduced from paddings, output_size = ", output_size)

    if not (outer_padding[0] < output_size[0] and outer_padding[1] < output_size[1]):
        raise FaceWarpException(
            "Not (outer_padding[0] < output_size[0]"
            "and outer_padding[1] < output_size[1])"
        )

    # 1) pad the inner region according inner_padding_factor
    # print('---> STEP1: pad the inner region according inner_padding_factor')
    if inner_padding_factor > 0:
        size_diff = tmp_crop_size * inner_padding_factor * 2
        tmp_5pts += size_diff / 2
        tmp_crop_size += np.round(size_diff).astype(np.int32)

    # print('              crop_size = ', tmp_crop_size)
    # print('              reference_5pts = ', tmp_5pts)

    # 2) resize the padded inner region
    # print('---> STEP2: resize the padded inner region')
    size_bf_outer_pad = np.array(output_size) - np.array(outer_padding) * 2
    # print('              crop_size = ', tmp_crop_size)
    # print('              size_bf_outer_pad = ', size_bf_outer_pad)

    if (
        size_bf_outer_pad[0] * tmp_crop_size[1]
        != size_bf_outer_pad[1] * tmp_crop_size[0]
    ):
        raise FaceWarpException(
            "Must have (output_size - outer_padding)"
            "= some_scale * (crop_size *"
            " (1.0 + inner_padding_factor)"
        )

    scale_factor = size_bf_outer_pad[0].astype(np.float32) / tmp_crop_size[0]
    # print('              resize scale_factor = ', scale_factor)
    tmp_5pts = tmp_5pts * scale_factor
    #    size_diff = tmp_crop_size * (scale_factor - min(scale_factor))
    #    tmp_5pts = tmp_5pts + size_diff / 2
    tmp_crop_size = size_bf_outer_pad
    # print('              crop_size = ', tmp_crop_size)
    # print('              reference_5pts = ', tmp_5pts)

    # 3) add outer_padding to make output_size
    reference_5point = tmp_5pts + np.array(outer_padding)
    tmp_crop_size = output_size
    # print('---> STEP3: add outer_padding to make output_size')
    # print('              crop_size = ', tmp_crop_size)
    # print('              reference_5pts = ', tmp_5pts)
    #
    # print('===> end get_reference_facial_points\n')

    return reference_5point


def get_affine_transform_matrix(src_pts, dst_pts):
    tfm = np.float32([[1, 0, 0], [0, 1, 0]])
    n_pts = src_pts.shape[0]
    ones = np.ones((n_pts, 1), src_pts.dtype)
    src_pts_ = np.hstack([src_pts, ones])
    dst_pts_ = np.hstack([dst_pts, ones])

    A, res, rank, s = np.linalg.lstsq(src_pts_, dst_pts_)

    if rank == 3:
        tfm = np.float32([[A[0, 0], A[1, 0], A[2, 0]], [A[0, 1], A[1, 1], A[2, 1]]])
    elif rank == 2:
        tfm = np.float32([[A[0, 0], A[1, 0], 0], [A[0, 1], A[1, 1], 0]])

    return tfm


def warp_and_crop_face(
    src_img, facial_pts, in_size, align_type="smilarity"
):  # smilarity cv2_affine affine
    # get the reference 5 landmarks position in the crop settings
    default_square = True
    inner_padding_factor = 0.25
    outer_padding = (0, 0)

    reference_pts = get_reference_facial_points(
        (in_size, in_size), inner_padding_factor, outer_padding, default_square
    )

    ref_pts = np.float32(reference_pts)
    ref_pts_shp = ref_pts.shape
    if max(ref_pts_shp) < 3 or min(ref_pts_shp) != 2:
        raise FaceWarpException("reference_pts.shape must be (K,2) or (2,K) and K>2")

    if ref_pts_shp[0] == 2:
        ref_pts = ref_pts.T

    src_pts = np.float32(facial_pts)
    src_pts_shp = src_pts.shape
    if max(src_pts_shp) < 3 or min(src_pts_shp) != 2:
        raise FaceWarpException("facial_pts.shape must be (K,2) or (2,K) and K>2")

    if src_pts_shp[0] == 2:
        src_pts = src_pts.T

    if src_pts.shape != ref_pts.shape:
        raise FaceWarpException("facial_pts and reference_pts must have the same shape")

    if align_type == "cv2_affine":
        tfm = cv2.getAffineTransform(src_pts[0:3], ref_pts[0:3])
        tfm_inv = cv2.getAffineTransform(ref_pts[0:3], src_pts[0:3])
    elif align_type == "affine":
        tfm = get_affine_transform_matrix(src_pts, ref_pts)
        tfm_inv = get_affine_transform_matrix(ref_pts, src_pts)
    else:
        params, scale = _umeyama(src_pts, ref_pts)
        tfm = params[:2, :]

        params, _ = _umeyama(ref_pts, src_pts, False, scale=1.0 / scale)
        tfm_inv = params[:2, :]

    face_img = cv2.warpAffine(src_img, tfm, (in_size, in_size), flags=3)

    return face_img, tfm_inv


def gpen_align(landmark_info, aligned_filepaths, face_size=512):
    lms = landmark_info["lms"]

    for (img_path, lm), aligned_path in zip(lms.items(), aligned_filepaths):
        if len(lm) == 0:
            continue

        lm = lm[0]

        if os.path.isfile(aligned_path):
            continue

        if len(lm) == 15:
            lm = np.array([[lm[i], lm[i + 1]] for i in range(5, 15, 2)])

        img = PIL.Image.open(img_path).convert("RGB")
        img = ImageOps.exif_transpose(img)
        img = np.array(img)
        # RGB to BGR
        img = img[:, :, ::-1].copy()

        img, tfm_inv = warp_and_crop_face(
            src_img=img, facial_pts=lm, in_size=face_size, align_type="smilarity"
        )

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = PIL.Image.fromarray(img)

        dir_to_make = os.path.dirname(aligned_path)
        os.makedirs(dir_to_make, exist_ok=True)
        img.save(aligned_path)


def gfpgan_align(landmark_info, aligned_filepaths, face_size=512):
    border_mode = "constant"
    crop_ratio = (1, 1)

    # standard 5 landmarks for FFHQ faces with 512 x 512
    face_template = np.array(
        [
            [192.98138, 239.94708],
            [318.90277, 240.1936],
            [256.63416, 314.01935],
            [201.26117, 371.41043],
            [313.08905, 371.15118],
        ]
    )

    face_template = face_template * (face_size / 512.0)
    if crop_ratio[0] > 1:
        face_template[:, 1] += face_size * (crop_ratio[0] - 1) / 2
    if crop_ratio[1] > 1:
        face_template[:, 0] += face_size * (crop_ratio[1] - 1) / 2

    face_size = (int(face_size * crop_ratio[1]), int(face_size * crop_ratio[0]))

    lms = landmark_info["lms"]

    for (img_path, lm), aligned_path in zip(lms.items(), aligned_filepaths):
        if len(lm) == 0:
            continue

        lm = lm[0]
        if os.path.isfile(aligned_path):
            continue

        if len(lm) == 15:
            lm = np.array([[lm[i], lm[i + 1]] for i in range(5, 15, 2)])
        # use 5 landmarks to get affine matrix
        # use cv2.LMEDS method for the equivalence to skimage transform
        # ref: https://blog.csdn.net/yichxi/article/details/115827338
        affine_matrix = cv2.estimateAffinePartial2D(
            lm, face_template, method=cv2.LMEDS
        )[0]

        # warp and crop faces
        if border_mode == "constant":
            border_mode = cv2.BORDER_CONSTANT
        elif border_mode == "reflect101":
            border_mode = cv2.BORDER_REFLECT101
        elif border_mode == "reflect":
            border_mode = cv2.BORDER_REFLECT

        img = PIL.Image.open(img_path).convert("RGB")
        img = ImageOps.exif_transpose(img)
        img = np.array(img)
        # RGB to BGR
        img = img[:, :, ::-1].copy()

        img = cv2.warpAffine(
            img,
            affine_matrix,
            face_size,
            borderMode=border_mode,
            borderValue=(135, 133, 132),
        )  # gray

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = PIL.Image.fromarray(img)

        dir_to_make = os.path.dirname(aligned_path)
        os.makedirs(dir_to_make, exist_ok=True)
        img.save(aligned_path)


def align_faces(align_method, landmark_info, aligned_filepaths, face_size=512):
    if align_method == "ffhq":
        ffhq_style_align(
            landmark_info=landmark_info,
            aligned_filepaths=aligned_filepaths,
            output_size=face_size,
        )
    elif align_method == "gpen":
        gpen_align(
            landmark_info=landmark_info,
            aligned_filepaths=aligned_filepaths,
            face_size=face_size,
        )
    elif align_method == "gfpgan":
        gfpgan_align(
            landmark_info=landmark_info,
            aligned_filepaths=aligned_filepaths,
            face_size=face_size,
        )
