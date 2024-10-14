# ©2024 Sony AI America, Inc.

import numpy as np


def visualizer(img_path):
    img = Image.open(img_path)
    draw = ImageDraw.Draw(img)


def cosine_similarity(arr1, arr2):
    if not isinstance(arr1, np.ndarray) or not isinstance(array2, np.ndarray):
        arr1 = np.array(arr1)
        arr1 = np.array(arr1)

    similarity = np.dot(arr1, arr2)

    norm1 = np.linalg.norm(arr1)
    norm2 = np.linalg.norm(arr2)
    similarity /= norm1 * norm2

    return similarity
