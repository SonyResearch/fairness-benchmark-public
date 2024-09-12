# ©2024 Sony AI America, Inc.
# All rights reserved.

import os
from argparse import Namespace
import torch
from torch import nn
import torchvision.transforms as transforms

from utility_evaluation.tasks.face_encoding.utils.psp import pSp
from utility_evaluation.tasks.face_encoding.utils.landmarks import (
    extract_landmarks,
    align_faces,
)
from utility_evaluation.common.loaders import image_data_loader_from_paths
from tqdm import tqdm
from PIL import Image

from typing import List


def restyle_model(method: str, cuda: bool = True) -> nn.Module:
    """Creates an instance of ReStyle face encoder model.

    Args:
        method (str): ReStyle method to use. Options are 'e4e' or 'psp'.
        cuda (bool): If True model is moved to cuda device.

    Returns:
        An instance of the e4e face encoder model.

    Raises:
        NotImplemented: If a method other than 'e4e' or 'psp' is selected.
        FileNotFoundError: If model weights cannot be found.
    """
    method = method.lower()
    if method not in ["e4e", "psp"]:
        raise NotImplementedError(
            f"Method {method} not implemented. Options are: " f"'e4e' or 'psp'."
        )

    model_weights_path = os.path.join(
        os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
        ),
        "model_weights",
    )
    checkpoint_path = os.path.join(
        model_weights_path, "face_encoding/restyle", f"restyle_{method}_ffhq_encode.pt"
    )
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Could not find model weights {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    print(f"Face Encoding - Loaded checkpoint from: {checkpoint_path}")

    opts = checkpoint["opts"]
    opts["checkpoint_path"] = checkpoint_path

    # Handle different naming conventions.
    if opts.get("stylegan_size", None) is None:
        opts["stylegan_size"] = opts["output_size"]

    if opts.get("input_nc", None) is None:
        raise ValueError("opts is missing 'input_nc'.")

    opts = Namespace(**opts)

    if cuda:
        return pSp(opts, "restyle").cuda().eval()
    else:
        return pSp(opts, "restyle").eval()


def run_restyle(
    method: str,
    img_filepaths: List[str],
    aligned_filepaths: List[str],
    encoded_filepaths: List[str],
    align_method: str = "ffhq",
    batch_size: int = 16,
    num_workers: int = 8,
    cuda: bool = True,
):
    """This function runs restyle over a list of images.

    Args:
        img_filepaths (List[str]): List of image filepaths.
        batch_size (int): Batch size.
        cuda (bool): If True model is moved to cuda device.

    Returns:
        Dict[Any, Any]: Returns a dictionary of bbox detections and bbox confidence
            scores.
    """
    if len(aligned_filepaths) != len(img_filepaths) != len(encoded_filepaths):
        raise ValueError(
            "Number of aligned_paths, img_filepaths, " "and encoded_filepaths differ."
        )
    to_align_paths = []
    img_filepaths_unaligned = []
    for img_filepath, aligned_filepath in zip(img_filepaths, aligned_filepaths):
        if not os.path.isfile(aligned_filepath):
            img_filepaths_unaligned.append(img_filepath)
            to_align_paths.append(aligned_filepath)

    if len(img_filepaths_unaligned) > 0:
        lms_bboxes, success = extract_landmarks(
            fpaths=img_filepaths_unaligned, method="dlib68"
        )

        to_align_paths = [x for x, s in zip(to_align_paths, success) if s]

        align_faces(
            align_method=align_method,
            landmark_info=lms_bboxes,
            aligned_filepaths=to_align_paths,
            face_size=256,
        )

    success_img_filepaths = []
    success_aligned_img_filepaths = []
    success_encoded_filepaths = []
    encoded_already = 0
    for img_filepath, aligned_filepath, encoded_filepath in zip(
        img_filepaths, aligned_filepaths, encoded_filepaths
    ):
        if os.path.isfile(aligned_filepath):
            success_img_filepaths.append(img_filepath)
            success_aligned_img_filepaths.append(aligned_filepath)
            success_encoded_filepaths.append(encoded_filepath)
            if os.path.isfile(encoded_filepath):
                encoded_already += 1

    if len(success_encoded_filepaths) == encoded_already:
        print(
            f"Face Encoding - Images encoded already. Skip running Restyle-{method} model."
        )
        return (
            success_img_filepaths,
            success_aligned_img_filepaths,
            success_encoded_filepaths,
        )

    model = restyle_model(method=method, cuda=cuda)

    avg_image = model(
        model.latent_avg.unsqueeze(0),  # type: ignore
        input_code=True,
        randomize_noise=False,
        return_latents=False,
        average_code=True,
    )[0]
    if cuda:
        avg_image = avg_image.to("cuda").float().detach()
    else:
        avg_image = avg_image.float().detach()

    trans = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )

    dataset_loader = image_data_loader_from_paths(
        image_paths_1=success_aligned_img_filepaths,
        transform=trans,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    n_iters_per_batch = 5
    resize_outputs = False

    img_idx = 0
    with tqdm(
        total=len(success_aligned_img_filepaths),
        desc=f"Face Encoding - Run Restyle-{method} on images",
    ) as pbar:
        with torch.no_grad():
            for _, batch in enumerate(dataset_loader):
                if cuda:
                    inputs = batch["images"].cuda()
                else:
                    inputs = batch["images"]

                y_hat, latent = None, None
                results_batch = {
                    idx: []
                    for idx in range(inputs.shape[0])  # type: ignore
                }
                results_latent = {
                    idx: []
                    for idx in range(inputs.shape[0])  # type: ignore
                }

                for iter in range(n_iters_per_batch):
                    if iter == 0:
                        avg_image_for_batch = avg_image.unsqueeze(0).repeat(
                            inputs.shape[0], 1, 1, 1
                        )
                        x_input = torch.cat([inputs, avg_image_for_batch], dim=1)
                    else:
                        x_input = torch.cat([inputs, y_hat], dim=1)  # type: ignore

                    y_hat, latent = model.forward(
                        x_input,
                        latent=latent,
                        randomize_noise=False,
                        return_latents=True,
                        resize=resize_outputs,
                    )

                    # store intermediate outputs
                    for idx in range(inputs.shape[0]):
                        results_batch[idx].append(y_hat[idx])
                        results_latent[idx].append(latent[idx].cpu().numpy())

                    # resize input to 256 before feeding into next iteration
                    y_hat = model.face_pool(y_hat)  # type: ignore

                for _, res in enumerate(results_batch.values()):
                    var = (
                        res[n_iters_per_batch - 1]
                        .cpu()
                        .detach()
                        .transpose(0, 2)
                        .transpose(0, 1)
                        .numpy()
                    )
                    var = (var + 1) / 2
                    var[var < 0] = 0
                    var[var > 1] = 1
                    var = var * 255
                    var = Image.fromarray(var.astype("uint8"))

                    dir_to_make = os.path.dirname(success_encoded_filepaths[img_idx])
                    os.makedirs(dir_to_make, exist_ok=True)
                    var.save(success_encoded_filepaths[img_idx])

                    img_idx += 1

                pbar.update(inputs.shape[0])
    return (
        success_img_filepaths,
        success_aligned_img_filepaths,
        success_encoded_filepaths,
    )
