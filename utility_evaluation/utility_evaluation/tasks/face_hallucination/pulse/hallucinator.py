# ©2024 Sony AI America, Inc.
# All rights reserved.

import os
import time
from typing import Any, Dict, Generator, List, Optional, Tuple

import numpy as np
import torch
import torchvision
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from torchvision import transforms
from tqdm import tqdm

from utility_evaluation.common.loaders import image_data_loader_from_paths
from utility_evaluation.common.utils import save_json_file
from utility_evaluation.tasks.face_hallucination.pulse.loss import LossBuilder
from utility_evaluation.tasks.face_hallucination.pulse.optimizer import (
    SphericalOptimizer,
)
from utility_evaluation.tasks.face_hallucination.pulse.stylegan import (
    GeneratorSynthesis,
)
from utility_evaluation.tasks.face_hallucination.pulse.utils import align_blur_faces


def pulse_model(cuda: bool = True) -> nn.Module:
    """Creates an instance of PULSE face hallucinator model.

    Args:
        cuda (bool): If True model is moved to cuda device.

    Returns:
        An instance of the PULSE face hallucinator model.
    """
    return PULSE(cuda=cuda)


class PULSE(nn.Module):
    def __init__(self, cuda: bool = True):
        """PULSE face hallucinator model.

        Adapted from: https://github.com/adamian98/pulse

        Args:
            cuda (bool, optional): Whether to use GPU. Defaults to True.

        Raises:
            FileNotFoundError: If the synthesis model weights file cannot be found.
            FileNotFoundError: If the gaussian fit file cannot be found.
        """
        super(PULSE, self).__init__()
        self.min_loss = np.inf
        self.min_l2 = np.inf
        self.device = "cuda" if cuda else "cpu"
        self.use_cuda = cuda

        model_weights_path = os.path.join(
            os.path.dirname(
                os.path.dirname(
                    os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
                )
            ),
            "model_weights",
        )

        synthesis_model_weights_filepath = os.path.join(
            model_weights_path, "face_hallucination/pulse", "synthesis.pt"
        )
        gaussian_fit_filepath = os.path.join(
            model_weights_path, "face_hallucination/pulse", "gaussian_fit.pt"
        )

        if not os.path.isfile(synthesis_model_weights_filepath):
            raise FileNotFoundError(
                f"Could not find " f"{synthesis_model_weights_filepath}"
            )

        if not os.path.isfile(gaussian_fit_filepath):
            raise FileNotFoundError(f"Could not find {gaussian_fit_filepath}")

        self.gaussian_fit = torch.load(gaussian_fit_filepath)

        self.synthesis = GeneratorSynthesis().cuda()
        self.synthesis.load_state_dict(torch.load(synthesis_model_weights_filepath))

        for param in self.synthesis.parameters():
            param.requires_grad = False

        self.leaky_relu = nn.LeakyReLU(negative_slope=0.2)

    def _reset_stats_and_seed(self, seed: Optional[int] = None) -> None:
        """Resets the minimum loss and minimum L2 distance and sets the random seed.

        Args:
            seed (int): Random seed to be used.
        """
        self.min_loss = np.inf
        self.min_l2 = np.inf

        if isinstance(seed, int):
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            torch.backends.cudnn.deterministic = True

    def _generate_latent_and_noise(
        self,
        batch_size: int,
        tile_latent: bool,
        num_trainable_noise_layers: int,
        bad_noise_layers: str,
    ) -> Tuple[List[torch.Tensor], torch.Tensor, List[torch.Tensor]]:
        """Generates a list of tensors to optimize, latent tensor, and a list of
        noise tensors.

        Args:
            batch_size (int): An integer representing the batch size.
            tile_latent (bool): A boolean indicating whether to tile the latent tensor.
            num_trainable_noise_layers (int): An integer representing the number of
                trainable noise layers.
            bad_noise_layers (str): A string representing the indices of bad noise
                layers  to exclude.

        Returns:
            Tuple[List[torch.Tensor], torch.Tensor, List[torch.Tensor]]: A tuple
                containing a list of tensors to optimize, latent tensor, and a list of
                noise tensors.
        """
        # Generate latent tensor
        latent = torch.randn(
            (batch_size, 1 if tile_latent else 18, 512),
            dtype=torch.float,
            requires_grad=True,
            device=self.device,
        )

        # Generate list of noise tensors.
        # List of noise tensors.
        noise = []
        # List of noise tensors to optimize.
        noise_vars = []

        for i in range(18):
            # Determine the dimensions of the i-th noise tensor.
            res = (batch_size, 1, 2 ** (i // 2 + 2), 2 ** (i // 2 + 2))

            # Generate new noise tensor based on whether it is trainable.
            if i in [int(layer) for layer in bad_noise_layers.split(".")]:
                new_noise = torch.zeros(res, dtype=torch.float, device=self.device)
                new_noise.requires_grad = False
            else:
                new_noise = torch.randn(res, dtype=torch.float, device=self.device)
                if i < num_trainable_noise_layers:
                    new_noise.requires_grad = True
                    noise_vars.append(new_noise)
                else:
                    new_noise.requires_grad = False

            noise.append(new_noise)

        # Add latent tensor and trainable noise tensors to var_list
        var_list = [latent] + noise_vars
        return var_list, latent, noise

    def forward(
        self,
        ref_im: torch.Tensor,
        seed: Optional[int],
        loss_str: str,
        eps: float,
        noise_type: str,
        num_trainable_noise_layers: int,
        tile_latent: bool,
        bad_noise_layers: str,
        learning_rate: float,
        steps: int,
        opt_name: str,
        lr_schedule: str,
        save_intermediate: bool,
        verbose: bool = False,
    ) -> Generator[Optional[torch.Tensor], None, None]:
        """Forward pass of the PULSE model.

        Args:
            ref_im (torch.Tensor): A tensor representing the reference image.
            seed (int, optional): An integer representing the random seed.
                Default is None.
            loss_str (str): A string containing the loss function formula.
            eps (float): A small constant to avoid division by zero.
            num_trainable_noise_layers (int): The number of trainable noise layers.
            tile_latent (bool): A boolean indicating whether to tile the latent tensor.
            bad_noise_layers (str): A string representing the indices of bad noise
                layers to exclude.
            learning_rate (float): The learning rate for optimization.
            steps (int): The number of optimization steps to perform.
            save_intermediate (bool): A boolean indicating whether to save
                intermediate images.

        Yields:
            Optional[torch.Tensor]: A tensor representing the generated image or None.
        """

        self._reset_stats_and_seed(seed=seed)

        if self.use_cuda:
            ref_im = ref_im.cuda()

        batch_size = ref_im.shape[0]

        var_list, latent, noise = self._generate_latent_and_noise(
            batch_size=batch_size,
            tile_latent=tile_latent,
            num_trainable_noise_layers=num_trainable_noise_layers,
            bad_noise_layers=bad_noise_layers,
        )

        opt = SphericalOptimizer(Adam, var_list, lr=learning_rate)

        # Linear 1 cycle drop schedule.
        def schedule_func(x):
            return (
                (9 * (1 - np.abs(x / (0.9 * steps) - 1 / 2) * 2) + 1) / 10
                if x < 0.9 * steps
                else 1 / 10 + (x - 0.9 * steps) / (0.1 * steps) * (1 / 1000 - 1 / 10)
            )

        scheduler = LambdaLR(opt.opt, schedule_func)

        loss_builder = LossBuilder(ref_im, loss_str, eps).cuda()

        gen_im, best_im = None, None
        start_t = time.time()
        for j in range(steps):
            opt.opt.zero_grad()

            # Duplicate latent in case tile_latent = True
            if tile_latent:
                latent_in = latent.expand(-1, 18, -1)
            else:
                latent_in = latent

            # Apply learned linear mapping to match latent distribution to that of the
            # mapping network
            latent_in = self.leaky_relu(
                latent_in * self.gaussian_fit["std"] + self.gaussian_fit["mean"]
            )

            # Normalize image to [0,1] instead of [-1,1]
            gen_im = (self.synthesis(latent_in, noise) + 1) / 2

            # Calculate Losses
            loss, loss_dict = loss_builder(latent_in, gen_im)
            loss_dict["total"] = loss

            # Save best summary for log
            if loss < self.min_loss:
                self.min_loss = loss
                best_im = gen_im.clone()

            loss_l2 = loss_dict["l2"]

            if loss_l2 < self.min_l2:
                self.min_l2 = loss_l2

            # Save intermediate HR and LR images
            if save_intermediate:
                yield (
                    best_im.cpu().detach().clamp(0, 1),
                    loss_builder.downsampler(best_im).cpu().detach().clamp(0, 1),
                )

            loss.backward()
            opt.step()
            scheduler.step()

            total_t = time.time() - start_t
            current_info = f"step={j:4d} | time: {total_t:.1f} | it/s: {(j+1)/total_t:.2f} | batchsize: {batch_size} | min_l2: {self.min_l2}"
            print(current_info)
            if self.min_l2 <= eps and gen_im is not None:
                print(f"Generate images successfully within {eps=} at step {j}")
                yield (
                    gen_im.clone().cpu().detach().clamp(0, 1),
                    loss_builder.downsampler(best_im).cpu().detach().clamp(0, 1),
                )

        print(f"Fail to generate image. minimum l2 = {self.min_l2} (>{eps})")
        yield None, None


def run_pulse_model(
    save_json_filepath: str,
    img_filepaths: List[str],
    blur_images: bool = False,
    batch_size: int = 8,
    num_workers: int = 8,
    cuda: bool = True,
) -> Dict[str, Any]:
    """
    This function runs the pulse model over a list of images.

    Args:
        save_json_filepath (str): Save path for storing the results.
        aligned_img_filepaths (List[str]): List of image filepaths.
        cuda (bool): If True, model is moved to cuda device.

    Returns:
        Dict[str, Any]: Returns a dictionary of model output image.
    """
    kwargs = {
        "seed": 1,
        "loss_str": "100*l2+0.05*geo_cross",
        "eps": 0.002,
        "noise_type": "trainable",
        "num_trainable_noise_layers": 5,
        "tile_latent": False,
        "bad_noise_layers": "17",
        "learning_rate": 0.4,
        "steps": 5000,
        "opt_name": "adam",
        "lr_schedule": "linear1cycledrop",
        "save_intermediate": False,
    }

    save_path, json_basename = os.path.split(save_json_filepath)
    if not json_basename.endswith(".json"):
        raise ValueError("save_json_filepath must have a .json extension.")
    os.makedirs(save_path, exist_ok=True)

    if blur_images:
        aligned_img_filepaths = [f"{filepath}.blurred" for filepath in img_filepaths]
        align_blur_faces(img_filepaths, aligned_img_filepaths)
    else:
        aligned_img_filepaths = img_filepaths

    dataset_loader = image_data_loader_from_paths(
        image_paths_1=aligned_img_filepaths,
        transform=transforms.ToTensor(),
        batch_size=batch_size,
        num_workers=num_workers,
    )

    toPIL = torchvision.transforms.ToPILImage()

    model = pulse_model(cuda=cuda)

    results: Dict[str, Any] = {}
    with tqdm(
        total=len(aligned_img_filepaths),
        desc="Face Hallucination - Run PULSE on images",
    ) as pbar:
        for _, batch in enumerate(dataset_loader):
            pbar.update(batch["images"].shape[0])
            for j, (HR, LR) in enumerate(model(batch["images"], **kwargs)):
                for i, img_filepath in enumerate(batch["image_paths"]):
                    _, file_basename = os.path.split(img_filepath)
                    toPIL(HR[i].cpu().detach().clamp(0, 1)).save(
                        f"{save_path}/super_{file_basename}"
                    )

                    results[img_filepath] = f"{save_path}/super_{file_basename}"

            # high_res_images = model(batch["images"].cuda(), **kwargs)  # noqa: F841
    save_json_file(filepath=save_json_filepath, data=results)
    return results
