# ©2024 Sony AI America, Inc.
# All rights reserved.

import os
from argparse import Namespace
import torch
from torch import nn

from utility_evaluation.tasks.face_encoding.utils.psp import pSp


def psp_model(cuda: bool = True) -> nn.Module:
    """Creates an instance of pSp face encoder model.

    Args:
        cuda (bool): If True model is moved to cuda device.

    Returns:
        An instance of the e4e face encoder model.

    Raises:
        FileNotFoundError: If model weights cannot be found.
    """
    model_weights_path = os.path.join(
        os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
        ),
        "model_weights",
    )

    checkpoint_path = os.path.join(
        model_weights_path, "face_encoding/psp", "psp_ffhq_encode.pt"
    )
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Could not find model weights {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    opts = checkpoint["opts"]
    opts["checkpoint_path"] = checkpoint_path

    # Handle different naming conventions.
    if opts.get("stylegan_size", None) is None:
        if opts.get("output_size", None) is None:
            opts["stylegan_size"] = 1024
        else:
            opts["stylegan_size"] = opts["output_size"]

    opts = Namespace(**opts)

    if cuda:
        return pSp(opts, "psp").cuda().eval()
    else:
        return pSp(opts, "psp").eval()
