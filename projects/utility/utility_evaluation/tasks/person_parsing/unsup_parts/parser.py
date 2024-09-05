# Copyright (c) Sony AI Inc.
# All rights reserved.

import os
import torch
from torch import nn

from utility_evaluation.tasks.person_parsing.unsup_parts.deeplab import (
    Res50_Deeplab_2branch,
)


def unsup_parts_deeplab_model(cuda: bool = True) -> nn.Module:
    """Creates an instance of Unsupervised Part Discovery from Contrastive
    Reconstruction person parser model.

    Args:
        cuda (bool): If True model is moved to cuda device.

    Returns:
        An instance of the Unsupervised Part Discovery from Contrastive
            Reconstruction person parser model.

    Raises:
        FileNotFoundError: If model weights file cannot be found.
        KeyError: If the relevant params key name cannot be found in the loaded
            state dict.
    """
    model_weights_path = os.path.join(
        os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
        ),
        "model_weights",
    )

    model_weights_filepath = os.path.join(
        model_weights_path, "person_parsing/unsup_parts", "model_100000.pth"
    )
    if not os.path.isfile(model_weights_filepath):
        raise FileNotFoundError(f"Could not find {model_weights_filepath}")

    add_bg_mask = False
    num_parts = 4
    model = Res50_Deeplab_2branch(num_classes=num_parts + add_bg_mask)

    state_dict = torch.load(model_weights_filepath, map_location=torch.device("cpu"))

    params_keyname = "model_state_dict"
    try:
        model.load_state_dict(state_dict[params_keyname], strict=True)
    except KeyError as e:
        raise KeyError(
            f"Could not find key {params_keyname} in the checkpoint: {str(e)}"
        )

    if cuda:
        return model.eval().cuda()
    else:
        return model.eval()
