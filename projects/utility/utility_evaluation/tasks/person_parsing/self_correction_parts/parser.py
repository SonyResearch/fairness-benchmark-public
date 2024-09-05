# Copyright (c) Sony AI Inc.
# All rights reserved.

import os
import torch
from torch import nn

from utility_evaluation.tasks.person_parsing.self_correction_parts.resnet import (
    resnet101,
)
from collections import OrderedDict


def self_correction_model(
    cuda: bool = True, model_train_data: str = "lip"
) -> nn.Module:
    """Creates an instance of Self Correction for Human Parsing person parser model.

    Args:
        cuda (bool): If True model is moved to cuda device.
        model_train_data (str): Which model to load based on the training data.

    Returns:
        An instance of the Self Correction for Human Parsing person parser model.

    Raises:
        FileNotFoundError: If model weights file cannot be found.
        KeyError: If the relevant params key name cannot be found in the loaded
            state dict.
    """
    model_train_data = model_train_data.lower()
    if model_train_data not in ["lip", "atr", "pascal"]:
        raise ValueError("model_train_data must be one of 'lip', 'atr', or 'pascal'.")

    model_weights_path = os.path.join(
        os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
        ),
        "model_weights",
    )

    if model_train_data == "lip":
        num_classes = 20
        weights_filename = "exp-schp-201908261155-lip.pth"
    elif model_train_data == "atr":
        num_classes = 18
        weights_filename = "exp-schp-201908301523-atr.pth"
    else:
        num_classes = 7
        weights_filename = "exp-schp-201908270938-pascal-person-part.pth"

    model_weights_filepath = os.path.join(
        model_weights_path, "person_parsing/self_correction_parts", weights_filename
    )
    if not os.path.isfile(model_weights_filepath):
        raise FileNotFoundError(f"Could not find {model_weights_filepath}")

    model = resnet101(num_classes=num_classes)

    state_dict = torch.load(model_weights_filepath, map_location=torch.device("cpu"))

    params_keyname = "state_dict"
    try:
        state_dict = state_dict[params_keyname]
    except KeyError as e:
        raise KeyError(
            f"Could not find key {params_keyname} in the checkpoint: {str(e)}"
        )

    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:]  # Remove `module.`
        new_state_dict[name] = v
    model.load_state_dict(new_state_dict)

    if cuda:
        return model.eval().cuda()
    else:
        return model.eval()
