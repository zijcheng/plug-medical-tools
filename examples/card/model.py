"""The network behind tool.yaml: what the card's `loader` and `preprocess` point at."""
import numpy as np
import torch
from PIL import Image

torch.set_num_threads(1)                    # a tiny network: more threads only get in each other's way


def network():
    """32 channels, though 8 find the spot as well: from 8 numbers it cannot be told that a white picture is no such image (known.py)"""
    return torch.nn.Sequential(torch.nn.Conv2d(1, 32, 5), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                               torch.nn.Dropout(0.3), torch.nn.Linear(32, 1))


def load(checkpoint):
    """the card's loader: called with the card's checkpoint, returns the network with its weights"""
    model = network()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu'))
    return model


def to_tensor(image):
    """the card's preprocess: one image as the agent has it (PIL) -> the tensor of one case, as the network was trained on it"""
    return torch.from_numpy(np.asarray(image.convert('L').resize((32, 32), Image.BILINEAR), dtype=np.float32)[None] / 255 - 0.5) * 4
