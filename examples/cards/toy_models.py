"""The network behind examples/cards/spot_classifier.yaml: what a card's `loader` and `preprocess` point at."""
import numpy as np
import torch

torch.set_num_threads(1)                    # a tiny network: more threads only get in each other's way


def spot_network():
    return torch.nn.Sequential(torch.nn.Conv2d(1, 8, 5), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                               torch.nn.Dropout(0.3), torch.nn.Linear(8, 1))


def load_spot_network(checkpoint):
    """the card's loader: called with the card's checkpoint, returns the network with its weights"""
    network = spot_network()
    network.load_state_dict(torch.load(checkpoint, map_location='cpu'))
    return network


def to_tensor(image):
    """the card's preprocess: one image as the agent has it (PIL) -> the tensor of one case, as the network was trained on it"""
    return torch.from_numpy(np.asarray(image.convert('L'), dtype=np.float32)[None] / 255 - 0.5) * 4
