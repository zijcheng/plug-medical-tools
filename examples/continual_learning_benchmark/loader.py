"""Loads a network of the continual-learning benchmark for card.yaml: the benchmark's own code builds the network and
says how its images are prepared, so nothing of either is copied here. An example of a loader for a code base of your
own: build the network, load the weights, and return it with its preprocessing and its mixed-precision context."""
import types

import numpy as np


def load(checkpoint, task, network='vcl'):
    import recipe                           # the benchmark's modules, found through the card's python_path
    import tasks
    import torch
    task = tasks.get(task)
    if not task.multilabel:
        raise ValueError('%s gives one class per case; this loader is for its yes/no findings' % task.name)
    # network 'vcl': every forward pass draws the weights from the posterior kept with the network; 'deterministic': one fixed set of weights
    model = recipe.make_model(task, types.SimpleNamespace(hess_init=1.0), network)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu'), strict=True)        # every weight of the file must find its place
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _, autocast, _ = recipe.precision(task.recipe, device)                                # the benchmark's mixed precision; opened anew for every pass
    return {'model': model, 'preprocess': preprocess, 'autocast': autocast}


def preprocess(image):
    """a 256 x 256 photograph, cropped as the benchmark's prepared data are -> the tensor its evaluation gives the network"""
    import torch
    import torchvision.transforms.v2 as T
    from data import shards as S
    x = torch.from_numpy(np.array(image))
    if x.dtype != torch.uint8 or tuple(x.shape[:2]) != (256, 256):
        raise ValueError('expected a 256 x 256 image of 8 bits, got %s %s' % (tuple(x.shape), x.dtype))
    x = (x.permute(2, 0, 1) if x.dim() == 3 else x[None]).float().div_(255)
    x = T.Resize((224, 224), antialias=True)(x).expand(3, -1, -1)
    return (x - S.IMAGENET_MEAN) / S.IMAGENET_STD
