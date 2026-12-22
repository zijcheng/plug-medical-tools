"""A Bayesian network for fundus photographs as a tool: its loader, and the image preparation of its training.

    load(checkpoint)      the network of the card (tool.yaml beside this file); it draws its weights anew at every pass
    prepare(image)        a photograph as a camera gives it -> the tensor the network reads

The limits of a tool hold for images prepared as its validation images were, so `prepare` repeats each of their steps:
    1. cropped to the round field, black around it, padded to a square         (AutoMorph's step M0: fundus_crop.py)
    2. reduced to 512 pixels a side where it is larger, then a JPEG of quality 95
    3. to 256 pixels a side (Lanczos), then to 224 (bilinear, antialiased, in float)
    4. scaled to 0..1, (x - mean) / std with the numbers of ImageNet

The crop is for non-commercial use only: the first lines of fundus_crop.py say why.

Needs timm and OpenCV beside torch:   pip install -e ".[fundus]"
"""
import io

import numpy as np
from PIL import Image

from medgemma_tools.agent import eight_bits

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ------------------------------------------------------------------------------------- the network
def load(checkpoint):
    """DINOv2 ViT-B/14 at 224 x 224 with one output. The checkpoint holds, for every parameter, its trained value under
    its name and the precision of its Gaussian (1 / variance) under <name>_precision."""
    import timm
    import torch

    from medgemma_tools.torch_tools import GaussianWeights
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    network = timm.create_model('vit_base_patch14_dinov2', pretrained=False, img_size=224, num_classes=1)
    network.load_state_dict({name: value for name, value in state.items() if not name.endswith(('_hess', '_precision'))})
    GaussianWeights(network, {name: state[name + '_precision'].rsqrt() for name, _ in network.named_parameters()})
    return network


# ------------------------------------------------------------------------------------- the image
def as_stored(image):
    """steps 1 to 3 as far as the validation images were stored: a PIL image of 256 x 256 pixels"""
    from fundus_crop import field                                            # beside this file, where the card's modules are looked for
    square = Image.fromarray(field(np.asarray(eight_bits(image).convert('RGB'))))
    if square.width > 512:
        square = square.resize((512, 512), Image.LANCZOS)
    buffer = io.BytesIO()
    square.save(buffer, 'JPEG', quality=95)
    return Image.open(buffer).convert('RGB').resize((256, 256), Image.LANCZOS)


def prepare(image):
    """a photograph (PIL) -> float tensor [3, 224, 224]"""
    import torch
    x = torch.from_numpy(np.array(as_stored(image))).permute(2, 0, 1).float() / 255          # float before the resize, as the validation did
    x = torch.nn.functional.interpolate(x[None], (224, 224), mode='bilinear', align_corners=False, antialias=True)[0]
    return (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]
