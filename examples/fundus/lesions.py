"""A network that marks the lesions of diabetic retinopathy in a fundus photograph, as a tool: its loader, the image
preparation of its training, and the network itself.

    load(checkpoint, pos_weight=10)     what the cards lesions.yaml and lesions_deterministic.yaml hand to the package
    prepare(image)                      a photograph as a camera gives it -> (the tensor the network reads, where it lies in the photograph)
    LesionNet(kinds=4)                  the network: a U-Net on a ResNet-34

The network gives one map per kind of lesion, in this order: microaneurysms, haemorrhages, hard exudates, cotton-wool spots
(soft exudates). What is done to a photograph repeats each step of the training:
    1. cut to the square of its round field, black around it          (fundus_crop.py: the cut the classifier's photographs get)
    2. resized to 1,024 x 1,024 pixels: by area where the square is larger, cubic where it is smaller
    3. scaled to 0..1, (x - mean) / std with the numbers of ImageNet

In training a lesion pixel counted `pos_weight` times, which raises every logit by log(pos_weight). `load` hands that number
on as the `offset` the package takes off again, so a map holds probabilities of the pixels as they are.

Two kinds of checkpoint, told apart by what is in the file:
    Bayesian         for every weight its trained value under its name and the precision of its Gaussian (1 / variance) under
                     <name>_precision. Every pass draws all weights anew; the card asks for several passes
    deterministic    the trained values alone: one pass, and no uncertainty of the weights

Needs OpenCV beside torch:   pip install -e ".[fundus]"
"""
import math

import numpy as np
import torch
from torch import nn

from medgemma_tools.agent import eight_bits

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SIDE = 1024
WIDTHS, BLOCKS = (64, 128, 256, 512), (3, 4, 6, 3)             # ResNet-34
UP = (256, 128, 64, 32, 16)


# ------------------------------------------------------------------------------------- the network
class Block(nn.Module):
    """the basic block of a ResNet: two 3 x 3 convolutions and the way round them"""

    def __init__(self, before, maps, stride):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(before, maps, 3, stride, 1, bias=False), nn.BatchNorm2d(maps)
        self.conv2, self.bn2 = nn.Conv2d(maps, maps, 3, 1, 1, bias=False), nn.BatchNorm2d(maps)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or before != maps:
            self.downsample = nn.Sequential(nn.Conv2d(before, maps, 1, stride, bias=False), nn.BatchNorm2d(maps))

    def forward(self, x):
        out = self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x)))))
        return self.relu(out + (x if self.downsample is None else self.downsample(x)))


class Up(nn.Module):
    """one step up: twice the size, the encoder's map of that size beside it (none at the last step), two convolutions"""

    def __init__(self, before, beside, maps):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(before + beside, maps, 3, 1, 1, bias=False), nn.BatchNorm2d(maps)
        self.conv2, self.bn2 = nn.Conv2d(maps, maps, 3, 1, 1, bias=False), nn.BatchNorm2d(maps)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, beside=None):
        x = nn.functional.interpolate(x, scale_factor=2.0, mode='nearest')
        x = x if beside is None else torch.cat([x, beside], 1)
        return self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x))))))


class LesionNet(nn.Module):
    """A U-Net on a ResNet-34: a photograph [n, 3, H, W] in, one map of logits per kind of lesion [n, kinds, H, W] out; H and W
    are multiples of 32. The encoder has the names torchvision gives its ResNet-34. The decoder is that of the usual U-Net with
    this encoder: five steps up with 256, 128, 64, 32 and 16 maps."""

    def __init__(self, kinds=4):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64)
        self.relu, self.maxpool = nn.ReLU(inplace=True), nn.MaxPool2d(3, 2, 1)
        before = 64
        for n, (maps, blocks) in enumerate(zip(WIDTHS, BLOCKS), 1):
            setattr(self, 'layer%d' % n, nn.Sequential(*[Block(before if b == 0 else maps, maps, 2 if b == 0 and n > 1 else 1) for b in range(blocks)]))
            before = maps
        beside = (256, 128, 64, 64, 0)                           # the encoder's maps at 1/16, 1/8, 1/4 and 1/2 of the size; none at the full size
        self.up = nn.ModuleList(Up(b, s, m) for b, s, m in zip((512,) + UP[:-1], beside, UP))
        self.head = nn.Conv2d(UP[-1], kinds, 3, 1, 1)

    def forward(self, x):
        half = self.relu(self.bn1(self.conv1(x)))
        quarter = self.layer1(self.maxpool(half))
        eighth = self.layer2(quarter)
        sixteenth = self.layer3(eighth)
        x = self.layer4(sixteenth)
        for up, beside in zip(self.up, (sixteenth, eighth, quarter, half, None)):
            x = up(x, beside)
        return self.head(x)


def load(checkpoint, pos_weight=10.0, kinds=4):
    """{'model', 'prepare', 'offset'} for the card. pos_weight: how many times a lesion pixel counted in the training's loss."""
    from medgemma_tools.torch_tools import GaussianWeights
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    network = LesionNet(kinds)
    network.load_state_dict({name: value for name, value in state.items() if not name.endswith(('_hess', '_precision'))})
    spread = {name: state[name + '_precision'].rsqrt() for name, _ in network.named_parameters() if name + '_precision' in state}
    if spread:                                                               # a Bayesian checkpoint: every pass draws its weights
        if len(spread) != len(list(network.named_parameters())):
            raise ValueError('%s holds the precision of some weights and not of others' % checkpoint)
        GaussianWeights(network, spread)
    return {'model': network, 'prepare': prepare, 'offset': math.log(pos_weight)}


# ------------------------------------------------------------------------------------- pretrained binary localizer (MIT)
PRETRAINED_REPO = 'ClementP/fundus-lesions-segmentation-unet_seresnext50_32x4d'
PRETRAINED_REV = 'a2cfcb594e483d8baa17f24e1152009641cb9847'
PRETRAINED_FILE = 'model.safetensors'


class _ConvBNReLU(nn.Sequential):
    def __init__(self, in_c, out_c):
        super().__init__(nn.Conv2d(in_c, out_c, 3, padding=1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True))


class _DecoderBlock(nn.Module):
    def __init__(self, in_c, skip_c, out_c):
        super().__init__()
        self.conv1 = _ConvBNReLU(in_c + skip_c, out_c)
        self.conv2 = _ConvBNReLU(out_c, out_c)

    def forward(self, x, skip=None):
        x = nn.functional.interpolate(x, scale_factor=2.0, mode='nearest')
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv2(self.conv1(x))


class PretrainedBinaryLesionNet(nn.Module):
    """Pretrained fundus lesion U-Net (SE-ResNeXt50-32x4d, MIT license: ClementP/fundus-lesions-segmentation-unet_seresnext50_32x4d,
    trained on DDR, FGADR, IDRiD, MESSIDOR and Retinal-Lesions at 1,024 x 1,024). Collapses its 5 softmax outputs
    [BG, CTW, EX, HE, MA] into one binary 'suspicious lesion' logit map [n, 1, H, W] so sigmoid(out) == 1 - p(background)."""

    def __init__(self):
        super().__init__()
        import timm
        self.encoder = nn.Module()
        self.encoder.model = timm.create_model('seresnext50_32x4d', features_only=True, pretrained=False)
        self.decoder = nn.Module()
        self.decoder.blocks = nn.ModuleList([
            _DecoderBlock(2048, 1024, 256),
            _DecoderBlock(256, 512, 128),
            _DecoderBlock(128, 256, 64),
            _DecoderBlock(64, 64, 32),
            _DecoderBlock(32, 0, 16),
        ])
        self.segmentation_head = nn.Sequential(nn.Conv2d(16, 5, 3, padding=1))

    def forward(self, x):
        feats = self.encoder.model(x)
        h = feats[-1]
        for blk, skip in zip(self.decoder.blocks, (feats[3], feats[2], feats[1], feats[0], None)):
            h = blk(h, skip)
        probs = torch.softmax(self.segmentation_head(h).float(), dim=1)
        p_lesion = (1.0 - probs[:, :1]).clamp(1e-6, 1.0 - 1e-6)
        return torch.log(p_lesion / (1.0 - p_lesion))


def load_pretrained(checkpoint=None):
    """Load the public MIT-licensed pretrained binary fundus lesion localizer (ClementP/fundus-lesions-segmentation-unet_seresnext50_32x4d).
    If `checkpoint` is omitted, fetches the pinned safetensors file from Hugging Face Hub."""
    from safetensors.torch import load_file
    if not checkpoint:
        from huggingface_hub import hf_hub_download
        checkpoint = hf_hub_download(PRETRAINED_REPO, PRETRAINED_FILE, revision=PRETRAINED_REV)
    state = load_file(str(checkpoint), device='cpu')
    state = {k[len('model.'):] if k.startswith('model.') else k: v for k, v in state.items()}
    network = PretrainedBinaryLesionNet()
    network.load_state_dict(state, strict=True)
    return {'model': network, 'prepare': prepare}


# ------------------------------------------------------------------------------------- the image
def prepare(image):
    """a photograph (PIL) -> (float tensor [3, 1024, 1024], the part of the photograph it shows: left, top, width, height in
    pixels of the photograph; where the round field is cut off by the photograph's edge, that square reaches beyond it)"""
    import cv2

    from fundus_crop import cut, place                                       # beside this file, where the card's modules are looked for
    pixels = np.asarray(eight_bits(image).convert('RGB'))
    where = place(pixels)
    square = cv2.resize(cut(pixels, where), (SIDE, SIDE), interpolation=cv2.INTER_AREA if where['side'] >= SIDE else cv2.INTER_CUBIC)
    return as_input(square), (where['left'] - where['pad_left'], where['top'] - where['pad_top'], where['side'], where['side'])


def as_input(square):
    """the round field as 8-bit pixels [side, side, 3] -> the float tensor [3, side, side] the network reads"""
    x = torch.from_numpy(np.ascontiguousarray(square)).permute(2, 0, 1).float() / 255
    return (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]
