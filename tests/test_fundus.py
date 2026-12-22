"""The example for fundus photographs (examples/fundus): its crop, its preparation, its loader and its limits. The weights
are not public, so a network of two numbers stands in for the real one, and a made-up photograph for a real one: a disc
of one colour on black, whose centre and radius are known.
"""
import importlib.util
import io
import json
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from medgemma_tools import tool_from_card
from medgemma_tools.cards import load_card

cv2 = pytest.importorskip('cv2')
torch = pytest.importorskip('torch')

EXAMPLE = Path(__file__).resolve().parent.parent / 'examples' / 'fundus'
COLOUR = (180, 90, 40)


def module(name):
    spec = importlib.util.spec_from_file_location('fundus_example_' + name, EXAMPLE / (name + '.py'))
    made = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(made)
    return made


F, C, L = module('fundus'), module('fundus_crop'), module('limits')


def photograph(height, width, row, column, radius, surround=0):
    """(pixels, 1 where the disc is)"""
    rows, columns = np.ogrid[:height, :width]
    disc = (rows - row) ** 2 + (columns - column) ** 2 <= radius ** 2
    return np.where(disc[:, :, None], np.uint8(COLOUR), np.uint8(surround)), disc


# ------------------------------------------------------------------ the crop
# The radius is looked for in a band along the edge, 3 pixels to each side of it at these widths (2 (width // 400) + 1 = 5 or 7 pixels
# in all), so the side of the square is that of the disc give or take 6.
def around(side, radius):
    return abs(side - 2 * radius) <= 6


def test_the_crop_is_the_round_field_in_the_middle_of_a_square():
    pixels, disc = photograph(900, 1200, 430, 640, 400)
    pixels[430:450, 640:670] = (12, 6, 5)                                    # a dark spot inside: part of the field, however dark
    pixels[20:60, 20:200] = 255                                             # a label beside it
    out = C.field(pixels)
    assert out.shape[0] == out.shape[1] and around(out.shape[0], 400)
    rows, columns = np.nonzero(out.sum(2) > 0)
    assert abs((rows.min() + rows.max()) / 2 - out.shape[0] / 2) <= 2 and abs((columns.min() + columns.max()) / 2 - out.shape[0] / 2) <= 2
    assert 0.985 * disc.sum() <= len(rows) <= disc.sum() and not (out == 255).any()         # the disc (3 of 400 pixels of radius are 1.5 % of it), and the label is gone
    spot = (out == (12, 6, 5)).all(2)
    assert spot.sum() == 20 * 30 and (out[rows, columns] == COLOUR).all(1).sum() == len(rows) - 20 * 30          # nothing inside the field is changed


def test_a_field_cut_off_above_and_below_keeps_its_shape():
    pixels, _ = photograph(600, 1000, 300, 500, 400)
    out = C.field(pixels)
    assert out.shape[0] == out.shape[1] and around(out.shape[0], 400)
    lit = np.nonzero(out.sum((1, 2)))[0]
    assert len(lit) == 600 and abs(lit.min() - (out.shape[0] - 1 - lit.max())) <= 1          # black above and below, not stretched


def test_a_surround_that_is_not_quite_black():
    pixels, _ = photograph(900, 1200, 430, 640, 400, surround=14)
    assert around(C.field(pixels).shape[0], 400)


@pytest.mark.parametrize('pixels', [np.full((300, 400, 3), 120, np.uint8), np.zeros((300, 400, 3), np.uint8),
                                    np.random.RandomState(0).randint(90, 200, (300, 400, 3), dtype=np.uint8)], ids=['one colour', 'black', 'no dark around it'])
def test_without_a_dark_surround_the_picture_is_taken_whole(pixels):
    out = C.field(pixels)
    assert out.shape == (400, 400, 3) and (out[50:350] == pixels).all() and not out[:50].any() and not out[350:].any()


# ------------------------------------------------------------------ what the network is given
@pytest.fixture
def beside(monkeypatch):
    """the folder of the example is searched for modules, as it is when its card is loaded"""
    monkeypatch.syspath_prepend(str(EXAMPLE))
    monkeypatch.setitem(sys.modules, 'fundus_crop', C)


def test_the_preparation_is_that_of_the_validation(beside):
    T = pytest.importorskip('torchvision.transforms.v2')
    photo = Image.fromarray(photograph(900, 1200, 430, 640, 400)[0])
    x = F.prepare(photo)
    assert x.shape == (3, 224, 224) and x.dtype == torch.float32
    mean, std = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
    assert torch.allclose(x[:, 112, 112], (torch.tensor(COLOUR) / 255 - mean) / std, atol=0.05)          # one grey level is 0.017
    assert torch.allclose(x[:, 0, 0], -mean / std, atol=0.05)
    # the steps of the benchmark's evaluation, written out: 256 x 256 in 8 bits, float, torchvision's resize, ImageNet's numbers
    stored = F.as_stored(photo)
    assert stored.size == (256, 256) and stored.mode == 'RGB'
    reference = T.Resize((224, 224), antialias=True)(torch.from_numpy(np.array(stored)).permute(2, 0, 1).float().div_(255))
    assert torch.equal(x, (reference - mean[:, None, None]) / std[:, None, None])


def test_a_photograph_is_stored_as_the_validation_images_were(beside):
    # the steps written out, on a disc full of detail: on one of one colour a wrong filter or a left-out JPEG would not show
    photo, inside = photograph(900, 1200, 430, 640, 400)
    noise = np.random.default_rng(0).integers(0, 256, (90, 120, 3), dtype=np.uint8).repeat(10, 0).repeat(10, 1)
    photo = np.where(inside[..., None], photo // 2 + noise // 2, photo).astype(np.uint8)
    square = Image.fromarray(C.field(photo))
    assert square.width > 512
    buffer = io.BytesIO()
    square.resize((512, 512), Image.LANCZOS).save(buffer, 'JPEG', quality=95)
    assert np.array_equal(F.as_stored(Image.fromarray(photo)), Image.open(buffer).resize((256, 256), Image.LANCZOS))


def test_only_a_large_photograph_is_reduced_to_512_first(monkeypatch, beside):
    sizes, resize = [], Image.Image.resize
    monkeypatch.setattr(Image.Image, 'resize', lambda self, size, *how, **more: sizes.append((self.size, size)) or resize(self, size, *how, **more))
    F.as_stored(Image.fromarray(photograph(900, 1200, 430, 640, 400)[0]))
    large, sizes[:] = list(sizes), []
    F.as_stored(Image.fromarray(np.full((300, 300, 3), 120, np.uint8)))
    assert [to for _, to in large] == [(512, 512), (256, 256)] and sizes == [((300, 300), (256, 256))]


# ------------------------------------------------------------------ the loader, the card and its limits
MEANS, PRECISIONS = {'weight': [[2.0]], 'bias': [0.5]}, {'weight': [[4.0]], 'bias': [100.0]}


@pytest.fixture
def small(tmp_path, monkeypatch):
    """the example in a folder of its own, with weights of two numbers and limits as they come with the real ones. (the card, limits.json, what timm was asked for)"""
    asked = []

    def create_model(name, **how):
        asked.append((name, how))
        return torch.nn.Linear(1, 1)
    monkeypatch.setitem(sys.modules, 'timm', types.SimpleNamespace(create_model=create_model))
    monkeypatch.setattr(sys, 'path', list(sys.path))
    for name in ('fundus', 'fundus_crop'):
        monkeypatch.delitem(sys.modules, name, raising=False)
    folder = tmp_path / 'fundus'
    shutil.copytree(EXAMPLE, folder, ignore=shutil.ignore_patterns('__pycache__', '*.limits.json', '*.npz'))
    state = {k: torch.tensor(v) for k, v in MEANS.items()}
    state.update({k + '_precision': torch.tensor(v) for k, v in PRECISIONS.items()}, **{k + '_hess': torch.zeros(1) for k in MEANS})
    torch.save(state, tmp_path / 'weights_s3.pt')
    finding = 'diabetic retinopathy, moderate or worse'
    theirs = dict(made_from=dict(weights='/on/the/cluster/weights_s3.pt', samples=30, missed=0.05, false_alarm=0.05, findings=[finding]), cases=4000,
                  findings={finding: dict(recalibration=[0.9, 0.1], limits=dict(interval=[0.07, 0.51], probability=[0.05, 0.51]))})
    (tmp_path / 'limits.json').write_text(json.dumps(theirs), encoding='utf-8')
    monkeypatch.setenv('FUNDUS_DR', str(tmp_path))
    yield folder / 'tool.yaml', theirs, asked
    for name in ('fundus', 'fundus_crop'):
        sys.modules.pop(name, None)


def test_every_pass_draws_the_weights_from_their_gaussian(small):
    _, _, asked = small
    network = F.load(Path(small[0]).parent.parent / 'weights_s3.pt')
    assert asked == [('vit_base_patch14_dinov2', dict(pretrained=False, img_size=224, num_classes=1))]
    torch.manual_seed(0)
    with torch.no_grad():
        out = torch.stack([network(torch.ones(1, 1)) for _ in range(4000)])
    # at x = 1: weight + bias, N(2 + 0.5, 1/4 + 1/100). The bounds are four standard errors wide
    assert abs(out.mean() - 2.5) < 4 * 0.51 / 4000 ** 0.5 and abs(out.std() - 0.26 ** 0.5) < 4 * 0.51 / 8000 ** 0.5
    assert network.weight.item() == 2 and network.bias.item() == 0.5         # the trained values are put back


def test_weights_of_another_network_are_refused(small, tmp_path):
    state = torch.load(tmp_path / 'weights_s3.pt', weights_only=True)
    del state['bias']
    torch.save(state, tmp_path / 'other.pt')
    with pytest.raises(RuntimeError, match='bias'):
        F.load(tmp_path / 'other.pt')


def test_the_limits_that_came_with_the_weights_become_the_tools(small, capsys):
    card, theirs, _ = small
    L.main(card)
    assert 'absent up to 0.07, present from 0.51 (interval, 4000 validation cases)' in capsys.readouterr().out
    with pytest.warns(UserWarning, match='the known images it names are not there'):       # said at the start of the page too
        tool = tool_from_card(card)
    finding = tool.findings[0]
    assert tool.validated and tool.by == 'interval' and tool.limits['cases'] == 4000 and tool.limits['allowed']['delta'] is None
    assert tool.limits['findings'][finding] == theirs['findings'][finding]
    # 30 passes that agree: expit(0.9 logit(p) + 0.1) is 0.025 at 0.015, 0.525 at 0.5 and 0.188 at 0.15
    verdicts = tool.verdicts(np.tile([[0.015], [0.5], [0.15]], (30, 1, 1)))[finding]
    assert list(verdicts) == ['absent', 'present', 'refer']
    assert tool.made_from()['seed'] == tool.predict.seed == 0                    # every photograph meets the same 30 networks: a case read twice ...
    x = torch.ones(1, 1)
    first, again = tool.predict.passes(x), tool.predict.passes(x)
    assert first.shape == (30, 1, 1) and np.array_equal(first, again) and len(np.unique(first)) == 30        # ... gets the same 30 answers
    # other weights: the same limits are refused
    state = torch.load(tool.card['checkpoint'], weights_only=True)
    torch.save(dict(state, bias=torch.tensor([0.6])), tool.card['checkpoint'])
    with pytest.raises(ValueError, match='made from another network'):
        tool_from_card(card)


@pytest.mark.parametrize('change', [dict(samples=20), dict(weights='/on/the/cluster/weights_s2.pt'), dict(missed=0.1), dict(false_alarm=0.1), dict(findings=['glaucoma'])],
                         ids=lambda change: next(iter(change)))
def test_limits_of_something_else_are_refused(small, change):
    card, theirs, _ = small
    theirs['made_from'].update(change)
    with pytest.raises(ValueError, match='not of this card'):
        L.convert(theirs, tool_from_card(card, load_limits=False))


def test_the_card_says_what_it_needs(monkeypatch):
    monkeypatch.delenv('FUNDUS_DR', raising=False)
    with pytest.raises(KeyError, match='FUNDUS_DR'):
        load_card(EXAMPLE / 'tool.yaml')


def test_a_photograph_of_16_bits_is_refused_and_not_read_as_a_white_one(beside):
    with pytest.raises(ValueError, match='16 bits a pixel'):
        F.prepare(Image.fromarray(np.full((300, 300), 2600, dtype=np.uint16)))
