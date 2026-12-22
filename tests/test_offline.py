"""The app that runs on the phone (offline.py, web/): the network as a file with its randomness, the image as the phone
prepares it, the rule alone, and the phone's arithmetic (web/core.js, run by node) against Python's."""
import base64
import contextlib
import copy
import hashlib
import io
import json
import shutil
import subprocess
import tarfile
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip('torch')
pytest.importorskip('onnxruntime')
pytest.importorskip('onnxscript')

from medgemma_tools import ClassifierTool, cli, display, offline  # noqa: E402
from medgemma_tools.torch_tools import GaussianWeights, TorchPredictor, mc_passes  # noqa: E402

HOW = dict(size=8, colour='grey', mean=0.5, std=0.25)
CHECK = Path(__file__).resolve().parent / 'offline_check.js'
MODEL = '''import numpy as np
import torch


def load():
    model = torch.nn.Sequential(torch.nn.Conv2d(1, 32, 1), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Dropout(0.1), torch.nn.Linear(32, 1))
    with torch.no_grad():
        model[0].weight.fill_(1.0), model[0].bias.zero_(), model[4].weight.fill_(3 / 32), model[4].bias.zero_()
    return model


def to_tensor(image):
    return torch.from_numpy((np.asarray(image.convert('L'), dtype=np.float32)[None] / 255 - 0.5) / 0.25)
'''
CARD = '''name: classify_lesion
description: Reads one photograph of the skin.
modality: photograph of the skin
labels: [lesion]
loader: model:load
preprocess: model:to_tensor
samples: 12
mc_dropout: true
offline: {size: 8, colour: grey, mean: 0.5, std: 0.25}
'''


def bright():
    """a network that answers by the brightness of the image: 32 copies of the mean of the prepared image, a light dropout, and
    logit = 3 x that mean when nothing is dropped"""
    model = torch.nn.Sequential(torch.nn.Conv2d(1, 32, 1), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Dropout(0.1), torch.nn.Linear(32, 1))
    with torch.no_grad():
        model[0].weight.fill_(1.0), model[0].bias.zero_(), model[4].weight.fill_(3 / 32), model[4].bias.zero_()
    return model.eval()


def to_tensor(image):
    return torch.from_numpy((np.asarray(image.convert('L'), dtype=np.float32)[None] / 255 - 0.5) / 0.25)


class Precisions:
    """a posterior kept as the continual-learning benchmark keeps it: (weight, h, precision), drawn by hooks on the network"""

    def __init__(self, model, sd):
        self.kept, self.held = [(p, torch.ones_like(p), torch.full_like(p, sd ** -2.0)) for p in model.parameters()], None
        model.register_forward_pre_hook(self.draw)
        model.register_forward_hook(self.restore)

    def entries(self):
        return self.kept

    @torch.no_grad()
    def draw(self, module, args):
        self.held = [(p, p.detach().clone()) for p, _, _ in self.kept]
        for p, _, precision in self.kept:
            p.add_(torch.randn_like(p) / precision.sqrt())

    @torch.no_grad()
    def restore(self, *unused):
        for p, mean in self.held:
            p.copy_(mean)


def grey(brightness, size=(8, 8)):
    return Image.new('L', size, int(brightness))


def cases(n=400):
    """images of one brightness each, with a little noise; the finding is mostly there where the image is brighter than the middle"""
    rng = np.random.RandomState(0)
    for i, brightness in enumerate(rng.uniform(40, 215, n)):
        pixels = np.clip(brightness + rng.normal(0, 4, (8, 8)), 0, 255).astype(np.uint8)
        yield {'id': 'v%d' % i, 'image': Image.fromarray(pixels), 'y': {'lesion': float(brightness + rng.normal(0, 12) > 128)}, 'person': 'p%d' % i}


def archive(tmp_path, monkeypatch, names=None):
    """a stand-in for the archive of the runtime (the real one is fetched from the registry), and its checksum as the expected one"""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:gz') as tar:
        for name in names or offline.RUNTIME['files']:
            data = ('// %s' % name).encode()
            info = tarfile.TarInfo('package/dist/' + name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    path = tmp_path / 'runtime.tgz'
    path.write_bytes(buffer.getvalue())
    monkeypatch.setitem(offline.RUNTIME, 'sha512', hashlib.sha512(buffer.getvalue()).hexdigest())
    return str(path)


@pytest.fixture(scope='module')
def app(tmp_path_factory):
    """the app of the brightness network, made by the command line from a card"""
    folder = tmp_path_factory.mktemp('app')
    (folder / 'model.py').write_text(MODEL, encoding='utf-8')
    (folder / 'tool.yaml').write_text(CARD, encoding='utf-8')
    (folder / 'images').mkdir()
    lines = ['id,image,person,lesion']
    for case in cases():
        case['image'].save(folder / 'images' / (case['id'] + '.png'))
        lines.append('%s,images/%s.png,%s,%d' % (case['id'], case['id'], case['person'], case['y']['lesion']))
    (folder / 'validation.csv').write_text('\n'.join(lines), encoding='utf-8')
    with pytest.MonkeyPatch.context() as patch:
        runtime = archive(folder, patch)
        (folder / 'tool.known.npz').touch()
        with contextlib.redirect_stdout(io.StringIO()) as said:
            cli.main(['offline', str(folder / 'tool.yaml'), '--cases', str(folder / 'validation.csv'), '--out', str(folder / 'out'), '--runtime', runtime])
        assert 'The tool refers images of another kind than those it knows. The app does not: the phone has no such check.' in said.getvalue()
    with open(folder / 'out' / 'config.json', encoding='utf-8') as f:
        return folder / 'out', json.load(f)


# ---------------------------------------------------------------------- the image
def test_the_weights_of_the_resize_worked_out_by_hand():
    # 4 pixels into 2: the first output pixel is centred at 1, a triangle of half-width 2 around it reaches pixels 0, 1, 2
    # at distances 0.5, 0.5, 1.5 -> 0.75, 0.75, 0.25, which sum to 1.75
    assert np.allclose(offline.weights(4, 2), [[3 / 7, 3 / 7, 1 / 7, 0], [0, 1 / 7, 3 / 7, 3 / 7]])
    assert np.array_equal(offline.weights(5, 5), np.eye(5))                         # the same size: nothing is changed
    assert np.allclose(offline.weights(2, 4), [[1, 0], [0.75, 0.25], [0.25, 0.75], [0, 1]])       # made larger: between the two nearest


def test_prepare_scales_resizes_and_normalises():
    how = offline.check_how(HOW)
    assert offline.prepare(grey(255), how).shape == (1, 8, 8)
    assert np.allclose(offline.prepare(grey(255), how), 2.0) and np.allclose(offline.prepare(grey(0), how), -2.0)     # (1 - 0.5) / 0.25
    halves = Image.fromarray(np.repeat(np.array([[0, 255]], dtype=np.uint8), 16, 1).reshape(1, 32).repeat(32, 0))     # dark left half, bright right half
    # 32 pixels into 2: the triangle of the left output pixel is centred at 8 with half-width 16, so it reaches 8 pixels into the bright half.
    # Their weights sum to 2, those of the 16 dark pixels to 12: the left pixel is 2 / 14 bright.
    assert np.allclose(offline.prepare(halves, offline.check_how(dict(size=[1, 2], colour='grey'))), [[[1 / 7, 6 / 7]]])
    colour = offline.prepare(Image.new('RGB', (5, 3), (255, 0, 51)), offline.check_how(dict(size=[3, 5], mean=[0, 0, 0.2], std=[1, 2, 1])))
    assert colour.shape == (3, 3, 5) and np.allclose(colour[:, 0, 0], [1.0, 0.0, 0.0])


def test_the_resize_is_the_antialiased_bilinear_one():
    rng = np.random.RandomState(0)
    for (h, w), size in (((37, 53), [16, 24]), ((9, 7), [16, 24]), ((64, 64), [20, 20])):
        image = Image.fromarray(rng.randint(0, 256, (h, w, 3)).astype(np.uint8))
        ours = offline.prepare(image, offline.check_how(dict(size=size)))
        theirs = torch.nn.functional.interpolate(torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].double() / 255, size=size, mode='bilinear', antialias=True)[0]
        assert np.abs(ours - theirs.numpy()).max() < 1e-6                           # torch's, on a float image
        pil = np.asarray(image.resize((size[1], size[0]), Image.BILINEAR), dtype=np.float64).transpose(2, 0, 1) / 255
        assert np.abs(ours - pil).max() <= 1.01 / 255                               # PIL's, which rounds to whole grey levels on the way


def test_the_image_as_a_browser_hands_it_over():
    rng = np.random.RandomState(1)
    image = Image.fromarray(rng.randint(0, 256, (6, 6, 3)).astype(np.uint8))
    how = offline.check_how(dict(size=6, colour='grey'))
    assert np.allclose(offline.prepare(image, how)[0] * 255, np.asarray(image.convert('L')))          # grey as PIL makes it
    clear = Image.new('RGBA', (6, 6), (0, 0, 0, 0))                                 # fully transparent: a browser shows the page's white through it
    assert np.allclose(offline.prepare(clear, how), 1.0)
    turned = io.BytesIO()                                                           # a phone's photograph: stored on its side, with a note how to turn it
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.fromarray(np.array([[0, 255]], dtype=np.uint8)).save(turned, 'PNG', exif=exif)
    assert offline.pixels(Image.open(io.BytesIO(turned.getvalue())))[:, 0, 0].tolist() == [0, 255]     # shown upright: the two pixels stand above each other
    with pytest.raises(ValueError, match='8-bit'):
        offline.prepare(Image.fromarray(np.zeros((4, 4), dtype=np.uint16)), how)


def test_a_declaration_that_cannot_be_is_refused():
    assert offline.check_how(dict(size=4, mean=0.5)) == dict(size=[4, 4], colour='rgb', mean=[0.5] * 3, std=[1.0] * 3)
    for wrong in ({}, dict(size=0), dict(size=8, colour='hsv'), dict(size=8, std=0), dict(size=8, mean=[1, 2]), dict(size=8, crop=4)):
        with pytest.raises(ValueError):
            offline.check_how(wrong)


# ---------------------------------------------------------------------- the network as a file
def exported(model, tmp_path, samples=1, name='model_0.onnx', random=False):
    assert offline.write_network(model, 'sigmoid', torch.zeros(1, 1, 8, 8), tmp_path / name) == random
    return offline.Runner([tmp_path / name], samples, offline.check_how(HOW))


def test_a_network_that_gives_one_answer_gives_it_in_the_file(tmp_path):
    runner = exported(bright(), tmp_path)
    x = offline.prepare(grey(192), offline.check_how(HOW))                          # (192 / 255 - 0.5) / 0.25 = 1.0118 -> logit 3.0353
    assert np.allclose(runner.passes(x), 1 / (1 + np.exp(-3 * (192 / 255 - 0.5) / 0.25)), atol=1e-5)
    assert np.array_equal(runner.one(0, x, 2)[0], runner.one(0, x, 2)[1])
    assert offline.same_passes(bright(), 'sigmoid', runner, 0, x)['passes'] == 1


@pytest.mark.parametrize('kind', ['dropout', 'gaussian', 'precisions'])
def test_the_randomness_of_a_network_is_moved_with_it(tmp_path, kind):
    torch.manual_seed(0)
    model = bright()
    if kind == 'dropout':
        TorchPredictor(model, mc_dropout=True)
    elif kind == 'gaussian':
        GaussianWeights(model, {'4.weight': 0.02})
    else:
        Precisions(model, 0.02)
    before, hooks = copy.deepcopy(model.state_dict()), len(model._forward_pre_hooks)
    runner = exported(model, tmp_path, random=True)
    x = offline.prepare(grey(192), offline.check_how(HOW))
    there = runner.one(0, x, 2000)[:, 0]
    here = mc_passes(model, torch.from_numpy(x)[None], 2000)[:, 0, 0]
    assert len(set(there.round(6))) > 4                                             # the passes of the file differ
    assert abs(there.mean() - here.mean()) < 5 * np.sqrt((there.var() + here.var()) / 2000)
    assert 0.9 < there.std() / here.std() < 1.1
    if kind == 'gaussian':                                                          # 32 weights with s.d. 0.02 on an input of 1.0118: the logit has s.d. 0.02 x sqrt(32) x 1.0118
        assert abs(np.log(there / (1 - there)).std() - 0.1145) < 0.01
    offline.same_passes(model, 'sigmoid', runner, 0, x, random=True)
    # the network is as it was: its layers, its hooks, its trained weights
    assert isinstance(model[3], torch.nn.Dropout) and len(model._forward_pre_hooks) == hooks
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())


def test_a_file_with_frozen_randomness_is_refused(tmp_path):
    model = bright()
    TorchPredictor(model, mc_dropout=True)
    torch.onnx.export(model, (torch.zeros(1, 1, 8, 8),), str(tmp_path / 'plain.onnx'), dynamo=True, external_data=False, input_names=['x'], output_names=['p'], verbose=False)
    plain = offline.Runner([tmp_path / 'plain.onnx'], 1, offline.check_how(HOW))    # a plain conversion: the runtime switches the dropout off
    x = offline.prepare(grey(192), offline.check_how(HOW))
    assert len(set(plain.one(0, x, 20)[:, 0])) == 1
    # read without an activation, the frozen file gives exactly the mean of the network's passes (dropout keeps the mean of a sum):
    # nothing but the missing spread tells the two apart
    assert abs(plain.one(0, x, 1)[0, 0] - mc_passes(model, torch.from_numpy(x)[None], 2000, activation='none').mean()) < 0.02
    with pytest.raises(ValueError, match='the passes of the file agree with each other'):
        offline.same_passes(model, 'none', plain, 0, x, random=True)


def test_a_file_of_another_network_is_refused(tmp_path):
    runner = exported(bright(), tmp_path)
    other = bright()
    with torch.no_grad():
        other[4].weight.fill_(0.1)
    with pytest.raises(ValueError, match='not the same function'):
        offline.same_passes(other, 'sigmoid', runner, 0, offline.prepare(grey(192), offline.check_how(HOW)))


def test_an_ensemble_is_one_file_per_member(tmp_path, monkeypatch):
    second = bright()
    with torch.no_grad():
        second[4].weight.fill_(2 / 32)
    tool = ClassifierTool.from_torch([bright(), second], 'classify_lesion', 'Reads one photograph of the skin.', ['lesion'], preprocess=to_tensor)
    tool.learn_known([{'image': grey(v)} for v in range(150, 190)], refused=0.05)
    made = offline.export(tool, cases(), tmp_path / 'out', HOW, runtime=archive(tmp_path, monkeypatch), say=lambda text: None)
    assert sorted(f.name for f in (tmp_path / 'out').glob('model_*.onnx')) == ['model_0.onnx', 'model_1.onnx']
    x = (192 / 255 - 0.5) / 0.25
    assert np.allclose(made['tool'].predict(grey(192))[:, 0], [1 / (1 + np.exp(-3 * x)), 1 / (1 + np.exp(-2 * x))], atol=1e-5)
    assert made['limits']['samples'] == 2 and tool.limits is None                   # the limits are the app's; the tool itself is left as it was
    assert made['tool'].known is None and tool.known is not None                    # the phone has no such check


def test_the_phone_draws_as_the_tool_does_whoever_else_uses_its_network(tmp_path, monkeypatch):
    network, how = bright(), dict(name='classify_lesion', description='Reads one photograph of the skin.', labels=['lesion'], preprocess=to_tensor)
    tool = ClassifierTool.from_torch(network, samples=12, mc_dropout=True, **how)
    ClassifierTool.from_torch(network, **how)                                       # the same one without dropout, made later to compare the two
    twice = [case for case in cases() for _ in range(2)]                            # and two images of each of the 400 people, one without a name
    twice[0] = {k: v for k, v in twice[0].items() if k != 'person'}
    made = offline.export(tool, twice, tmp_path / 'out', HOW, runtime=archive(tmp_path, monkeypatch), say=lambda text: None)
    assert len(np.unique(made['tool'].predict(grey(192)))) > 1 and made['limits']['cases'] == 401


def test_a_large_network_goes_to_the_phone_in_parts(tmp_path, monkeypatch):
    tool = ClassifierTool.from_torch(bright(), 'classify_lesion', 'Reads one photograph of the skin.', ['lesion'], preprocess=to_tensor)
    offline.write_network(bright(), 'sigmoid', torch.zeros(1, 1, 8, 8), tmp_path / 'whole.onnx')
    whole = (tmp_path / 'whole.onnx').read_bytes()
    monkeypatch.setattr(offline, 'PART', 1000)                                      # a browser does not keep one file of hundreds of megabytes
    offline.export(tool, cases(), tmp_path / 'out', HOW, runtime=archive(tmp_path, monkeypatch), say=lambda text: None)
    config = json.loads((tmp_path / 'out' / 'config.json').read_text(encoding='utf-8'))
    model = config['models'][0]
    parts = [(tmp_path / 'out' / name).read_bytes() for name in model['parts']]
    assert len(parts) == -(-len(whole) // 1000) > 2 and all(len(part) == 1000 for part in parts[:-1]) and model['parts'][0] == 'model_0.onnx.part000'
    assert len(b''.join(parts)) == model['bytes'] == len(whole) and hashlib.sha256(b''.join(parts)).hexdigest() == model['sha256']     # joined in order, they are the file
    assert not (tmp_path / 'out' / 'model_0.onnx').exists() and set(model['parts']) <= set(config['files']) and 'model_0.onnx' not in config['files']
    offline.export(tool, cases(), tmp_path / 'out', HOW, runtime=archive(tmp_path, monkeypatch), say=lambda text: None)             # again into the same folder
    assert sorted(f.name for f in (tmp_path / 'out').glob('model_*')) == sorted(json.loads((tmp_path / 'out' / 'config.json').read_text(encoding='utf-8'))['models'][0]['parts'])


# ---------------------------------------------------------------------- what is refused at the export
def test_the_declared_preprocessing_must_be_the_tools(tmp_path, monkeypatch):
    def other(image):                                                               # the tool was validated on images scaled to -1..1; the card says -2..2
        return to_tensor(image) / 2
    tool = ClassifierTool.from_torch(bright(), 'classify_lesion', 'Reads one photograph of the skin.', ['lesion'], preprocess=other)
    with pytest.raises(ValueError, match="does not describe the tool's preprocessing"):
        offline.export(tool, cases(), tmp_path / 'out', HOW, runtime=archive(tmp_path, monkeypatch), say=lambda text: None)


def test_what_cannot_be_moved_says_so(tmp_path, monkeypatch):
    function = ClassifierTool(lambda image: [0.5], 'classify_lesion', 'Reads one photograph of the skin.', ['lesion'])
    with pytest.raises(ValueError, match='tool on a function'):
        offline.export(function, cases(), tmp_path / 'out', HOW)
    tool = ClassifierTool.from_torch(bright(), 'classify_lesion', 'Reads one photograph of the skin.', ['lesion'], preprocess=to_tensor)
    with pytest.raises(ValueError, match='no validation cases'):
        offline.export(tool, [], tmp_path / 'out', HOW, say=lambda text: None)
    (tmp_path / 'other.tgz').write_bytes(b'not the archive')
    with pytest.raises(ValueError, match='another checksum'):                       # the runtime is taken only as the registry published it
        offline.export(tool, cases(), tmp_path / 'out', HOW, runtime=str(tmp_path / 'other.tgz'), say=lambda text: None)


# ---------------------------------------------------------------------- the rule alone
def limited(labels=('lesion',), exclude=()):
    tool = ClassifierTool(lambda image: [0.5] * len(labels), 'classify_lesion', 'Reads one photograph of the skin.', list(labels), exclude=exclude)
    findings = {f: dict(recalibration=[1.0, 0.0], limits={'interval': [0.2, 0.7]}) for f in tool.findings}
    tool.use_limits(dict(made_from=tool.made_from(), validated=True, samples=2, findings=findings))
    return tool


def test_the_rule_alone_reports_only_inside_the_limits():
    tool = limited(('lesion', 'scar'))
    out = offline.rule_result(tool, 'a', [[0.05, 0.9], [0.15, 0.8]])                # lesion ruled out, scar ruled in
    assert (out['action'], out['findings_present'], out['findings_absent']) == ('report', ['scar'], ['lesion'])
    assert out['why'].startswith('inside the validated limits') and out['model'] is None and out['validated']
    out = offline.rule_result(tool, 'b', [[0.05, 0.6], [0.15, 0.8]])                # the scar's interval reaches below 0.7: one finding outside is enough
    assert (out['action'], out['findings_present'], out['findings_absent'], out['why']) == ('refer', [], [], 'outside the validated limits')
    assert [f['verdict'] for f in out['findings']] == ['absent', 'refer']
    by_hand = ClassifierTool(lambda image: [0.5], 'classify_lesion', 'Reads one photograph of the skin.', ['lesion'])
    by_hand.set_limits(0.2, 0.7)
    with pytest.raises(ValueError, match='no validated limits'):                    # limits set by hand promise nothing, and here nothing else would check them
        offline.rule_result(by_hand, 'c', [[0.05]])


# ---------------------------------------------------------------------- the folder
def test_the_app_of_a_card(app):
    folder, config = app
    assert {'index.html', 'app.js', 'core.js', 'sw.js', 'config.json', 'manifest.webmanifest', 'icon-180.png', 'icon-512.png', 'model_0.onnx'} <= {f.name for f in folder.iterdir()}
    assert sorted(f.name for f in (folder / 'ort').iterdir()) == sorted(offline.RUNTIME['files'])
    assert config['title'] == 'Photograph of the skin' and config['samples'] == 12 and config['by'] == 'interval' and config['input'] == offline.check_how(HOW)
    assert config['limits']['validated'] and config['limits']['cases'] == 400 and config['limits']['samples'] == 12
    t_out, t_in = config['limits']['findings']['lesion']['limits']['interval']
    assert t_out is not None and t_in is not None and t_out < t_in                  # brightness tells the cases apart, so both sides open
    assert config['models'] == [dict(file='model_0.onnx', sha256=offline.checksum(folder / 'model_0.onnx'), bytes=(folder / 'model_0.onnx').stat().st_size, parts=['model_0.onnx'])]
    # the app keeps every file of the folder, and the keeper carries the version, so a new export is fetched anew
    assert set(config['files']) == {'./', 'config.json'} | {str(f.relative_to(folder)).replace('\\', '/') for f in folder.rglob('*') if f.is_file() and f.name != 'sw.js'}
    assert "const VERSION = '%s';" % config['version'] in (folder / 'sw.js').read_text(encoding='utf-8')
    assert json.loads((folder / 'manifest.webmanifest').read_text(encoding='utf-8'))['display'] == 'standalone'


def test_no_validation_image_goes_into_the_app(app):
    folder, config = app
    assert not [f for f in folder.rglob('*') if f.suffix in ('.png', '.jpg') and not f.name.startswith('icon-')]
    held = [Image.open(io.BytesIO(base64.b64decode(one['png']))) for one in config['vectors']['chain']]
    assert len(held) == 2 and {image.size for image in held} <= {(97, 61), (8, 25)}                 # two made-up images, nothing else
    made_up = [np.asarray(offline.check_image(seed, *size)) for seed, size in enumerate(((61, 97), (25, 8), (61, 97), (25, 8)))]
    assert all(any(np.array_equal(np.asarray(image), one) for one in made_up) for image in held)
    assert all(set(one) == {'png', 'sum', 'at', 'values', 'mean', 'sd', 'passes', 'mode'} for one in config['vectors']['chain'])
    rest = json.dumps(dict(config, vectors=config['vectors']['rule']))             # everything but the two made-up images: no path and no name of a case
    assert 'images/' not in rest and '"v0"' not in rest and 'v0.png' not in rest and 'validation' not in rest


def test_the_examples_of_the_app_are_what_python_gives(app):
    folder, config = app
    runner = offline.Runner([folder / 'model_0.onnx'], config['samples'], config['input'])
    for one in config['vectors']['chain']:
        x = offline.prepare(Image.open(io.BytesIO(base64.b64decode(one['png']))), config['input'])
        assert abs(float(x.astype(np.float64).sum()) - one['sum']) < 1e-9 and np.allclose(x.ravel()[one['at']], one['values'])
        again = np.stack([runner.passes(x) for _ in range(20)])
        assert abs(again.mean() - one['mean'][0]) < 5 * one['sd'][0] * np.sqrt(1 / again.size + 1 / one['passes']) + 1e-3
        assert one['sd'][0] > 0 and 1 / one['passes'] <= one['mode'] < 0.5             # the passes differ on the examples that were kept
    verdicts = {one['result']['findings'][0]['verdict'] for one in config['vectors']['rule']}
    assert verdicts == {'absent', 'present', 'refer'}                               # the examples of the rule reach every verdict
    assert all(one['card'] == display.result_card(one['result']) for one in config['vectors']['rule'])


def test_the_folder_is_served_with_the_types_a_browser_insists_on(app, tmp_path):
    folder, config = app
    httpd = offline.server(folder, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        types = {}
        for name in ('', 'ort/ort-wasm-simd-threaded.wasm', 'ort/ort-wasm-simd-threaded.mjs', 'manifest.webmanifest', 'sw.js', 'model_0.onnx'):
            with urllib.request.urlopen('http://127.0.0.1:%d/%s' % (httpd.server_address[1], name)) as answer:
                types[name] = answer.headers['Content-Type'].split(';')[0], answer.headers['Cache-Control']
        assert types == {'': ('text/html', 'no-cache'), 'ort/ort-wasm-simd-threaded.wasm': ('application/wasm', 'no-cache'),
                         'ort/ort-wasm-simd-threaded.mjs': ('text/javascript', 'no-cache'), 'manifest.webmanifest': ('application/manifest+json', 'no-cache'),
                         'sw.js': ('text/javascript', 'no-cache'), 'model_0.onnx': ('application/octet-stream', 'no-cache')}
    finally:
        httpd.shutdown()
        httpd.server_close()
    with pytest.raises(ValueError, match='holds no app'):
        offline.server(tmp_path)


# ---------------------------------------------------------------------- the phone's arithmetic
@pytest.fixture(scope='module')
def phone(app, tmp_path_factory):
    """what web/core.js gives, run by node, for images and passes made here"""
    node = shutil.which('node')
    if node is None:
        pytest.skip('node is not installed: the arithmetic of the phone is not run')
    folder, config = app
    rng, tmp = np.random.RandomState(2), tmp_path_factory.mktemp('phone')
    images = [rng.randint(0, 256, size + (3,)).astype(np.uint8) for size in ((8, 8), (5, 13), (40, 23), (19, 64))]
    colours = dict(config, input=offline.check_how(dict(size=[6, 10], mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])))
    centres = np.concatenate([rng.uniform(0, 1, 250), rng.uniform(0, 0.02, 25), rng.uniform(0.98, 1, 25)])
    samples = [np.clip(c + rng.normal(0, rng.uniform(0, 0.2), (12, 1)), 0, 1) for c in centres]
    other = copy.deepcopy(config)
    other['limits']['findings']['lesion']['limits']['interval'][0] += 0.3
    first = config['vectors']['chain'][0]
    x = offline.prepare(Image.open(io.BytesIO(base64.b64decode(first['png']))), config['input'])
    passes = dict(same=[[first['mean'][0] + d] for d in np.linspace(-1, 1, 12) * first['sd'][0]], frozen=[[first['mean'][0]]] * 12, few=[[first['mean'][0]]] * 3,
                  elsewhere=[[min(1.0, first['mean'][0] + 6 * first['sd'][0] + 0.01 + d)] for d in np.linspace(-1, 1, 12) * first['sd'][0]])
    # the most common answer at the export had a share of 0.25: 12 passes agree by chance once in 0.25 ^ 11 = 4 million, 3 passes once in 16
    one, still = dict(first, mode=0.25), dict(first, mode=1.0, sd=[0.0])

    def run(config, images):
        asked = dict(config=config, images=[dict(rgba=np.dstack([image, np.full(image.shape[:2], 255, np.uint8)]).ravel().tolist(), width=image.shape[1], height=image.shape[0])
                                            for image in images],
                     cases=[dict(id='n%d' % i, samples=s.tolist()) for i, s in enumerate(samples)] + [dict(id='short', samples=samples[0][:5].tolist()),
                                                                                                       dict(id='logits', samples=(samples[0] + 3).tolist())],
                     otherLimits=other, chain=dict(prepared=x.ravel().tolist(), samples=passes, one=one, still=still))
        (tmp / 'asked.json').write_text(json.dumps(asked), encoding='utf-8')
        done = subprocess.run([node, str(CHECK), str(offline.WEB / 'core.js'), str(tmp / 'asked.json')],
                              capture_output=True, text=True, encoding='utf-8')
        assert done.returncode == 0, done.stderr[-2000:]
        return json.loads(done.stdout)
    return dict(config=config, images=images, colours=colours, samples=samples, grey=run(config, images), rgb=run(colours, images))



def test_the_phone_prepares_an_image_as_python_does(phone):
    assert np.allclose([w['k'] for w in phone['grey']['weights']], [[3 / 7, 3 / 7, 1 / 7], [1 / 7, 3 / 7, 3 / 7]]) and [w['lo'] for w in phone['grey']['weights']] == [0, 1]
    for name, config in (('grey', phone['config']), ('rgb', phone['colours'])):
        for image, theirs in zip(phone['images'], phone[name]['prepared']):
            ours = offline.prepare(Image.fromarray(image), config['input'])
            assert len(theirs) == ours.size and np.abs(np.asarray(theirs) - ours.ravel()).max() < 1e-6


def test_the_phone_reads_the_passes_as_python_does(app, phone):
    folder, config = app
    tool = ClassifierTool(lambda image: [0.5], 'classify_lesion', 'Reads one photograph of the skin.', ['lesion'], modality='photograph of the skin')
    tool.version = config['limits']['made_from']['version']
    tool.use_limits(config['limits'])
    seen = set()
    for i, samples in enumerate(phone['samples']):
        ours, theirs = offline.rule_result(tool, 'n%d' % i, samples), phone['grey']['results'][i]
        assert json.loads(json.dumps(ours)) == theirs, 'case %d' % i               # every number as it is shown, every word
        assert phone['grey']['cards'][i] == display.result_card(ours)
        seen.add((ours['action'], ours['findings'][0]['verdict']))
    assert seen == {('report', 'absent'), ('report', 'present'), ('refer', 'refer')}
    short, logits = phone['grey']['results'][-2:]
    assert 'passes per case' in short['error'] and 'no probabilities' in logits['error']     # an interval of other passes, and numbers that are no probabilities


def test_the_phone_checks_itself_against_the_export(phone):
    checks = phone['grey']
    assert checks['rule'] == '' and checks['preparedRight'] == ''
    assert 'another result' in checks['ruleWithOtherLimits']                        # limits other than the export's
    assert 'prepared differently (value' in checks['preparedMoved']                 # every pixel one place on: the same sum, other values
    assert 'prepared differently (sum' in checks['preparedSingle']                  # one pixel changed, at a place that is not looked at singly
    assert checks['passes']['same'] == ''
    assert 'do not differ' in checks['passes']['frozen']                            # a runtime that froze the randomness
    assert checks['passes']['few'] == ''                                            # three passes that agree can be chance, and are not held against the phone
    assert 'where the export had' in checks['passes']['elsewhere']                  # a network that answers something else
    one_answer = checks['passesOfOneAnswer']                                        # against a network that gave one answer at the export
    assert one_answer['frozen'] == '' and 'did not at the export' in one_answer['same']
