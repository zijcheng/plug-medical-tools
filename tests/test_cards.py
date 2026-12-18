"""Tools described in a file."""
import json
import textwrap

import numpy as np
import pytest

from medgemma_tools import Agent, MockLLM, tool_from_card
from medgemma_tools.cards import load_card

CARD = """
name: classify_chest_radiograph
description: Reads one frontal chest radiograph.
modality: chest radiograph
labels: [No Finding, Effusion, Cardiomegaly]
exclude: [No Finding]
loader: {module}:load
"""


def write(tmp_path, card=CARD, loader=None, name='card.yaml', **keys):
    """a card and the module of its loader in a folder of their own; the module's name is the folder's, so that every test imports its own"""
    module = 'loader_' + tmp_path.name.replace('-', '_')
    (tmp_path / (module + '.py')).write_text(textwrap.dedent(loader or """
        def load():
            return lambda image: [0.9, 0.04, 0.8]
    """), encoding='utf-8')
    text = (card + ''.join('%s: %s\n' % (k, json.dumps(v)) for k, v in keys.items())).replace('{module}', module)
    if name.endswith('.json'):
        import yaml
        text = json.dumps(yaml.safe_load(text))
    (tmp_path / name).write_text(text, encoding='utf-8')
    return str(tmp_path / name)


@pytest.mark.parametrize('name', ['card.yaml', 'card.json'])
def test_a_card_becomes_a_tool(tmp_path, name):
    tool = tool_from_card(write(tmp_path, name=name))
    assert (tool.name, tool.modality, tool.findings) == ('classify_chest_radiograph', 'chest radiograph', ['Effusion', 'Cardiomegaly'])
    answer, verdicts = tool.run({'id': '1', 'image': 0})
    assert [(f['finding'], f['probability']) for f in answer['findings']] == [('Effusion', 0.04), ('Cardiomegaly', 0.8)] and verdicts == {'Effusion': None, 'Cardiomegaly': None}
    assert tool.card['folder'] == str(tmp_path)


def test_typing_errors_in_a_card_are_named(tmp_path):
    with pytest.raises(ValueError, match='unknown keys: exlude'):
        load_card(write(tmp_path, exlude=['No Finding']))
    with pytest.raises(ValueError, match='missing: description'):
        load_card(write(tmp_path, card=CARD.replace('description: Reads one frontal chest radiograph.\n', '')))
    with pytest.raises(ValueError, match='module:function'):
        tool_from_card(write(tmp_path, card=CARD.replace('{module}:load', '{module}')))


def test_paths_come_from_the_environment_and_an_unset_name_is_an_error(tmp_path, monkeypatch):
    (tmp_path / 'weights').mkdir()
    (tmp_path / 'weights' / 'stage3.txt').write_text('0.7', encoding='utf-8')
    loader = """
        def load(checkpoint, scale=1.0):
            p = float(open(checkpoint, encoding='utf-8').read()) * scale
            return lambda image: [0.0, p, p]
    """
    path = write(tmp_path, loader=loader, checkpoint='${MY_WEIGHTS}/stage3.txt', loader_args={'scale': 0.5})
    monkeypatch.delenv('MY_WEIGHTS', raising=False)
    with pytest.raises(KeyError, match='needs the environment variable MY_WEIGHTS'):
        tool_from_card(path)
    monkeypatch.setenv('MY_WEIGHTS', str(tmp_path / 'weights'))
    tool = tool_from_card(path)
    assert tool.run({'id': '1', 'image': 0})[0]['findings'][0]['probability'] == 0.35 and '/' not in open(path, encoding='utf-8').read().split('checkpoint')[1].split('$')[0]
    assert set(tool.version) == {'checkpoint', 'samples'} and len(tool.version['checkpoint']) == 16


def test_limits_do_not_outlive_the_weights_they_were_made_for(tmp_path):
    # continual learning: after the next stage the checkpoint holds other weights, and the limits of the old ones are refused
    (tmp_path / 'weights.txt').write_text('0.7', encoding='utf-8')
    loader = """
        def load(checkpoint):
            p = float(open(checkpoint, encoding='utf-8').read())
            return lambda image: [0.0, image * p, image * p]
    """
    path = write(tmp_path, loader=loader, checkpoint='weights.txt', missed=0.05, false_alarm=0.05)
    tool = tool_from_card(path)
    p = np.repeat([0.10, 0.60], [70, 98])
    y = np.concatenate([np.repeat([1, 0], [17, 53]), np.repeat([1, 0], [73, 25])])
    tool.calibrate(np.stack([1 - p, p, p], 1), np.stack([1 - y, y, y], 1))
    tool.save_limits(tmp_path / 'card.limits.json')
    assert tool_from_card(path).validated                                                # found next to the card, and taken
    (tmp_path / 'weights.txt').write_text('0.9', encoding='utf-8')                                         # the network is trained further
    with pytest.raises(ValueError, match='calibrate again'):
        tool_from_card(path)
    assert not tool_from_card(path, load_limits=False).validated                         # as `medgemma-tools calibrate` loads it


def test_limits_for_other_allowed_errors_than_the_card_names_are_refused(tmp_path):
    path = write(tmp_path, missed=0.05, false_alarm=0.05)
    tool = tool_from_card(path)
    p = np.repeat([0.10, 0.60], [70, 98])
    y = np.concatenate([np.repeat([1, 0], [17, 53]), np.repeat([1, 0], [73, 25])])
    tool.calibrate(np.stack([1 - p, p, p], 1), np.stack([1 - y, y, y], 1), missed=0.2)
    tool.save_limits(tmp_path / 'card.limits.json')
    with pytest.raises(ValueError, match='other allowed errors'):
        tool_from_card(path)


def test_what_a_loader_may_return(tmp_path):
    torch = pytest.importorskip('torch')
    del torch
    loader = """
        import torch

        def network(bias):
            net = torch.nn.Linear(1, 3)
            with torch.no_grad():
                net.weight.zero_()
                net.bias.copy_(torch.tensor(bias))
            return net

        def load():
            return network([0.0, 2.0, -2.0])

        def ensemble():
            return [network([0.0, 2.0, -2.0]), network([0.0, 0.0, 0.0])]

        def with_preprocessing():
            return {'model': network([0.0, 2.0, -2.0]), 'preprocess': lambda image: torch.zeros(1), 'activation': 'softmax'}

        def to_tensor(image):
            return torch.zeros(1)
    """
    one = tool_from_card(write(tmp_path, loader=loader, preprocess='{module}:to_tensor', device='cpu'))
    assert [f['probability'] for f in one.run({'id': '1', 'image': 'anything'})[0]['findings']] == [0.881, 0.119]            # sigmoid(2), sigmoid(-2)
    both = tool_from_card(write(tmp_path, card=CARD.replace(':load', ':ensemble'), loader=loader, preprocess='{module}:to_tensor', device='cpu'))
    answer = both.run({'id': '1', 'image': 'anything'})[0]
    assert answer['network'] == 'Bayesian' and answer['findings'][0]['probability'] == 0.69                                  # (0.881 + 0.5) / 2
    soft = tool_from_card(write(tmp_path, card=CARD.replace(':load', ':with_preprocessing'), loader=loader, device='cpu'))
    e = np.exp([0.0, 2.0, -2.0])
    assert [f['probability'] for f in soft.run({'id': '1', 'image': 'anything'})[0]['findings']] == [round(float(v), 3) for v in (e / e.sum())[1:]]


def test_a_tool_from_a_card_in_the_agent(tmp_path):
    tool = tool_from_card(write(tmp_path), show_limits=False)
    tool.set_limits(0.05, 0.71)
    r = Agent(MockLLM(), [tool]).run(np.zeros((2, 2, 3), np.uint8))
    assert (r['action'], r['findings_present'], r['findings_absent']) == ('report', ['Cardiomegaly'], ['Effusion'])
