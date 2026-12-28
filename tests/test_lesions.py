"""The example of a tool that marks lesions in fundus photographs (examples/fundus/lesions.py and its two cards). The weights are
not public, so weights that give a known map stand in for the trained ones, and a made-up photograph for a real one: a disc of
one colour on black, whose centre and radius are known.
"""
import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from helpers import brightness_tool
from medgemma_tools import Agent, MockLLM, tool_from_card
from medgemma_tools.cards import load_card
from medgemma_tools.segment import SegmentationTool

cv2 = pytest.importorskip('cv2')
torch = pytest.importorskip('torch')

EXAMPLE = Path(__file__).resolve().parent.parent / 'examples' / 'fundus'
COLOUR = (180, 90, 40)
KINDS = ['microaneurysms', 'haemorrhages', 'hard exudates', 'cotton-wool spots']


def module(name):
    spec = importlib.util.spec_from_file_location('lesions_example_' + name, EXAMPLE / (name + '.py'))
    made = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(made)
    return made


L, C = module('lesions'), module('fundus_crop')


def photograph_pixels(height=900, width=1200, row=430, column=640, radius=400, surround=0):
    rows, columns = np.ogrid[:height, :width]
    disc = (rows - row) ** 2 + (columns - column) ** 2 <= radius ** 2
    return np.where(disc[:, :, None], np.uint8(COLOUR), np.uint8(surround)), disc


def photograph(height=900, width=1200, row=430, column=640, radius=400):
    return Image.fromarray(photograph_pixels(height, width, row, column, radius)[0])


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """the example in a folder of its own, where the weights are looked for too; the network reads 64 pixels a side there, not 1,024"""
    shutil.copytree(EXAMPLE, tmp_path / 'fundus', ignore=shutil.ignore_patterns('__pycache__', '*.npz', '*.limits.json'))
    monkeypatch.setenv('FUNDUS_DR', str(tmp_path / 'fundus'))
    monkeypatch.syspath_prepend(str(tmp_path / 'fundus'))
    for name in ('lesions', 'fundus_crop'):                                  # each test imports the copy in its own folder
        monkeypatch.delitem(sys.modules, name, raising=False)
    return tmp_path / 'fundus'


def weights(path, logits, spread=None):
    """A checkpoint whose network answers every pixel with the same logits: all its weights are 0 but the four last ones, which are
    added to every pixel of the four maps. spread: the standard deviation of those four (a Bayesian checkpoint: every other weight
    is given one of a millionth of a millionth)."""
    network = L.LesionNet()
    state = network.state_dict()
    for name, _ in network.named_parameters():
        state[name] = torch.zeros_like(state[name])
        if spread is not None:
            state[name + '_precision'] = torch.full_like(state[name], 1e24)
    state['head.bias'] = torch.tensor(logits, dtype=torch.float32)
    if spread is not None:
        state['head.bias_precision'] = torch.full((4,), 1 / spread ** 2)
    torch.save(state, path)
    return network


# ------------------------------------------------------------------ the network
def test_the_network_has_the_weights_counted_on_paper():
    # The encoder is a ResNet-34 without its last layer: 21,797,672 - (512 x 1,000 + 1,000) = 21,284,672. A step up has two 3 x 3
    # convolutions without bias, each followed by a scale and a shift per map:
    #   768 -> 256: 9 x 768 x 256 + 512 + 9 x 256 x 256 + 512 = 2,360,320      384 -> 128: 590,336      192 -> 64: 147,712
    #   128 -> 32: 46,208      32 -> 16: 6,976      and the last layer, 16 -> 4 maps with bias: 9 x 16 x 4 + 4 = 580
    network = L.LesionNet()
    assert sum(p.numel() for p in network.parameters()) == 21284672 + 2360320 + 590336 + 147712 + 46208 + 6976 + 580 == 24436804
    assert sum(p.numel() for name, p in network.named_parameters() if name.startswith(('up.', 'head.'))) == 3152132
    with torch.no_grad():
        assert network.eval()(torch.zeros(1, 3, 64, 96)).shape == (1, 4, 64, 96)


def around(side, radius):
    return abs(side - 2 * radius) <= 6


def test_the_crop_is_the_round_field_in_the_middle_of_a_square():
    pixels, disc = photograph_pixels(900, 1200, 430, 640, 400)
    pixels[430:450, 640:670] = (12, 6, 5)                                    # a dark spot inside: part of the field, however dark
    pixels[20:60, 20:200] = 255                                             # a label beside it
    out = C.field(pixels)
    assert out.shape[0] == out.shape[1] and around(out.shape[0], 400)
    rows, columns = np.nonzero(out.sum(2) > 0)
    assert abs((rows.min() + rows.max()) / 2 - out.shape[0] / 2) <= 2 and abs((columns.min() + columns.max()) / 2 - out.shape[0] / 2) <= 2
    assert 0.985 * disc.sum() <= len(rows) <= disc.sum() and not (out == 255).any()
    spot = (out == (12, 6, 5)).all(2)
    assert spot.sum() == 20 * 30 and (out[rows, columns] == COLOUR).all(1).sum() == len(rows) - 20 * 30


def test_a_field_cut_off_above_and_below_keeps_its_shape():
    pixels, _ = photograph_pixels(600, 1000, 300, 500, 400)
    out = C.field(pixels)
    assert out.shape[0] == out.shape[1] and around(out.shape[0], 400)
    lit = np.nonzero(out.sum((1, 2)))[0]
    assert len(lit) == 600 and abs(lit.min() - (out.shape[0] - 1 - lit.max())) <= 1


def test_a_surround_that_is_not_quite_black():
    pixels, _ = photograph_pixels(900, 1200, 430, 640, 400, surround=14)
    assert around(C.field(pixels).shape[0], 400)


@pytest.mark.parametrize('pixels', [np.full((300, 400, 3), 120, np.uint8), np.zeros((300, 400, 3), np.uint8),
                                    np.random.RandomState(0).randint(90, 200, (300, 400, 3), dtype=np.uint8)], ids=['one colour', 'black', 'no dark around it'])
def test_without_a_dark_surround_the_picture_is_taken_whole(pixels):
    out = C.field(pixels)
    assert out.shape == (400, 400, 3) and (out[50:350] == pixels).all() and not out[:50].any() and not out[350:].any()


def test_the_crop_as_numbers_is_the_crop():
    pixels = np.asarray(photograph())
    where = C.place(pixels)
    assert np.array_equal(C.cut(pixels, where), C.field(pixels))
    # the disc: centre at row 430, column 640, radius 400, found to 3 pixels; the square around it lies inside the photograph
    assert abs(where['side'] - 800) <= 6 and abs(where['top'] - 30) <= 5 and abs(where['left'] - 240) <= 5 and (where['pad_top'], where['pad_left']) == (0, 0)
    mask = np.zeros(pixels.shape[:2], np.uint8)
    mask[430, 640], mask[5, 5] = 1, 1                                         # the centre of the field, and a place outside it
    assert C.cut(mask, where).sum() == 1 and C.cut(mask, where)[430 - where['top'], 640 - where['left']] == 1
    cut_off = np.asarray(photograph(600, 1000, 300, 500, 400))                # a field cut off above and below: the square reaches beyond the photograph
    where = C.place(cut_off)
    assert np.array_equal(C.cut(cut_off, where), C.field(cut_off)) and where['height'] == 600 and abs(where['pad_top'] - 100) <= 3


def test_a_photograph_is_prepared_as_in_the_training(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    x, box = L.prepare(photograph())
    left, top, width, height = box
    assert x.shape == (3, 1024, 1024) and x.dtype == torch.float32 and width == height and abs(width - 800) <= 6 and abs(left - 240) <= 5 and abs(top - 30) <= 5
    # the middle of the field has the disc's colour, a corner of the square is black: (value / 255 - mean) / std
    inside, outside = [(c / 255 - m) / s for c, m, s in zip(COLOUR, L.MEAN, L.STD)], [-m / s for m, s in zip(L.MEAN, L.STD)]
    assert np.allclose(x[:, 512, 512], inside, atol=1e-5) and np.allclose(x[:, 2, 2], outside, atol=1e-5)
    with pytest.raises(ValueError, match='16 bits'):
        L.prepare(Image.fromarray(np.zeros((64, 64), np.uint16)))


# ------------------------------------------------------------------ through the cards
def test_the_deterministic_card_marks_where_the_network_says_so(folder):
    # Every pixel gets the logits log 10 + (2, -2, 0.5, -0.5). The 10 is the weight of a lesion pixel in training, which the card
    # names and the tool takes out again: the probabilities are those of 2, -2, 0.5 and -0.5, which are 0.881, 0.119, 0.622 and 0.378
    weights(folder / 'lesions_deterministic.pt', [math.log(10) + v for v in (2, -2, 0.5, -0.5)])
    tool = tool_from_card(folder / 'lesions_deterministic.yaml')
    sys.modules['lesions'].SIDE = 64
    assert isinstance(tool, SegmentationTool) and tool.kinds == KINDS and tool.first and (tool.cut, tool.smallest, tool.told, tool.limits) == (0.5, 1, 3, None)
    assert tool.modality == 'colour fundus photograph'
    read = tool.read({'id': '1', 'image': photograph()})
    # so the first and the third kind are marked, each as one mark that is the whole square of the field: 800 x 800 of 1,200 x 900
    # pixels, its middle at the middle of the disc
    assert [(m['kind'], m['place'], m['probability'], m['interval'], m['certain']) for m in read['marks']] == [
        ('microaneurysms', 'centre', 0.881, None, None), ('hard exudates', 'centre', 0.622, None, None)]
    for m in read['marks']:
        assert abs(m['x'] - 640 / 1200) < 0.01 and abs(m['y'] - 430 / 900) < 0.01 and abs(m['area'] - 800 * 800 / (1200 * 900)) < 0.012
    assert read['answer']['nothing_marked'] == ['haemorrhages', 'cotton-wool spots'] and read['answer']['network'].startswith('deterministic')
    assert read['picture'].size == (1024, 768)


def test_the_bayesian_card_draws_the_weights_its_file_describes(folder):
    # as above, but the four last weights have a standard deviation of 0.5: pass s adds 0.5 x (the four numbers that the seed s
    # draws last, after those of all other weights) to the logits. The card asks for 10 passes with the seeds 0 to 9
    network = weights(folder / 'lesions.pt', [math.log(10) + v for v in (2, -2, 0.5, -0.5)], spread=0.5)
    tool = tool_from_card(folder / 'lesions_bayesian.yaml')
    sys.modules['lesions'].SIDE = 64
    drawn = []
    for s in range(10):
        torch.manual_seed(s)
        for p in network.parameters():
            last = torch.randn_like(p)
        drawn.append(last.numpy())
    p = 1 / (1 + np.exp(-(np.array([2, -2, 0.5, -0.5]) + 0.5 * np.array(drawn))))          # [passes, kinds]
    assert (p.mean(0) >= 0.5).tolist() == [True, False, True, False]         # else the comment above is wrong, not the tool
    marks = tool.read({'id': '1', 'image': photograph()})['marks']
    assert [m['kind'] for m in marks] == ['microaneurysms', 'hard exudates']
    for m, k in zip(marks, (0, 2)):
        low, high = np.quantile(p[:, k], [0.025, 0.975])
        assert high - low > 0.05                                             # the draws are seen in the answer
        assert abs(m['probability'] - p[:, k].mean()) < 0.0006 and abs(m['interval'][0] - low) < 0.0006 and abs(m['interval'][1] - high) < 0.0006
    assert marks == tool.read({'id': '1', 'image': photograph()})['marks']   # the same 10 networks for every photograph
    assert tool.version == dict(samples=10, checkpoint=tool.version['checkpoint']) and len(tool.version['checkpoint']) == 16
    assert tool.draws == dict(seed=0, device=tool.predict.device.type)           # limits set with this seed are of these 10 networks, on this kind of device


def test_limits_that_came_with_the_weights_are_used_and_those_of_other_weights_refused(folder):
    weights(folder / 'lesions_deterministic.pt', [math.log(10) + v for v in (2, -2, 0.5, -0.5)])
    tool = tool_from_card(folder / 'lesions_deterministic.yaml')
    sys.modules['lesions'].SIDE = 64
    # 100 validation photographs without a wrong mark, but for one of hard exudates at 0.7 in each: certain only above it
    worst = np.full((100, 4), -np.inf)
    worst[:, 2] = 0.7
    tool.calibrate(worst, false_mark=0.05, passes=1)
    tool.save_limits(folder / 'lesions_deterministic.limits.json')
    again = tool_from_card(folder / 'lesions_deterministic.yaml')
    assert again.limits['kinds'] == dict(zip(KINDS, (0.001, 0.001, 0.701, 0.001))) and again.validated
    assert [(m['kind'], m['certain']) for m in again.read({'id': '1', 'image': photograph()})['marks']] == [('microaneurysms', True), ('hard exudates', False)]
    weights(folder / 'lesions_deterministic.pt', [math.log(10) + v for v in (2, -2, 0.5, 3)])      # trained on: other weights under the same name
    with pytest.raises(ValueError, match='another network or for other marks'):
        tool_from_card(folder / 'lesions_deterministic.yaml')


def test_a_checkpoint_that_describes_half_its_weights_is_refused(folder):
    weights(folder / 'lesions.pt', [0.0, 0.0, 0.0, 0.0], spread=0.5)
    state = torch.load(folder / 'lesions.pt', weights_only=True)
    del state['conv1.weight_precision']
    torch.save(state, folder / 'lesions.pt')
    with pytest.raises(ValueError, match='the precision of some weights and not of others'):
        tool_from_card(folder / 'lesions_bayesian.yaml')


def test_the_pretrained_binary_card_collapses_background_and_respects_triage_first(folder):
    from safetensors.torch import save_file
    pytest.importorskip('timm')
    # Build tiny synthetic weights with exact PretrainedBinaryLesionNet parameter names: background bias = -2, lesion classes = 0 -> p_lesion > 0.5
    net = L.PretrainedBinaryLesionNet()
    state = {'model.' + k: torch.zeros_like(v) for k, v in net.state_dict().items()}
    state['model.segmentation_head.0.bias'] = torch.tensor([-2.0, 0.0, 0.0, 0.0, 0.0])
    save_file(state, str(folder / 'fundus_lesions_pretrained.safetensors'))
    marker = tool_from_card(folder / 'lesions.yaml')
    sys.modules['lesions'].SIDE = 64
    assert isinstance(marker, SegmentationTool) and marker.kinds == ['suspicious lesion'] and marker.cut == 0.5 and marker.smallest == 16
    # the limits of lesions.pt may lie in the same folder (they come with the private weights): they are of another network, and must not stop this one
    (folder / 'lesions.limits.json').write_text(json.dumps({'made_from': {'tool': marker.name, 'kinds': KINDS, 'version': {'samples': 10, 'checkpoint': 'of lesions.pt'},
                                                                          'cut': 0.3, 'smallest': 8}}), encoding='utf-8')
    beside = tool_from_card(folder / 'lesions.yaml')
    assert beside.limits is None and beside.cut == 0.5 and beside.smallest == 16
    read = marker.read({'id': '1', 'image': photograph()})
    assert len(read['marks']) == 1 and read['marks'][0]['kind'] == 'suspicious lesion' and read['marks'][0]['probability'] > 0.9

    # triage-first (model-decided): when the model skips localization (calls submit_decision directly after clean look), the localizer is never called
    from medgemma_tools.llm import ScriptedLLM
    classifier = brightness_tool(name='classify_diabetic_retinopathy', finding='diabetic retinopathy, moderate or worse', limits=(0.5, 0.71), modality='colour fundus photograph')
    skip_llm = ScriptedLLM([
        {'content': '', 'tool_calls': [{'name': 'classify_diabetic_retinopathy', 'arguments': {'case_id': 'normal'}}]},
        {'content': 'Healthy retina.\nLESION: none', 'tool_calls': []},
        {'content': '', 'tool_calls': [{'name': 'submit_decision', 'arguments': {'action': 'final_diagnosis', 'findings_present': [], 'findings_absent': ['diabetic retinopathy, moderate or worse'], 'reason': 'Normal.'}}]},
        {'content': 'FINDINGS: None.\nMEASURED: Low.\nASSESSMENT: Absent.', 'tool_calls': []},
    ])
    normal = Agent(skip_llm, [classifier, marker], report=True, triage_first=True).run(photograph(), case_id='normal')
    assert [m['name'] for m in normal['messages'] if m['role'] == 'tool'] == ['classify_diabetic_retinopathy', 'submit_decision']
    assert 'marks' not in normal and 'pictures' not in normal and normal['action'] == 'report' and normal['findings_present'] == []

    # triage-first (model-decided): when the model chooses to call the localizer, classifier runs FIRST, clean look SECOND, localizer THIRD, then submit_decision
    bright = Image.fromarray(np.full((900, 1200, 3), 240, dtype=np.uint8))
    flagged = Agent(MockLLM(), [classifier, marker], report=True, triage_first=True).run(bright, case_id='flagged')
    assert [m['name'] for m in flagged['messages'] if m['role'] == 'tool'] == ['classify_diabetic_retinopathy', 'mark_retinal_lesions', 'submit_decision']
    assert len(flagged['marks']['mark_retinal_lesions']) == 1 and flagged['pictures']['mark_retinal_lesions'] is not None
    assert flagged['action'] == 'report' and flagged['findings_present'] == ['diabetic retinopathy, moderate or worse']


def test_triage_first_model_decides_localization_without_hardcoded_threshold():
    from medgemma_tools import ClassifierTool
    from medgemma_tools.display import conversation, stage
    from medgemma_tools.llm import ScriptedLLM

    marker_calls = []

    def predict_marks(image):
        marker_calls.append(1)
        m = np.zeros((1, 8, 8))
        m[0, 2:4, 2:4] = 0.9
        return m

    marker = SegmentationTool(predict_marks, 'mark_retinal_lesions', 'Marks lesions.', ['suspicious lesion'], modality='colour fundus photograph')
    clf = ClassifierTool(lambda image: [float(np.asarray(image).mean() / 255.0)], 'classify_dr', 'Reads retina.', ['dr'], modality='colour fundus photograph')
    clf.set_limits(absent_below=0.058, present_above=0.501)

    # 1. Even when mean == 0.058 / borderline 'refer' (no hardcoded threshold!), the model can choose to skip localization; guard still refers
    borderline_img = Image.new('RGB', (32, 32), (20, 20, 20))   # mean=0.078 -> verdict='refer'
    stages_seen = []
    skip_borderline = ScriptedLLM([
        {'content': '', 'tool_calls': [{'name': 'classify_dr', 'arguments': {'case_id': 'border'}}]},
        {'content': 'No lesions visible.\nLESION: none', 'tool_calls': []},
        {'content': '', 'tool_calls': [{'name': 'submit_decision', 'arguments': {'action': 'doctor_reads', 'findings_present': [], 'findings_absent': [], 'reason': 'Borderline.'}}]},
        {'content': 'FINDINGS: None.\nMEASURED: Low.\nASSESSMENT: Refer.', 'tool_calls': []},
    ])
    agent = Agent(skip_borderline, [clf, marker], report=True, triage_first=True)
    res = agent.run(borderline_img, case_id='border', on_turn=lambda msgs, raw: stages_seen.append(stage(conversation(dict(messages=msgs, raw=raw)), 'MedGemma', marking=True)))
    assert [m['name'] for m in res['messages'] if m['role'] == 'tool'] == ['classify_dr', 'submit_decision']
    assert marker_calls == [] and 'marks' not in res and res['action'] == 'refer'
    assert any(s == 'Step 2 of 4: MedGemma is looking at the image.' for s in stages_seen)
    assert any(s == 'Step 3 of 4: MedGemma is weighing what it saw against the classifier.' for s in stages_seen)
    assert not any('segmentation network is marking' in s for s in stages_seen)
    all_text = '\n'.join(m['content'] if isinstance(m['content'], str) else ' '.join(c.get('text', '') for c in m['content']) for m in res['messages'])
    assert 'You have looked at the image before' not in all_text and 'Before any tool spoke' not in all_text

    # 2. run_dataset() / record() does NOT call skipped SegmentationTool
    skip_ds = ScriptedLLM([
        {'content': '', 'tool_calls': [{'name': 'classify_dr', 'arguments': {'case_id': 'ds1'}}]},
        {'content': 'Clean.\nLESION: none', 'tool_calls': []},
        {'content': '', 'tool_calls': [{'name': 'submit_decision', 'arguments': {'action': 'final_diagnosis', 'findings_present': [], 'findings_absent': ['dr'], 'reason': 'Absent.'}}]},
        {'content': 'FINDINGS: None.\nMEASURED: Low.\nASSESSMENT: Absent.', 'tool_calls': []},
    ])
    normal_img = Image.new('RGB', (32, 32), (5, 5, 5))          # mean=0.020 -> verdict='absent'
    records = Agent(skip_ds, [clf, marker], report=True, triage_first=True).run_dataset([{'id': 'ds1', 'image': normal_img}])
    assert len(records) == 1 and marker_calls == []

    # 3. Conversely, even when verdict == 'absent', the model CAN choose to trigger localization (no Python block)
    res_triggered = Agent(MockLLM(), [clf, marker], report=True, triage_first=True).run(normal_img, case_id='want-seg')
    assert [m['name'] for m in res_triggered['messages'] if m['role'] == 'tool'] == ['classify_dr', 'mark_retinal_lesions', 'submit_decision']
    assert len(marker_calls) == 1 and len(res_triggered['marks']['mark_retinal_lesions']) == 1

    # 4. report=False: model can call submit_decision directly after classifier (skipping localizer) OR call localizer first
    marker_calls.clear()
    direct = ScriptedLLM([
        {'content': '', 'tool_calls': [{'name': 'classify_dr', 'arguments': {'case_id': 'no-rep-skip'}}]},
        {'content': '', 'tool_calls': [{'name': 'submit_decision', 'arguments': {'action': 'final_diagnosis', 'findings_present': [], 'findings_absent': ['dr'], 'reason': 'Normal.'}}]},
    ])
    res_skip = Agent(direct, [clf, marker], report=False, triage_first=True).run(normal_img, case_id='no-rep-skip')
    assert [m['name'] for m in res_skip['messages'] if m['role'] == 'tool'] == ['classify_dr', 'submit_decision']
    assert marker_calls == [] and res_skip['action'] == 'report' and res_skip['findings_present'] == []

    # 5. Step 4 recovery: if LLM misses classifier call in Step 1's 2 turns, Step 4 still runs it cleanly
    recover_llm = ScriptedLLM([
        {'content': 'thinking...', 'tool_calls': []},
        {'content': 'still thinking...', 'tool_calls': []},
        {'content': '', 'tool_calls': [{'name': 'classify_dr', 'arguments': {'case_id': 'recover'}}]},
        {'content': '', 'tool_calls': [{'name': 'submit_decision', 'arguments': {'action': 'final_diagnosis', 'findings_present': [], 'findings_absent': ['dr'], 'reason': 'ok'}}]},
    ])
    rec = Agent(recover_llm, [clf, marker], report=False, triage_first=True, max_turns=6).run(normal_img, case_id='recover')
    assert [m['name'] for m in rec['messages'] if m['role'] == 'tool'] == ['classify_dr', 'submit_decision']
    assert rec['action'] == 'report' and rec['findings_present'] == [] and marker_calls == []


def test_the_marks_come_before_the_classifier(folder):
    weights(folder / 'lesions_deterministic.pt', [math.log(10) + v for v in (2, -2, 0.5, -0.5)])
    marker = tool_from_card(folder / 'lesions_deterministic.yaml')
    sys.modules['lesions'].SIDE = 64
    # the classifier of the tests goes by the brightness: this dark photograph (0.2) is absent for it, up to 0.5
    classifier = brightness_tool(name='classify_diabetic_retinopathy', finding='diabetic retinopathy, moderate or worse', limits=(0.5, 0.71), modality='colour fundus photograph')
    result = Agent(MockLLM(), [classifier, marker], report=True).run(photograph(), case_id='1')
    names = [m['name'] for m in result['messages'] if m['role'] == 'tool']
    assert names == ['mark_retinal_lesions', 'classify_diabetic_retinopathy', 'submit_decision']
    # the stand-in takes over the marks as possible lesions (the tool has no limits, so none is certain): they speak against no "absent"
    assert [(s['sign'], s['clear']) for s in result['seen']] == [('microaneurysms', False), ('hard exudates', False)]
    assert (result['action'], result['findings_present'], result['verdicts']) == ('report', [], {'diabetic retinopathy, moderate or worse': 'absent'})
    assert result['pictures']['mark_retinal_lesions'].size == (1024, 768)
