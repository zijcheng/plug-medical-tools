"""Tools: registering them, what they answer, their limits."""
import json
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from helpers import SURE_HEALTHY, SURE_ILL, UNSURE, limits_for, near, toy_tool
from medgemma_tools import Agent, ClassifierTool, MedicalTool, MockLLM, medical_tool
from medgemma_tools.tool import as_samples


# ------------------------------------------------------------------ making a tool
def test_a_function_becomes_a_tool():
    @medical_tool(name='classify_pneumonia', description='Reads one chest radiograph.', labels=['pneumonia'], modality='chest radiograph')
    def classify(image):
        return [image.mean() / 255]

    assert isinstance(classify, MedicalTool) and classify.findings == ['pneumonia']
    assert classify.schema() == {'type': 'function', 'function': {'name': 'classify_pneumonia', 'description': 'Reads one chest radiograph.', 'parameters': {
        'type': 'object', 'properties': {'case_id': {'type': 'string', 'description': 'the case to examine'}}, 'required': ['case_id']}}}
    answer, verdicts = classify.run({'id': '1', 'image': np.full((4, 4), 51.0)})
    # 51 / 255 = 0.2: entropy 0.721928 bits; one pass, so no interval; no limits, so no verdict
    assert answer == {'findings': [{'finding': 'pneumonia', 'probability': 0.2, 'entropy_bits': 0.722}], 'network': 'deterministic: it reports no uncertainty of its own weights'}
    assert verdicts == {'pneumonia': None}


def test_shapes_of_what_a_network_may_return():
    assert as_samples(0.3, 1).shape == (1, 1)                                # a number: one pass, one label
    assert as_samples([0.1, 0.2, 0.3], 3).shape == (1, 3)                    # one pass, three labels
    assert as_samples([0.1, 0.2, 0.3], 1).shape == (3, 1)                    # one label: three passes
    assert as_samples(np.zeros((30, 3)), 3).shape == (30, 3)                 # thirty passes
    for wrong in ([0.1, 0.2], np.zeros((3, 30)), np.zeros((2, 2, 3))):
        with pytest.raises(ValueError, match='expected'):
            as_samples(wrong, 3)


def test_logits_are_refused():
    for wrong in ([2.3], [-0.1], [float('nan')]):
        with pytest.raises(ValueError, match='between 0 and 1'):
            as_samples(wrong, 1)


def test_names_must_be_callable_and_labels_distinct():
    make = lambda **how: ClassifierTool(None, **dict(dict(name='t', description='d', labels=['a']), **how))  # noqa: E731
    for wrong in (dict(name='two words'), dict(name=''), dict(labels=[]), dict(labels=['a', 'a']), dict(exclude=['b']), dict(report=['b']), dict(exclude=['a'])):
        with pytest.raises(ValueError):
            make(**wrong)


def test_a_tool_may_read_a_field_that_is_called_features():
    table, picture = np.array([0.2, 0.6]), np.full((4, 4), 51.0)
    of_the_table = ClassifierTool(lambda x: [x.mean()], 'read_table', 'd', ['DR'], input='features')
    of_the_image = ClassifierTool(lambda x: [x.mean() / 255], 'classify', 'd', ['DR'])
    assert [t.run({'id': '1', 'image': picture, 'features': table})[0]['findings'][0]['probability'] for t in (of_the_table, of_the_image)] == [0.4, 0.2]


def test_a_case_without_the_input_is_an_error_not_a_guess():
    tool = ClassifierTool(lambda ecg: [0.5], 'read_ecg', 'd', ['AF'], input='ecg')
    with pytest.raises(KeyError, match='ecg'):
        tool.run({'id': '1', 'image': 0})
    assert tool.run({'id': '1', 'ecg': 0})[0]['findings'][0]['probability'] == 0.5


# ------------------------------------------------------------------ several findings, meta-labels
def test_meta_labels_are_left_out_and_the_right_outputs_are_read():
    tool = ClassifierTool(lambda image: [0.9, 0.1, 0.8], 'classify_chest', 'd', ['No Finding', 'Effusion', 'Cardiomegaly'], exclude=['No Finding'])
    assert tool.findings == ['Effusion', 'Cardiomegaly'] and tool.labels == ['No Finding', 'Effusion', 'Cardiomegaly']
    answer, verdicts = tool.run({'id': '1', 'image': 0})
    assert [(f['finding'], f['probability']) for f in answer['findings']] == [('Effusion', 0.1), ('Cardiomegaly', 0.8)]
    assert set(verdicts) == {'Effusion', 'Cardiomegaly'}
    only = ClassifierTool(lambda image: [0.9, 0.1, 0.8], 'classify_chest', 'd', ['No Finding', 'Effusion', 'Cardiomegaly'], report=['Cardiomegaly'])
    assert [(f['finding'], f['probability']) for f in only.run({'id': '1', 'image': 0})[0]['findings']] == [('Cardiomegaly', 0.8)]


def test_one_class_per_case_is_read_as_yes_no_findings():
    # the output of a softmax over normal / benign / malignant; 'normal' is no finding
    tool = ClassifierTool(lambda image: [[0.7, 0.2, 0.1], [0.5, 0.2, 0.3]], 'classify_lesion', 'd', ['normal', 'benign', 'malignant'], exclude='normal')
    answer, _ = tool.run({'id': '1', 'image': 0})
    assert [(f['finding'], f['probability']) for f in answer['findings']] == [('benign', 0.2), ('malignant', 0.2)]
    assert answer['findings'][0]['interval_95'] == [0.2, 0.2] and answer['findings'][1]['interval_95'] == [0.105, 0.295]
    assert answer['network'] == 'Bayesian'


# ------------------------------------------------------------------ the answer of a calibrated tool
def test_the_answer_of_a_calibrated_bayesian_tool():
    tool = toy_tool(trained_on=['A'])
    answer, verdicts = tool.run(dict(id='7', site='B', samples={'classify': SURE_ILL}))
    # mean 0.93: entropy 0.365924 bits; H(0.90) = 0.468996 and H(0.96) = 0.242292, so the weights' part is 0.365924 - 0.355644 = 0.0103
    assert answer == {'findings': [{
        'finding': 'DR', 'probability': 0.93, 'entropy_bits': 0.366, 'interval_95': [0.901, 0.959], 'model_uncertainty_bits': 0.0103,
        'validated_limits': {'absent_if': 'upper end of the interval <= 0.200', 'present_if': 'lower end of the interval >= 0.710', 'otherwise': 'a doctor reads'},
        'verdict_of_the_validated_rule': 'present'}], 'network': 'Bayesian', 'case_from_a_site_the_network_was_trained_on': False}
    assert verdicts == {'DR': 'present'} and json.loads(json.dumps(answer)) == answer
    told = lambda samples, **how: toy_tool(**how).run(dict(id='7', samples={'classify': samples}))  # noqa: E731
    assert [told(s)[0]['findings'][0]['verdict_of_the_validated_rule'] for s in (SURE_ILL, SURE_HEALTHY, UNSURE)] == ['present', 'absent', 'not certain enough: a doctor reads']
    assert [told(s)[1]['DR'] for s in (SURE_ILL, SURE_HEALTHY, UNSURE)] == ['present', 'absent', 'refer']


def test_interval_or_probability():
    # the mean 0.18 is below 0.20, the interval [0.0565, 0.3035] is not
    case = dict(id='7', samples={'classify': UNSURE})
    assert toy_tool().run(case)[1] == {'DR': 'refer'} and toy_tool().by == 'interval'
    by_p = toy_tool(by='probability')
    assert by_p.run(case)[1] == {'DR': 'absent'}
    assert by_p.run(case)[0]['findings'][0]['validated_limits']['absent_if'] == 'probability <= 0.200'


def test_hidden_limits_still_give_the_verdict_to_the_guard():
    answer, verdicts = toy_tool(show_limits=False).run(dict(id='7', samples={'classify': SURE_ILL}))
    assert set(answer['findings'][0]) == {'finding', 'probability', 'entropy_bits', 'interval_95', 'model_uncertainty_bits'} and verdicts == {'DR': 'present'}


def test_recalibration_moves_probability_and_interval():
    # slope 2, offset 1 on the logit: 0.5 becomes sigmoid(1) = 0.731; the ends of the interval go the same way
    tool = toy_tool(limits=None)
    limits = limits_for(tool)
    limits['findings']['DR']['recalibration'] = [2.0, 1.0]
    tool.use_limits(limits)
    f = tool.read(np.array([[[0.5]], [[0.5]]]))['DR']
    assert near(f['p'], 0.7310586) and near(f['low'], 0.7310586) and f['verdict'].tolist() == ['present']


def test_a_deterministic_tool_has_limits_by_probability_only():
    tool = ClassifierTool(None, 'classify', 'd', ['DR'])
    limits = tool.calibrate(np.repeat([0.10, 0.60], [70, 98]), np.concatenate([np.repeat([1, 0], [17, 53]), np.repeat([1, 0], [73, 25])]))
    assert limits['findings']['DR']['limits'] == {'probability': [0.242, 0.745]} and tool.by == 'probability' and tool.validated
    answer, verdicts = tool.run(dict(id='1', samples={'classify': [0.10]}))
    assert answer['findings'][0]['probability'] == 0.243 and verdicts == {'DR': 'refer'}      # 17 / 70 = 0.2429 lies just above the limit 0.242
    assert 'interval_95' not in answer['findings'][0] and 'model_uncertainty_bits' not in answer['findings'][0]
    with pytest.raises(ValueError, match='no limits by interval'):
        ClassifierTool(None, 'classify', 'd', ['DR'], by='interval', limits=limits)


# ------------------------------------------------------------------ calibrating a tool with several findings
def test_calibrate_takes_every_label_and_keeps_the_reported_ones():
    p = np.repeat([0.10, 0.60], [70, 98])
    y = np.concatenate([np.repeat([1, 0], [17, 53]), np.repeat([1, 0], [73, 25])])
    tool = ClassifierTool(None, 'classify_chest', 'd', ['No Finding', 'Effusion'], exclude=['No Finding'])
    limits = tool.calibrate(np.stack([1 - p, p], 1), np.stack([1 - y, y], 1))             # [n, labels]: one pass
    assert list(limits['findings']) == ['Effusion'] and limits['findings']['Effusion']['limits'] == {'probability': [0.242, 0.745]}
    assert tool.verdicts(np.array([[0.9, 0.10], [0.4, 0.60], [0.01, 0.99]]))['Effusion'].tolist() == ['refer', 'refer', 'present']
    with pytest.raises(ValueError, match='expected probabilities'):
        tool.calibrate(p[:, None], y[:, None])                                            # one column for a network with two labels


def test_predict_many_feeds_calibrate():
    tool = ClassifierTool(lambda image: [image, image], 'classify', 'd', ['DR'])          # two passes
    assert tool.predict_many([{'image': 0.2}, {'image': 0.4}, {'image': 0.6}]).shape == (2, 3, 1)


# ------------------------------------------------------------------ limits belong to one version of a network
def test_limits_of_another_version_are_refused(tmp_path):
    stage3 = ClassifierTool(None, 'classify', 'd', ['DR'], version='stage 3')
    stage3.use_limits(limits_for(stage3))
    stage3.save_limits(tmp_path / 'limits.json')
    assert ClassifierTool(None, 'classify', 'd', ['DR'], version='stage 3', limits=str(tmp_path / 'limits.json')).validated
    with pytest.raises(ValueError, match='calibrate again'):
        ClassifierTool(None, 'classify', 'd', ['DR'], version='stage 4', limits=str(tmp_path / 'limits.json'))
    with pytest.raises(ValueError, match='calibrate again'):
        ClassifierTool(None, 'classify', 'd', ['DR', 'AMD'], version='stage 3').load_limits(tmp_path / 'limits.json')


def test_without_a_version_the_limits_of_other_weights_pass_and_the_tool_says_so(tmp_path):
    tool = ClassifierTool(None, 'classify', 'd', ['DR'])
    tool.use_limits(limits_for(tool))
    with pytest.warns(UserWarning, match='classify has no version, so limits of other weights would be taken for its own'):
        tool.save_limits(tmp_path / 'limits.json')
    with pytest.warns(UserWarning, match='has no version'):
        tool.load_limits(tmp_path / 'limits.json')
    named = ClassifierTool(None, 'classify', 'd', ['DR'], version='stage 3')
    named.use_limits(limits_for(named))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        named.save_limits(tmp_path / 'limits.json')
        named.load_limits(tmp_path / 'limits.json')


def test_limits_belong_to_the_draws_they_were_set_with():
    def network(seed, device='cuda', version='stage 3'):
        predict = lambda image: [0.5]  # noqa: E731
        predict.seed, predict.device = seed, SimpleNamespace(type=device)              # as a TorchPredictor names them
        return ClassifierTool(predict, 'classify', 'd', ['DR'], version=version)
    limits, free = (network(seed).use_limits(limits_for(network(seed))) for seed in (0, None))
    assert network(0).use_limits(limits) and network(None, 'mps').use_limits(free)     # drawn anew for every case: such limits hold on every kind of device
    for theirs, tool, why in (
            (limits, network(5), 'the random numbers of seed 0 on cuda, and the tool reads with the random numbers of seed 5 on cuda'),
            (limits, network(0, 'mps'), 'the random numbers of seed 0 on cuda, and the tool reads with the random numbers of seed 0 on mps'),     # other weights, too
            (limits, network(None), 'the random numbers of seed 0 on cuda, and the tool reads with new random numbers for every case'),
            (free, network(0), 'new random numbers for every case, and the tool reads with the random numbers of seed 0 on cuda'),
            (limits, network(0, 'mps', 'stage 4'), None)):
        with pytest.raises(ValueError, match='these limits were set with %s: calibrate again with the same seed' % why if why else 'Limits belong to one version'):
            tool.use_limits(theirs)


@pytest.mark.parametrize('device', [None, 'cuda'], ids=['no device', 'a device in words'])
def test_a_predictor_of_ones_own_may_have_a_seed(device):
    predict = lambda image: [0.5]  # noqa: E731
    predict.seed, predict.device = 3, device                                           # its own matter: what it draws, and where, is not known here
    tool = ClassifierTool(predict, 'classify', 'd', ['DR'], version='stage 3')
    tool.use_limits(limits_for(tool))
    assert tool.made_from() == dict(tool='classify', findings=['DR'], version='stage 3') and 'seed' not in tool.describe()


def test_the_shares_that_calibrate_wrote_down_do_not_rename_a_run():
    tool, name = toy_tool(), lambda t: Agent(MockLLM(), t, see_image=False).version()  # noqa: E731
    before = name(tool)
    tool.limits = dict(tool.limits, decided={'interval': 0.8}, findings={f: dict(one, decided={'interval': 0.8}) for f, one in tool.limits['findings'].items()})
    assert name(tool) == before
    tool.limits['findings']['DR']['limits']['interval'][0] += 0.01
    assert name(tool) != before


def test_a_tool_that_makes_its_own_samples_is_asked_for_them():
    class BothEyes(ClassifierTool):
        def samples(self, case):
            return np.maximum(*(np.asarray(self.predict(eye))[None] for eye in case['image']))
    tool = BothEyes(lambda eye: [eye], 'classify', 'd', ['DR'])
    assert tool.run({'id': '1', 'image': (0.1, 0.9)})[0]['findings'][0]['probability'] == 0.9


def test_an_interval_of_other_passes_is_refused():
    tool = toy_tool()                                      # limits set with 2 passes per case
    with pytest.raises(ValueError, match='2 passes'):
        tool.run(dict(id='7', samples={'classify': np.full((30, 1), 0.9)}))
    assert toy_tool(by='probability').run(dict(id='7', samples={'classify': np.full((30, 1), 0.9)}))[1] == {'DR': 'present'}


# ------------------------------------------------------------------ limits set by hand
def test_limits_set_by_hand_are_named_as_such():
    tool = ClassifierTool(lambda image: [0.04, 0.5], 'classify', 'd', ['A', 'B'])
    assert tool.run({'id': '1', 'image': 0})[1] == {'A': None, 'B': None} and not tool.validated
    tool.set_limits(absent_below=0.05, present_above=0.9)
    answer, verdicts = tool.run({'id': '1', 'image': 0})
    assert verdicts == {'A': 'absent', 'B': 'refer'} and not tool.validated
    assert answer['findings'][0]['limits_set_by_hand_not_validated'] == {'absent_if': 'probability <= 0.050', 'present_if': 'probability >= 0.900', 'otherwise': 'a doctor reads'}
    assert answer['findings'][0]['verdict_of_the_rule'] == 'absent' and 'validated_limits' not in answer['findings'][0]
    only_a = ClassifierTool(lambda image: [0.04, 0.5], 'classify', 'd', ['A', 'B'])
    only_a.set_limits(0.05, None, findings='A')
    assert only_a.run({'id': '1', 'image': 0})[1] == {'A': 'absent', 'B': None}
