"""What must not change without anyone noticing: the words the model is given, and the state of whatever a run touches."""
import copy
import hashlib
import json

import numpy as np
import pytest

from helpers import SURE_ILL, UNSURE, toy_tool
from medgemma_tools import Agent, ClassifierTool, MockLLM, agent as A


def test_the_instructions_are_the_ones_the_runs_were_made_with():
    # The system prompt and the decision form are part of the method: other words give other behaviour (asked whether to "refer", a model
    # referred every clearly ill patient). The package was tested with MedGemma 2 on exactly these. Change them on purpose, run the model again, then
    # put the new value here.
    digest = hashlib.sha256((A.SYSTEM + json.dumps(A.DECISION, sort_keys=True)).encode()).hexdigest()
    assert digest == PINNED, digest
    assert A.ACTIONS == {'final_diagnosis': 'report', 'doctor_reads': 'refer'}
    assert A.DECISION['function']['parameters']['required'] == ['action', 'findings_present', 'findings_absent', 'reason']


PINNED = '7c2763ad6c6fa43034be8907fe832996801c484094149a84316e35ba88a3d07b'


def test_the_case_is_put_to_the_model_in_these_words():
    r = Agent(MockLLM(), [toy_tool()]).run(dict(id='case-16', samples={'classify': SURE_ILL}))
    assert r['messages'][0] == {'role': 'system', 'content': A.SYSTEM}
    assert r['messages'][1]['content'][-1]['text'] == 'Case case-16: one photograph. Examine it and hand in your decision.'
    silent = Agent(lambda messages, tools: {'content': 'It looks fine.', 'tool_calls': []}, [toy_tool()], max_turns=1).run(dict(id='1', samples={'classify': SURE_ILL}))
    assert silent['messages'][-1]['content'][0]['text'] == A.NO_CALL == 'Use the tools. The case ends with a call of submit_decision.'


def test_a_run_changes_neither_the_case_nor_the_tool():
    tool = toy_tool(trained_on=['A'])
    limits = copy.deepcopy(tool.limits)
    image = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    case = dict(id=7, image=image, site='A', samples={'classify': UNSURE.copy()}, y={'DR': 1})
    before = copy.deepcopy(case)
    agent = Agent(MockLLM(), [tool])
    first, second = agent.run(case), agent.run(case)
    assert set(case) == set(before) and case['id'] == 7 and (case['image'] == before['image']).all() and (case['samples']['classify'] == UNSURE).all()
    assert tool.limits == limits
    assert {k: first[k] for k in ('action', 'findings_present', 'why', 'verdicts', 'tool_answers')} == {k: second[k] for k in ('action', 'findings_present', 'why', 'verdicts', 'tool_answers')}


def test_the_same_case_gives_the_same_answer_each_time():
    tool = ClassifierTool(lambda image: [0.9, 0.2], 'classify', 'd', ['A', 'B'])
    case = {'id': '1', 'image': 0}
    assert tool.run(case) == tool.run(case) and tool.limits is None


def test_calibrate_does_not_change_its_inputs():
    p = np.repeat([0.10, 0.60], [70, 98])
    y = np.concatenate([np.repeat([1, 0], [17, 53]), np.repeat([1, 0], [73, 25])]).astype(float)
    p0, y0 = p.copy(), y.copy()
    tool = ClassifierTool(None, 'classify', 'd', ['DR'])
    first = copy.deepcopy(tool.calibrate(p, y))
    assert (p == p0).all() and (y == y0).all() and tool.calibrate(p, y) == first


def test_a_torch_network_is_left_as_it_was():
    torch = pytest.importorskip('torch')
    from medgemma_tools.torch_tools import GaussianWeights
    net = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Dropout(0.5), torch.nn.Linear(3, 2))
    GaussianWeights(net, {'0.weight': 0.2, '2.bias': 0.1})
    before = {k: v.clone() for k, v in net.state_dict().items()}
    tool = ClassifierTool.from_torch(net, 'classify', 'd', ['A', 'B'], samples=20, device='cpu')
    x = torch.ones(4)
    answer, _ = tool.run({'id': '1', 'image': x})
    assert 'interval_95' in answer['findings'][0] and answer['network'] == 'Bayesian'
    assert all(torch.equal(v, before[k]) for k, v in net.state_dict().items())           # the weights
    assert torch.equal(x, torch.ones(4)) and not net.training                            # the input; and it stays in eval mode
    assert all(not p.grad_fn and p.grad is None for p in net.parameters())               # no gradients were kept
