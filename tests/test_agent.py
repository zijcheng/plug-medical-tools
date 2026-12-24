"""The agent and its guard: which cases go out without a doctor."""
import json
import warnings

import numpy as np
import pytest

from helpers import SURE_HEALTHY, SURE_ILL, UNSURE, call, decision, limits_for, toy_tool
from medgemma_tools import Agent, ClassifierTool, MedicalTool, MockLLM
from medgemma_tools.agent import ONLY, check_decision, guard
from medgemma_tools.llm import ScriptedLLM

LOOK = call('classify', case_id='7')


def run(samples, *answers, tools=None, **how):
    agent = Agent(ScriptedLLM(answers), tools or [toy_tool()], **how)
    r = agent.run(dict(id='7', samples={'classify': samples}))
    return r['action'], r['findings_present'], r['why']


# ------------------------------------------------------------------ one tool, one finding
def test_model_and_rule_agree():
    assert run(SURE_ILL, LOOK, decision('report', ['DR'])) == ('report', ['DR'], 'model and validated rule agree')
    assert run(SURE_HEALTHY, LOOK, decision('report', [], ['DR'])) == ('report', [], 'model and validated rule agree')


def test_the_model_may_refer_what_the_rule_would_report():
    assert run(SURE_HEALTHY, LOOK, decision('refer')) == ('refer', [], 'the model refers')
    assert run(SURE_HEALTHY, LOOK, call('submit_decision', action='doctor_reads', reason='r')) == ('refer', [], 'the model refers')      # the doctor's case needs no lists


def test_the_model_cannot_report_what_the_rule_refers():
    # mean 0.18 is below 0.20, the interval is not: by the interval this case goes to a doctor whatever the model says
    assert run(UNSURE, LOOK, decision('report', [], ['DR'])) == ('refer', [], 'outside the validated limits')
    assert run(UNSURE, LOOK, decision('report', [], ['DR']), tools=[toy_tool(by='probability')])[0] == 'report'


def test_a_disagreement_is_referred():
    assert run(SURE_ILL, LOOK, decision('report', [], ['DR'])) == ('refer', [], 'model and tool disagree')
    assert run(SURE_HEALTHY, LOOK, decision('report', ['DR'])) == ('refer', [], 'model and tool disagree')


def test_a_decision_before_the_tool_is_sent_back():
    assert run(SURE_ILL, decision('report', ['DR'])) == ('refer', [], 'no valid decision from the model')              # then silence
    assert run(SURE_ILL, decision('report', ['DR']), LOOK, decision('report', ['DR']))[0] == 'report'                 # accepted once the tool was used


@pytest.mark.parametrize('wrong', [
    decision('report', ['DR'], ['DR']),                                       # in both lists
    decision('report', [], []),                                               # in neither
    call('submit_decision', action='final_diagnosis', findings_present=[], reason='r'),      # no list of the absent ones: silence is no statement
    call('submit_decision', action='final_diagnosis', findings_present='DR', findings_absent=[], reason='r'),
    decision('report', ['glaucoma'], ['DR']),                                 # a finding no tool knows
    decision('approve', ['DR']),                                              # no such action
    {'content': '', 'tool_calls': [{'name': 'submit_decision', 'arguments': None}]},         # unreadable
])
def test_a_malformed_decision_is_no_decision(wrong):
    assert run(SURE_ILL, LOOK, wrong) == ('refer', [], 'no valid decision from the model')
    assert run(SURE_HEALTHY, LOOK, wrong) == ('refer', [], 'no valid decision from the model')


@pytest.mark.parametrize('wrong, told', [
    (decision('report', ['DR'], ['DR']), '"DR" stands in both lists'),
    (decision('report', [], []), '"DR" stands in neither list'),
    (call('submit_decision', action='final_diagnosis', findings_present='DR', findings_absent=[], reason='r'), '"DR" stands in neither list'),
    (decision('report', ['glaucoma'], ['DR']), '"glaucoma" is no finding of the tools; ' + ONLY % '"DR"'),
    (decision('report', ['DR', 7]), '"7" is no finding of the tools; ' + ONLY % '"DR"'),
    (decision('approve', ['DR']), 'the action is one of final_diagnosis, doctor_reads'),
    ({'content': '', 'tool_calls': [{'name': 'submit_decision', 'arguments': None}]}, 'the action is one of final_diagnosis, doctor_reads'),
])
def test_a_second_try_for_a_malformed_decision(wrong, told):
    right, llm = decision('report', ['DR']), ScriptedLLM([LOOK, wrong, decision('report', ['DR'])])
    result = Agent(llm, [toy_tool()], second_try=True).run(dict(id='7', samples={'classify': SURE_ILL}))
    assert (result['action'], result['findings_present'], result['why']) == ('report', ['DR'], 'model and validated rule agree')
    answers = [json.loads(m['content']) for m in result['messages'] if m['role'] == 'tool']
    assert answers[1]['error'].startswith('This is no decision: %s. Put every finding' % told) and answers[2] == {'status': 'received'}
    # one, not several; and the guard asks the rule all the same
    second = dict(second_try=True)
    assert run(SURE_ILL, LOOK, wrong, wrong, right, **second) == ('refer', [], 'no valid decision from the model')
    assert run(SURE_ILL, LOOK, wrong, **second) == ('refer', [], 'no valid decision from the model')                          # then silence
    assert run(SURE_HEALTHY, LOOK, wrong, right, **second) == ('refer', [], 'model and tool disagree')
    assert run(UNSURE, LOOK, wrong, right, **second) == ('refer', [], 'outside the validated limits')


def test_the_result_of_another_case_does_not_count():
    assert run(SURE_ILL, call('classify', case_id='8'), decision('report', ['DR'])) == ('refer', [], 'no valid decision from the model')
    assert run(SURE_ILL, call('no_such_tool', case_id='7'), decision('report', ['DR']))[0] == 'refer'


def test_a_model_that_never_calls_anything_is_referred():
    agent = Agent(ScriptedLLM([]), [toy_tool()], max_turns=3)
    r = agent.run(dict(id='7', samples={'classify': SURE_ILL}))
    assert (r['action'], r['why'], r['model'], r['verdicts']) == ('refer', 'no valid decision from the model', None, {})
    assert [m['role'] for m in r['messages']] == ['system', 'user'] + ['assistant', 'user'] * 3          # reminded each time, and stopped at max_turns


def test_a_decision_written_as_text_is_not_a_decision_until_it_is_called():
    # The model looks, then writes its decision as words. Nothing was handed in: it is reminded, and the call of the next turn counts.
    words = {'content': 'final_diagnosis: yes, findings_present: [DR]', 'tool_calls': []}
    r = Agent(ScriptedLLM([LOOK, words, decision('report', ['DR'])]), [toy_tool()]).run(dict(id='7', samples={'classify': SURE_ILL}))
    assert (r['action'], r['findings_present'], r['why']) == ('report', ['DR'], 'model and validated rule agree')
    assert [m['role'] for m in r['messages']] == ['system', 'user', 'assistant', 'tool', 'assistant', 'user', 'assistant', 'tool']
    assert r['messages'][5]['content'] == [{'type': 'text', 'text': 'Use the tools. The case ends with a call of submit_decision.'}]
    # and without that call the words alone let nothing out
    r = Agent(ScriptedLLM([LOOK, words]), [toy_tool()], max_turns=3).run(dict(id='7', samples={'classify': SURE_ILL}))
    assert (r['action'], r['why'], r['model']) == ('refer', 'no valid decision from the model', None)


def test_reasoning_goes_back_with_the_call_and_the_turns_are_kept_word_for_word():
    script = [dict(LOOK, reasoning='the picture shows bleeding', raw='A'), dict(decision('report', ['DR']), raw='B')]
    r = Agent(ScriptedLLM(script), [toy_tool()]).run(dict(id='7', samples={'classify': SURE_ILL}))
    assert [m.get('reasoning') for m in r['messages'] if m['role'] == 'assistant'] == ['the picture shows bleeding', ''] and r['raw'] == ['A', 'B']
    # switched off, the model gets its call back without the reasoning; the turns are kept word for word all the same
    r = Agent(ScriptedLLM(script), [toy_tool()], hand_back_reasoning=False).run(dict(id='7', samples={'classify': SURE_ILL}))
    assert [m.get('reasoning') for m in r['messages'] if m['role'] == 'assistant'] == ['', ''] and r['raw'] == ['A', 'B']
    assert (r['action'], r['findings_present']) == ('report', ['DR'])


def test_whoever_shows_a_case_is_told_of_every_step():
    steps = []
    result = Agent(MockLLM(), toy_tool()).run({'id': 'c', 'samples': {'classify': SURE_ILL}}, on_turn=lambda messages, raw: steps.append(([m['role'] for m in messages[2:]], len(raw))))
    # after the instructions and the question: the model's call, the tool's answer, the model's decision, its receipt
    said = ['assistant', 'tool', 'assistant', 'tool']
    assert steps == [(said[:1], 1), (said[:2], 1), (said[:3], 2), (said, 2)] and [m['role'] for m in result['messages'][2:]] == said


def test_what_the_result_holds():
    r = Agent(ScriptedLLM([LOOK, decision('report', ['DR'])]), [toy_tool()]).run(dict(id='7', samples={'classify': SURE_ILL}))
    assert (r['case_id'], r['action'], r['findings_present'], r['findings_absent'], r['validated']) == ('7', 'report', ['DR'], [], True)
    assert r['model'] == dict(action='report', findings_present=['DR'], findings_absent=[], reason='r') and r['verdicts'] == {'DR': 'present'}
    assert r['tool_answers']['classify']['findings'][0]['probability'] == 0.93
    tool_message = next(m for m in r['messages'] if m['role'] == 'tool')
    assert json.loads(tool_message['content']) == r['tool_answers']['classify'] and tool_message['name'] == 'classify'
    assert r['messages'][1]['content'] == [{'type': 'text', 'text': 'Case 7: one photograph. Examine it and hand in your decision.'}]


# ------------------------------------------------------------------ check_decision and guard by themselves
def test_check_decision():
    names = ['A', 'B']
    ok = dict(action='final_diagnosis', findings_present=['B'], findings_absent=['A'], reason='r')
    assert check_decision(ok, names) == dict(action='report', findings_present=['B'], findings_absent=['A'], reason='r')
    assert check_decision(dict(ok, findings_present=['B', 'B']), names)['findings_present'] == ['B']          # named twice in one list: once
    assert check_decision(dict(ok, findings_absent=[]), names) is None                                        # A in neither list
    assert check_decision(dict(action='doctor_reads'), names) == dict(action='refer', findings_present=[], findings_absent=[], reason='')
    assert check_decision('final_diagnosis', names) is None and check_decision(None, names) is None


def test_guard_table():
    report = lambda *present: dict(action='report', findings_present=list(present))  # noqa: E731
    assert guard(None, {'A': 'present'}) == ('refer', [], 'no valid decision from the model')
    assert guard(dict(action='refer'), {'A': 'present'}) == ('refer', [], 'the model refers')
    assert guard(report('A'), {}) == ('refer', [], 'no tool was used')
    assert guard(report('A'), {'A': 'present', 'B': 'refer'}) == ('refer', [], 'outside the validated limits')
    assert guard(report('A'), {'A': 'present', 'B': 'refer'}, validated=False) == ('refer', [], 'outside the limits')
    assert guard(report(), {'A': 'present', 'B': 'absent'}) == ('refer', [], 'model and tool disagree')
    assert guard(report('A', 'B'), {'A': 'present', 'B': 'absent'}) == ('refer', [], 'model and tool disagree')
    assert guard(report('A'), {'A': 'present', 'B': 'absent'}) == ('report', ['A'], 'model and validated rule agree')
    assert guard(report('A'), {'A': 'present', 'B': 'absent'}, validated=False) == ('report', ['A'], 'model and rule agree (limits set by hand, not validated)')
    assert guard(report('A'), {'A': 'present', 'B': 'absent'}, validated=False, require_validated=True) == ('refer', [], 'no validated limits')
    # B has no limits: the model's word stands for it, A is still held to its rule
    assert guard(report('A', 'B'), {'A': 'present', 'B': None}) == ('report', ['A', 'B'], "the model's word alone, no limits to check it: B")
    assert guard(report('B'), {'A': 'present', 'B': None}) == ('refer', [], 'model and tool disagree')
    assert guard(report('A', 'B'), {'A': 'present', 'B': None}, require_validated=True) == ('refer', [], 'no validated limits')
    # a case unlike all the tool knows: said first, whatever the model decided and the verdicts are
    for decision in (None, dict(action='refer'), report('A')):
        assert guard(decision, {'A': 'present'}, strange=True) == ('refer', [], 'this case is unlike those the tool knows: the numbers say nothing about it')


# ------------------------------------------------------------------ several tools, several findings
def two_tools():
    return [toy_tool('eye'), toy_tool('chest', labels=('No Finding', 'Effusion', 'Cardiomegaly'), exclude=['No Finding'])]


def chest(effusion=(0.03, 0.05)):
    """two passes over No Finding, Effusion, Cardiomegaly: Effusion as given (mean 0.04: absent), Cardiomegaly 0.92 (present)"""
    return np.array([[0.99, effusion[0], 0.90], [0.97, effusion[1], 0.94]])


def run_two(*answers, effusion=(0.03, 0.05), **how):
    r = Agent(ScriptedLLM(answers), two_tools(), **how).run(dict(id='7', samples={'eye': SURE_ILL, 'chest': chest(effusion)}))
    return r['action'], r['findings_present'], r['why']


EYE, CHEST = call('eye', case_id='7'), call('chest', case_id='7')
BOTH = {'content': '', 'tool_calls': EYE['tool_calls'] + CHEST['tool_calls']}
RIGHT = decision('report', ['DR', 'Cardiomegaly'], ['Effusion'])


def test_several_tools_and_findings_all_within_their_limits():
    assert run_two(EYE, CHEST, RIGHT) == ('report', ['Cardiomegaly', 'DR'], 'model and validated rule agree')
    assert run_two(BOTH, RIGHT)[0] == 'report'                                                     # both calls in one turn


def test_asked_again_a_tool_gives_its_first_answer_again():
    # weights drawn anew: the second reading would say present, and a model that only asks often enough would get its case out
    readings = [UNSURE, SURE_ILL]
    tool = toy_tool('eye')
    tool.predict = lambda image: readings.pop(0)
    r = Agent(ScriptedLLM([EYE, EYE, decision('report', ['DR'])]), tool, see_image=False).run({'id': '7', 'image': None})
    assert (r['action'], r['why']) == ('refer', 'outside the validated limits') and len(readings) == 1
    first, again = (json.loads(m['content']) for m in r['messages'] if m['role'] == 'tool' and m['name'] == 'eye')
    assert first == again == r['tool_answers']['eye']


def test_every_tool_must_be_used_before_the_decision():
    assert run_two(EYE, RIGHT) == ('refer', [], 'no valid decision from the model')
    script = [EYE, RIGHT, CHEST, RIGHT]
    agent = Agent(ScriptedLLM(script), two_tools())
    r = agent.run(dict(id='7', samples={'eye': SURE_ILL, 'chest': chest()}))
    assert r['action'] == 'report' and json.loads(r['messages'][5]['content']) == {'error': 'call first: chest'}


def test_one_finding_outside_its_limits_refers_the_case():
    # Effusion 0.05 and 0.31: its interval reaches above 0.20
    assert run_two(BOTH, RIGHT, effusion=(0.05, 0.31)) == ('refer', [], 'outside the validated limits')


def test_every_finding_must_be_placed_and_meta_labels_are_no_findings():
    assert run_two(BOTH, decision('report', ['DR', 'Cardiomegaly'], [])) == ('refer', [], 'no valid decision from the model')          # Effusion forgotten
    assert run_two(BOTH, decision('report', ['DR', 'Cardiomegaly'], ['Effusion', 'No Finding'])) == ('refer', [], 'no valid decision from the model')
    assert run_two(BOTH, decision('report', ['DR', 'Cardiomegaly', 'Effusion'], [])) == ('refer', [], 'model and tool disagree')
    assert run_two(BOTH, decision('report', ['Cardiomegaly'], ['DR', 'Effusion'])) == ('refer', [], 'model and tool disagree')


def test_tools_must_be_told_apart():
    with pytest.raises(ValueError, match='name of its own'):
        Agent(MockLLM(), [toy_tool('eye'), toy_tool('eye', labels=('AMD',))])
    with pytest.raises(ValueError, match='same name'):
        Agent(MockLLM(), [toy_tool('eye'), toy_tool('other')])                                     # both report 'DR'
    with pytest.raises(ValueError, match='name of its own'):
        Agent(MockLLM(), [toy_tool('submit_decision')])
    with pytest.raises(ValueError, match='MedicalTool'):
        Agent(MockLLM(), [lambda image: [0.5]])


def test_a_tool_that_only_informs():
    class Quality(MedicalTool):
        name, description, modality = 'image_quality', 'Says whether the photograph can be read.', 'photograph'

        def run(self, case):
            return {'gradable': True}, {}

    script = [LOOK, decision('report', ['DR']), call('image_quality', case_id='7'), decision('report', ['DR'])]
    r = Agent(ScriptedLLM(script), [toy_tool(), Quality()]).run(dict(id='7', samples={'classify': SURE_ILL}))
    assert r['action'] == 'report' and r['tool_answers']['image_quality'] == {'gradable': True} and r['verdicts'] == {'DR': 'present'}
    assert json.loads(r['messages'][5]['content']) == {'error': 'call first: image_quality'}       # it has to be asked too


# ------------------------------------------------------------------ without validated limits
def test_without_limits_the_models_word_goes_out_and_the_result_says_so():
    tool = toy_tool(limits=None)
    with pytest.warns(UserWarning, match='no limits for classify'):
        agent = Agent(ScriptedLLM([LOOK, decision('report', ['DR'])]), [tool])
    r = agent.run(dict(id='7', samples={'classify': SURE_ILL}))
    assert (r['action'], r['findings_present'], r['why'], r['validated']) == ('report', ['DR'], "the model's word alone, no limits to check it: DR", False)
    assert r['verdicts'] == {'DR': None}


def test_require_validated_refers_instead():
    with warnings.catch_warnings():
        warnings.simplefilter('error')                                                 # and does not warn: nothing goes out unchecked
        assert run(SURE_ILL, LOOK, decision('report', ['DR']), tools=[toy_tool(limits=None)], require_validated=True) == ('refer', [], 'no validated limits')
        assert run(SURE_ILL, LOOK, decision('report', ['DR']), require_validated=True)[0] == 'report'


def test_limits_set_by_hand_are_held_but_not_called_validated():
    def by_hand():
        tool = toy_tool(limits=None, by='probability')
        tool.set_limits(0.20, 0.71)
        return [tool]
    assert run(SURE_ILL, LOOK, decision('report', ['DR']), tools=by_hand()) == ('report', ['DR'], 'model and rule agree (limits set by hand, not validated)')
    assert run(np.array([[0.5]]), LOOK, decision('report', ['DR']), tools=by_hand()) == ('refer', [], 'outside the limits')
    assert run(SURE_ILL, LOOK, decision('report', [], ['DR']), tools=by_hand()) == ('refer', [], 'model and tool disagree')
    assert run(SURE_ILL, LOOK, decision('report', ['DR']), tools=by_hand(), require_validated=True) == ('refer', [], 'no validated limits')


def test_validated_follows_the_tools_as_they_are_now():
    tool = toy_tool(limits=None)
    with pytest.warns(UserWarning):
        agent = Agent(MockLLM(), [tool])
    assert not agent.validated
    tool.use_limits(limits_for(tool))
    assert agent.validated


# ------------------------------------------------------------------ what a case may be
def test_image_as_path_array_or_field_of_a_case(tmp_path):
    from PIL import Image
    seen = []
    tool = ClassifierTool(lambda image: seen.append(image) or [0.9], 'classify', 'd', ['DR'], limits=None)
    tool.set_limits(0.2, 0.71)
    messages = []

    class Watching(MockLLM):
        def __call__(self, m, tools):
            messages.append(m)
            return MockLLM.__call__(self, m, tools)

    agent = Agent(Watching(), tool)                                                      # one tool, no list
    Image.new('L', (6, 4), 200).save(tmp_path / 'scan.png')
    array = np.full((4, 6, 3), 200, np.uint8)
    results = [agent.run(str(tmp_path / 'scan.png')), agent.run(tmp_path / 'scan.png'), agent.run(array), agent.run({'id': 'given', 'image': array}), agent.run(array, case_id=12)]
    assert [r['case_id'] for r in results] == ['case-0001', 'case-0002', 'case-0003', 'given', '12'] and all(r['action'] == 'report' for r in results)
    assert isinstance(seen[0], Image.Image) and seen[0].size == (6, 4) and seen[2] is array          # a path is opened; an array reaches the tool as it is
    shown = messages[0][1]['content'][0]
    assert shown['type'] == 'image' and shown['image'].mode == 'RGB' and shown['image'].size == (6, 4)      # the model gets a colour image
    blind = Agent(Watching(), tool, see_image=False)
    del messages[:]
    blind.run(array)
    assert [c['type'] for c in messages[0][1]['content']] == ['text']


def test_an_input_that_is_no_picture_cannot_be_shown():
    tool = ClassifierTool(lambda image: [float(image.mean())], 'classify', 'd', ['DR'])
    tool.set_limits(0.2, 0.71)
    tensor_like = np.full((1, 16, 16), 0.9, np.float32)                                  # ready for a network, not for a viewer
    with pytest.raises(ValueError, match='see_image=False'):
        Agent(MockLLM(), tool).run(tensor_like)
    assert Agent(MockLLM(), tool, see_image=False).run(tensor_like)['action'] == 'report'


def test_a_case_without_an_image():
    tool = ClassifierTool(lambda ecg: [float(np.mean(ecg))], 'read_ecg', 'Reads one ECG.', ['atrial fibrillation'], modality='12-lead ECG', input='ecg')
    tool.set_limits(0.2, 0.71)
    r = Agent(MockLLM(), tool).run(ecg=np.full(100, 0.9))
    assert r['action'] == 'report' and r['findings_present'] == ['atrial fibrillation']
    assert r['messages'][1]['content'] == [{'type': 'text', 'text': 'Case case-0001: one 12-lead ECG. Examine it and hand in your decision.'}]


# ------------------------------------------------------------------ the stand-in model from end to end
def test_the_mock_model_through_parser_agent_and_guard():
    agent = Agent(MockLLM(), [toy_tool()])
    ill, healthy, unsure = (agent.run(dict(id='7', samples={'classify': s})) for s in (SURE_ILL, SURE_HEALTHY, UNSURE))
    assert (ill['action'], ill['findings_present'], ill['why']) == ('report', ['DR'], 'model and validated rule agree')
    assert (healthy['action'], healthy['findings_present'], healthy['findings_absent']) == ('report', [], ['DR'])
    assert (unsure['action'], unsure['why']) == ('refer', 'the model refers')
    assert ill['raw'][0] == '<|channel>thought\nI examine the case with classify first.\n<channel|><|tool_call>call:classify{case_id:<|"|>7<|"|>}<tool_call|><|tool_response>'
    assert ill['messages'][2]['reasoning'] == 'I examine the case with classify first.'


def test_the_guard_stops_a_reckless_model():
    reckless = MockLLM(decide=lambda answers: dict(action='final_diagnosis', findings_present=[], findings_absent=['DR'], reason='Looks fine.'))
    agent = Agent(reckless, [toy_tool()])
    out = [agent.run(dict(id='7', samples={'classify': s})) for s in (SURE_ILL, SURE_HEALTHY, UNSURE)]
    assert [(r['action'], r['why']) for r in out] == [('refer', 'model and tool disagree'), ('report', 'model and validated rule agree'), ('refer', 'outside the validated limits')]
    assert all(r['model']['action'] == 'report' for r in out)                            # the model itself would have let all three go


# ------------------------------------------------------------------ a set of cases
def cases():
    return [dict(id='a', samples={'classify': SURE_ILL}, y={'DR': 1}, person='p1', site='X'),
            dict(id='b', samples={'classify': SURE_HEALTHY}, y={'DR': 0}, person='p2', site='X'),
            dict(id='c', samples={'classify': UNSURE}, y={'DR': float('nan')})]


def test_run_dataset_writes_goes_on_and_refuses_another_version(tmp_path):
    out, calls = str(tmp_path / 'results.jsonl'), []

    class Counting(MockLLM):
        def __call__(self, messages, tools):
            calls.append(1)
            return MockLLM.__call__(self, messages, tools)

    records = Agent(Counting(), [toy_tool()]).run_dataset(cases()[:2], out=out)
    assert [r['id'] for r in records] == ['a', 'b'] and len(calls) == 4
    again = Agent(Counting(), [toy_tool()]).run_dataset(cases(), out=out)                # a and b are read from the file, only c is run
    assert [r['id'] for r in again] == ['a', 'b', 'c'] and len(calls) == 6
    lines = [json.loads(line) for line in open(out, encoding='utf-8')]
    assert [r['id'] for r in lines] == ['a', 'b', 'c'] and lines == again
    assert (lines[0]['y'], lines[0]['p'], lines[0]['rule'], lines[0]['person'], lines[0]['site']) == ({'DR': 1}, {'DR': 0.93}, {'DR': 'present'}, 'p1', 'X')
    assert (lines[2]['y'], lines[2]['person'], lines[2]['site'], lines[2]['rule']) == ({'DR': None}, 'c', None, {'DR': 'refer'})
    with pytest.raises(ValueError, match='other instructions'):
        Agent(Counting(), [toy_tool(limits=(0.10, 0.71))]).run_dataset(cases(), out=out)


def test_the_name_of_a_run_changes_with_every_word_the_model_is_given(monkeypatch):
    from medgemma_tools import agent as A
    same, name = Agent(MockLLM(), [toy_tool()]).version(), Agent(MockLLM(), [toy_tool()]).version
    assert name() == same and Agent(MockLLM(), [toy_tool()], system=A.SYSTEM + ' Be bold.').version() != same
    assert Agent(MockLLM(), [toy_tool(limits=(0.10, 0.71))]).version() != same
    assert Agent(MockLLM(), [toy_tool()], hand_back_reasoning=False).version() != same
    assert Agent(MockLLM(), [toy_tool()], second_try=True).version() != same
    monkeypatch.setattr(A, 'NO_CALL', 'Call a tool.')                                    # the reminder after a turn without a call
    assert name() != same
    for words in ('NO_TOOL', 'OTHER_CASE', 'NO_CASE', 'ANOTHER'):                        # and what a call that cannot be answered is told
        before = name()
        monkeypatch.setattr(A, words, 'No.')
        assert name() != before, words


def test_records_hold_no_pixels_and_the_rule_even_where_the_model_asked_nothing():
    agent = Agent(ScriptedLLM([]), [toy_tool()], max_turns=1)
    record = agent.run_dataset([dict(id='a', image=np.zeros((4, 4, 3), np.uint8), samples={'classify': SURE_ILL}, y={'DR': 1})])[0]
    assert record['messages'][1]['content'][0] == {'type': 'image'} and json.loads(json.dumps(record)) == record
    assert (record['action'], record['verdicts'], record['rule'], record['p']) == ('refer', {}, {'DR': 'present'}, {'DR': 0.93})


# ------------------------------------------------------------------ the image of a case
def test_an_image_is_read_the_way_its_camera_was_held(tmp_path):
    from PIL import Image

    from medgemma_tools.agent import as_image
    upside_down = Image.new('L', (8, 8), 0)
    upside_down.paste(200, (0, 4, 8, 8))                                     # bright below, and a note that the camera was held upside down
    note = Image.Exif()
    note[0x0112] = 3
    upside_down.save(tmp_path / 'photo.png', exif=note)
    with Image.open(tmp_path / 'photo.png') as opened:
        for image in (str(tmp_path / 'photo.png'), tmp_path / 'photo.png', opened):
            assert [as_image(image).getpixel((4, y)) for y in (1, 6)] == [200, 0]
    plain = Image.new('L', (8, 8))
    assert as_image(plain) is plain


def test_the_tools_read_an_image_as_the_model_is_shown_it_whichever_way_it_came(tmp_path):
    from PIL import Image
    photo = Image.new('L', (8, 8), 0)
    photo.paste(250, (0, 4, 8, 8))                                           # bright below, and its camera was held upside down: bright above
    note = Image.Exif()
    note[0x0112] = 3
    photo.save(tmp_path / 'photo.png', exif=note)
    above = lambda image: np.asarray(image)[:4].mean() / 255  # noqa: E731
    tool = ClassifierTool(lambda image: [above(image)], 'classify', 'd', ['DR'], version='1')
    tool.set_limits(0.2, 0.71)

    class Above(MedicalTool):                                                # a tool of another make, which looks at the case itself
        name, description = 'above', 'Says how bright it is above.'

        def run(self, case):
            return {'above': round(above(case['image']), 2)}, {}

    agent = Agent(MockLLM(), [tool, Above()])
    with Image.open(tmp_path / 'photo.png') as opened:
        for image in (str(tmp_path / 'photo.png'), opened, {'id': '7', 'image': opened}):
            r = agent.run(image)
            assert np.asarray(r['messages'][1]['content'][0]['image'])[[0, 7], 0, 0].tolist() == [250, 0]
            assert (r['findings'][0]['probability'], r['tool_answers']['above']) == (0.98, {'above': 0.98})
        # the tool asked without the agent, as for its limits
        assert tool.run({'id': '7', 'image': opened})[1] == {'DR': 'present'} and np.isclose(tool.predict_many([{'image': opened}]), 250 / 255).all()


@pytest.mark.parametrize('kind', ['JPEG', 'PNG'])
def test_a_note_of_the_camera_that_nobody_can_read_turns_nothing(tmp_path, kind):
    from PIL import Image

    from medgemma_tools.pages import open_image
    path, seen = tmp_path / 'photo', []
    Image.new('L', (8, 4), 250).save(path, kind, exif=b'Exif\x00\x00garbagegarbage')               # a picture any viewer shows
    tool = ClassifierTool(lambda image: seen.append(image.size) or [0.98], 'classify', 'd', ['DR'], version='1')
    tool.set_limits(0.2, 0.71)
    with Image.open(path) as opened:
        for image in (path, opened, open_image(path.read_bytes())):
            assert Agent(MockLLM(), tool).run(image)['action'] == 'report'
    assert seen == [(8, 4)] * 3


def test_an_image_of_16_bits_is_not_shown_as_a_white_one():
    from PIL import Image
    dark = Image.fromarray(np.full((8, 8), 2600, dtype=np.uint16))           # 4 % of 65535; PIL makes every value above 255 white
    tool = toy_tool('eye')
    tool.predict = lambda image: SURE_HEALTHY
    script = [EYE, decision('report', [], ['DR'])]
    for image in (dark, dark.convert('I'), dark.convert('F')):
        with pytest.raises(ValueError, match='16 bits a pixel.*save it with 8 bits'):
            Agent(ScriptedLLM(script), tool).run({'id': '7', 'image': image})
    assert Agent(ScriptedLLM(script), tool, see_image=False).run({'id': '7', 'image': dark})['action'] == 'report'      # a tool may read it itself
