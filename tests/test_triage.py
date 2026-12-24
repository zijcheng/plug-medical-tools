"""The order of the app: the classifier first, the marking tool only where it is called for, then the look, then the decision
(triage.py). Every turn of the model is written out here, so a wrong turn can be tried too. No network is needed."""
import json
import zlib

import numpy as np
import pytest
from helpers import BRIGHT, DARK, MIDDLE, brightness_tool, call, decision
from PIL import Image

from medgemma_tools import Agent
from medgemma_tools import triage as T
from medgemma_tools.agent import own_word
from medgemma_tools.display import result_card, result_text
from medgemma_tools.segment import SegmentationTool

LESION = 'LESION: suspicious lesion | upper left | clear'
NONE = 'LESION: none'
REPORT = 'FINDINGS:\nMEASURED:\nASSESSMENT:'
ASK, MARK = call('classify_lesion', case_id='1'), call('mark_lesions', case_id='1')
ILL, HEALTHY = decision('report', present=['lesion']), decision('report', absent=['lesion'])


class Model:
    """says its turns one after the other, and keeps what it was shown each time: (the messages, the names of the tools)"""

    def __init__(self, *turns):
        self.turns, self.shown = list(turns), []

    def __call__(self, messages, tools):
        self.shown.append((json.loads(json.dumps(messages, default=lambda image: 'pixels %d' % zlib.crc32(image.tobytes()))), [t['function']['name'] for t in tools]))
        turn = self.turns.pop(0)
        return turn if isinstance(turn, dict) else {'content': turn, 'tool_calls': []}

    def text(self, n):
        return json.dumps(self.shown[n][0])


def read(brightness, *turns, found=True, report=True, show_limits=True, **how):
    """(the result, the model, how often each tool read the image)"""
    count = {'classify': 0, 'mark': 0}
    classifier = brightness_tool(show_limits=show_limits)
    predict = classifier.predict

    def counted(image):
        count['classify'] += 1
        return predict(image)
    classifier.predict = counted

    def marks(image):
        count['mark'] += 1
        p = np.zeros((1, 8, 8))
        p[0, 2:5, 2:5] = 0.9 if found else 0
        return p
    marker = SegmentationTool(marks, 'mark_lesions', 'Marks lesions.', ['suspicious lesion'], modality='photograph of the skin')
    model = Model(*turns)
    agent = Agent(model, [classifier, marker], report=report, triage_first=True, **how)
    return agent.run(Image.new('RGB', (64, 64), (brightness,) * 3), case_id='1'), model, count


def replies(result):
    return [(m['name'], json.loads(m['content'])) for m in result['messages'] if m['role'] == 'tool']


def test_a_flagged_case_is_looked_at_marked_and_decided_in_that_order():
    result, model, count = read(BRIGHT, ASK, LESION, MARK, ILL, REPORT)
    assert (result['action'], result['findings_present']) == ('report', ['lesion']) and count == {'classify': 1, 'mark': 1} and not model.turns
    assert [names for _, names in model.shown] == [['classify_lesion'], [], ['classify_lesion', 'mark_lesions', 'submit_decision'],
                                                   ['classify_lesion', 'mark_lesions', 'submit_decision'], []]
    assert model.shown[0][0][0]['content'] == T.TRIAGE_SYSTEM
    look = model.shown[1][0]                                                 # a conversation of its own: no number, and no word of a classifier
    assert [m['role'] for m in look] == ['system', 'user'] and 'probability' not in model.text(1) and 'classif' not in model.text(1)
    assert 'A line is drawn round every place' not in model.text(1)          # clean image first (uncontaminated by classifier or marks)
    plain = model.shown[0][0][1]['content'][0]['image']
    assert look[1]['content'][0]['image'] == plain
    # what it saw is handed over to the decision turn alongside optional localization
    assert 'clearly there: suspicious lesion, upper left' in model.shown[2][0][-1]['content'][-1]['text']
    # after it chooses to call mark_lesions, it is shown the picture of the marks before deciding
    after_mark = model.shown[3][0][-1]['content']
    assert [c['type'] for c in after_mark] == ['image', 'text'] and after_mark[0]['image'] != plain and 'mark_lesions' in after_mark[1]['text']


def test_a_clearly_normal_case_is_looked_at_and_decided_without_marks():
    result, model, count = read(DARK, ASK, NONE, HEALTHY, REPORT)
    assert result['action'] == 'report' and result['findings_absent'] == ['lesion'] and count == {'classify': 1, 'mark': 0} and 'marks' not in result
    assert [names for _, names in model.shown] == [['classify_lesion'], [], ['classify_lesion', 'mark_lesions', 'submit_decision'], []]
    assert 'A line is drawn' not in model.text(1) and 'Do NOT call mark_lesions' in model.text(2)


def test_what_it_saw_before_the_number_sends_a_normal_case_to_a_doctor():
    result, _, _ = read(DARK, ASK, LESION, HEALTHY, REPORT)
    assert result['action'] == 'refer' and 'the tool says absent' in result['why'] and result['seen'][0]['sign'] == 'suspicious lesion'


def test_a_marking_tool_that_marks_nothing_says_so_and_still_lets_it_decide():
    result, model, _ = read(MIDDLE, ASK, NONE, MARK, ILL, REPORT, found=False)
    assert result['action'] == 'refer' and result['marks'] == {'mark_lesions': []} and 'pictures' not in result
    assert 'A line is drawn' not in model.text(1) and 'mark_lesions marked nothing in this image' in model.text(3)


def test_the_result_of_another_case_is_never_taken():
    other = call('classify_lesion', case_id='2')
    result, _, count = read(DARK, other, other, NONE, HEALTHY, HEALTHY, HEALTHY, HEALTHY, HEALTHY, HEALTHY, REPORT)
    assert count['classify'] == 0 and all('error' in reply for _, reply in replies(result)) and result['action'] == 'refer'
    result, _, count = read(BRIGHT, ASK, LESION, call('mark_lesions', case_id='2'), MARK, ILL, REPORT)
    assert count['mark'] == 1 and 'error' in replies(result)[1][1] and result['action'] == 'report'


def test_no_decision_is_taken_before_the_tools_have_spoken():
    result, _, _ = read(DARK, 'hm', 'hm', NONE, HEALTHY, ASK, HEALTHY, REPORT)
    assert replies(result)[0] == ('submit_decision', {'error': 'call first: classify_lesion'}) and result['action'] == 'report'
    # localization is optional: skipping it still lets submit_decision succeed once the classifier has answered
    result, _, count = read(BRIGHT, ASK, LESION, ILL, REPORT)
    assert count == {'classify': 1, 'mark': 0} and result['action'] == 'report' and 'marks' not in result


def test_each_tool_is_asked_for_once_more_and_answers_once():
    result, model, count = read(BRIGHT, 'hm', ASK, LESION, MARK, ASK, MARK, ILL, REPORT)
    assert result['action'] == 'report' and count == {'classify': 1, 'mark': 1}         # asked again, a tool gives its first answer: a new draw could take a referral back
    assert model.shown[1][0][-1]['content'][0]['text'] == 'Call classify_lesion first.'
    first, again = [reply for name, reply in replies(result) if name == 'classify_lesion']
    assert first == again


def test_a_look_without_a_list_is_asked_for_the_list_once():
    result, model, _ = read(DARK, ASK, 'An even brown.', NONE, HEALTHY, REPORT, second_try=True)
    assert 'Your answer has no list of lesions yet' in model.text(2) and result['seen'] == [] and result['action'] == 'report'
    result, model, _ = read(DARK, ASK, 'An even brown.', HEALTHY, REPORT)
    assert result['seen'] is None and 'left no list of lesions' in model.text(2)


def test_a_decision_that_is_not_well_formed_gets_one_second_try():
    wrong = decision('report')                                               # the finding stands in neither list
    result, _, _ = read(DARK, ASK, NONE, wrong, HEALTHY, REPORT, second_try=True)
    assert result['action'] == 'report' and 'stands in neither list' in replies(result)[1][1]['error']
    result, model, _ = read(DARK, ASK, NONE, wrong, wrong, REPORT, second_try=True)
    assert result['action'] == 'refer' and result['why'] == 'no valid decision from the model' and not model.turns
    result, model, _ = read(DARK, ASK, NONE, wrong, REPORT)
    assert result['action'] == 'refer' and not model.turns


def test_a_mark_is_no_finding_and_the_model_is_told_so():
    mark_as_finding = decision('report', absent=['lesion', 'suspicious lesion'])
    result, model, _ = read(DARK, ASK, NONE, MARK, mark_as_finding, HEALTHY, REPORT, second_try=True)
    assert T.ONLY_FINDINGS % '"lesion"' in model.shown[3][0][-1]['content'][-1]['text']                   # after marking, before deciding
    error = replies(result)[2][1]['error']                                   # and where it does so all the same
    assert '"suspicious lesion" is no finding of the tools' in error and 'the lists take only "lesion"' in error and result['action'] == 'report'
    _, model, _ = read(DARK, ASK, NONE, HEALTHY, REPORT)
    assert 'A marked place' not in model.text(2)


def test_the_limits_check_a_decision_the_model_made_without_them():
    for brightness, says, out in ((MIDDLE, HEALTHY, 'outside the validated limits'), (MIDDLE, ILL, 'outside the validated limits'), (BRIGHT, HEALTHY, 'model and tool disagree'),
                                  (DARK, ILL, 'model and tool disagree'), (BRIGHT, decision('refer'), 'the model refers')):
        result, model, _ = read(brightness, ASK, NONE, says, REPORT, show_limits=False)
        assert (result['action'], result['why']) == ('refer', out) and result['findings'][0]['limits'] == [0.2, 0.71]
        for n in range(3):                                                   # up to its decision; the report after it says what was decided
            assert not any(word in model.text(n) for word in ('limits', 'verdict', '0.71', 'not certain enough: a doctor reads')), n
        assert 'interval_95' in model.text(2)
    assert read(DARK, ASK, NONE, HEALTHY, REPORT, show_limits=False)[0]['action'] == 'report'


def decides(brightness, *turns, **how):
    return read(brightness, *turns, show_limits=False, model_decides=True, **how)[0]


def test_where_the_model_decides_no_limit_overrules_it():
    for brightness in (DARK, MIDDLE, BRIGHT):                                # below, between and above the limits 0.20 and 0.71
        for says, present, word in ((HEALTHY, [], 'absent'), (ILL, ['lesion'], 'present')):
            result = decides(brightness, ASK, NONE, says, REPORT)
            assert (result['action'], result['findings_present'], result['why']) == ('report', present, 'the model decided, and no limit checked it')
            one = result['findings'][0]
            assert (one['decided'], one['limits'], one['verdict'], one['validated']) == (word, None, None, False) and not result['validated'] and result['verdicts'] == {'lesion': None}
            said = result_text(result) + result_card(result) + json.dumps(result['report']) + json.dumps(result['messages'], default=str)
            assert not any(words in said for words in ('0.710', '0.200', 'alidated limits', 'certain enough to say', 'not certain enough for an answer', 'has no limits'))
            assert 'No limit has checked it' in said and '%s</div>' % word.capitalize() in result_card(result)


def test_where_the_model_decides_a_doctor_still_reads_what_it_leaves_open():
    result = decides(DARK, ASK, NONE, decision('refer'), REPORT)
    assert (result['action'], result['why'], result['findings'][0]['decided']) == ('refer', 'the model refers', 'refer')
    assert decides(DARK, ASK, NONE, decision('report'), REPORT)['why'] == 'no valid decision from the model'
    # it saw a lesion clearly, and then calls it absent
    for brightness in (DARK, MIDDLE):
        result = decides(brightness, ASK, LESION, HEALTHY, REPORT)
        assert (result['action'], result['why']) == ('refer', 'the model saw suspicious lesion in the image, and then decided absent')
    assert decides(DARK, ASK, LESION, ILL, REPORT)['action'] == 'report'
    assert decides(DARK, ASK, LESION.replace('clear', 'possible'), HEALTHY, REPORT)['action'] == 'report'
    healthy = dict(action='report', findings_present=[], findings_absent=['lesion'])
    assert own_word(healthy, {'lesion': 'absent'}, strange=True)[0] == own_word(healthy, {})[0] == 'refer'


def test_the_model_decides_or_validated_limits_are_required_not_both():
    with pytest.raises(ValueError, match='no limit has a say'):
        Agent(Model(), [brightness_tool()], model_decides=True, require_validated=True)
    name = lambda **how: Agent(Model(), [brightness_tool()], **how).version()       # noqa: E731
    assert name(model_decides=True) != name()


def test_a_turn_without_a_call_is_reminded_and_does_not_end_the_case():
    result, model, _ = read(DARK, ASK, NONE, 'hm', HEALTHY, REPORT)
    assert result['action'] == 'report' and 'Use the tools.' in model.text(3)


def test_the_report_is_checked_by_the_program():
    result, _, _ = read(DARK, ASK, NONE, HEALTHY, 'FINDINGS: A haemorrhage.\nMEASURED: The probability is 0.77.\nASSESSMENT: Treat it with a laser.')
    said = {part: (one['by'], one['text']) for part, one in result['report'].items()}
    assert said['measured'][0] == said['assessment'][0] == 'program' and '0.039' in said['measured'][1]
    assert not any(word in text for _, text in said.values() for word in ('0.77', 'laser'))


def test_a_report_needs_an_image():
    marker = SegmentationTool(lambda image: np.zeros((1, 8, 8)), 'mark_lesions', 'Marks lesions.', ['suspicious lesion'], modality='photograph of the skin')
    with pytest.raises(ValueError, match='no image the model could look at'):
        Agent(Model(), [brightness_tool(), marker], report=True, triage_first=True).run(case_id='1')


def test_other_words_to_the_model_are_another_version(monkeypatch):
    marker = SegmentationTool(lambda image: np.zeros((1, 8, 8)), 'mark_lesions', 'Marks lesions.', ['suspicious lesion'], modality='photograph of the skin')
    version = lambda **how: Agent(Model(), [brightness_tool(), marker], report=True, **how).version()       # noqa: E731
    before, plain = version(triage_first=True), version()
    assert before != plain and before == version(triage_first=True)
    for name in ('TRIAGE_SYSTEM', 'TRIAGE', 'CALL_FIRST', 'CHOOSE_LOCALIZE', 'CHOOSE_DECIDE', 'WEIGH_NOW', 'WEIGH_BOTH', 'ONLY_FINDINGS'):
        with monkeypatch.context() as changed:
            changed.setattr(T, name, getattr(T, name) + ' Be quick.')
            assert version(triage_first=True) != before and version() == plain, name
