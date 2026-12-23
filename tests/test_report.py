"""The report: the model looks before it knows a number, the tools read the image themselves, both go into what is written."""
import json
import re

import numpy as np
import pytest
from PIL import Image

from helpers import BRIGHT, DARK, brightness_tool, call, decision, png
from medgemma_tools import Agent, ClassifierTool, MockLLM, OpenAIServer, result_card, result_text
from medgemma_tools import agent as A
from medgemma_tools import report as R
from medgemma_tools.display import conversation, conversation_card, stage
from medgemma_tools.known import Known

SIGNS = {'haemorrhages': 'dark red blots', 'hard exudates': 'bright yellow, sharp edge', 'cotton-wool spots': 'pale', 'microaneurysms': 'tiny red dots', 'scar or atrophy': ''}
EYE = dict(variance=True, signs=SIGNS, questions=['Where is the optic disc?'], mild=['microaneurysms'])


def picture(brightness):
    return Image.new('RGB', (8, 8), (brightness,) * 3)


class Writer:
    """a model whose turns in words and calls are given; it keeps what it was asked"""
    called = 'MedGemma'

    def __init__(self, words, calls):
        self.words, self.calls, self.asked = iter(words), iter(calls), []

    def say(self, messages):
        self.asked.append(('say', [dict(m) for m in messages]))
        return {'content': next(self.words), 'tool_calls': [], 'raw': 'w'}

    def __call__(self, messages, tools):
        self.asked.append(('call', [dict(m) for m in messages]))
        return next(self.calls)


def text_of(messages):
    return '\n'.join(m['content'] if isinstance(m['content'], str) else '\n'.join(c['text'] for c in m['content'] if c['type'] == 'text') for m in messages)


SEES = 'The disc is on the left.\nLESION: Hard exudates | around the macula | clear\nLESION: hemorrhage | lower left | possible'
WRITES = '''FINDINGS: Hard exudates are clear around the macula, and there is a possible hemorrhage in the lower left.
MEASURED: The probability is 90 % with a variance of 0.0002, which is very sure.
ASSESSMENT: The hard exudates support the classifier's result.'''


def run(words, brightness=BRIGHT, final='report', present=('lesion',), absent=()):
    llm = Writer(words, [call('classify_lesion', case_id='1'), decision(final, present, absent)])
    return Agent(llm, [brightness_tool(**EYE)], report=True).run(picture(brightness), case_id='1'), llm


def test_it_looks_first_then_the_classifier_reads_the_image_then_it_writes():
    result, llm = run([SEES, WRITES])
    assert [kind for kind, _ in llm.asked] == ['say', 'call', 'call', 'say']
    look, first, second, write = [messages for _, messages in llm.asked]
    assert not any(m['role'] == 'tool' for m in look + write)                    # no tool's answer in its turns in words: a server keeps reasoning out of them (OpenAIServer.say)
    images = [[c for m in messages if isinstance(m['content'], list) for c in m['content'] if c['type'] == 'image'] for messages in (look, first, second, write)]
    assert [len(i) for i in images] == [1, 1, 1, 1]                              # the image is in front of it in every turn
    assert 'classif' not in text_of(look) and 'tool' not in text_of(look).replace('examination tools', '') and 'probability' not in text_of(look)       # no number, and no word of one
    assert '1. Where is the optic disc?' in text_of(look) and 'haemorrhages (dark red blots), hard exudates (bright yellow, sharp edge)' in text_of(look)
    assert first[0]['content'] == R.WEIGH and '- clearly there: hard exudates, around the macula\n- possibly there: haemorrhages, lower left' in text_of(first)
    told = json.loads(second[-1]['content'])['findings'][0]
    assert (told['probability'], told['variance'], told['standard_deviation']) == (0.902, 0.0002, 0.014)
    assert write[:3] == look + [write[2]] and write[2]['content'] == SEES       # the report goes on where the look ended
    assert 'probability 0.902, variance 0.0002, 95 % interval 0.892 to 0.911' in text_of(write[3:])
    assert 'it goes out as present: lesion.' in text_of(write[3:])
    assert result['seen'] == [dict(sign='hard exudates', place='around the macula', clear=True), dict(sign='haemorrhages', place='lower left', clear=False)]
    assert result['action'] == 'report' and {k: v['by'] for k, v in result['report'].items()} == dict(findings='model', measured='model', assessment='model', next_step='program')
    assert result['report']['assessment']['text'] == "The hard exudates support the classifier's result."


def test_the_case_may_be_named_as_the_question_names_it():
    for name, asked in (('Case 1', 3), ('Case 2', 4), ('2', 4)):                 # another case is still refused, and costs a turn
        llm = Writer([SEES, WRITES], [call('classify_lesion', case_id=name)] + [call('classify_lesion', case_id='1')] * (asked - 3) + [decision('report', ['lesion'])])
        result = Agent(llm, [brightness_tool(**EYE)], report=True).run(picture(BRIGHT), case_id='1')
        assert (result['action'], len(llm.asked)) == ('report', asked + 1), name


PLANS = 'The disc is on the left. There are bright deposits around the macula.\n\nI will now format the response as requested.'


def test_a_part_that_is_the_task_said_over_is_no_answer():
    # MedGemma 2 E4B, 2026-12-23, quoted the task of a part in a check after its report. Here the task is all that stands under the name
    task = 'the lesions of your list, each with its place and whether it is clear or possible. If the list is empty, write that you saw none'
    assert R.said_over('findings', task) and R.said_over('findings', 'The lesions of your list, each with its place and whether it is clear or possible, are these.')
    assert R.said_over('measured', 'the probability and its variance, and in plain words how sure that is.')
    assert R.said_over('assessment', 'What follows from both together. Say which lesions of your list support the measured result')
    assert R.said_over('assessment', 'say which lesions of your list support the measured result and which speak against it')      # words from the middle of the task
    assert R.said_over('findings', 'Whether it is clear or possible.')                                                 # six words of the task in their order: the task
    assert R.said_over('measured', 'I must write the probability and its variance, and in plain words how sure that is.')      # its first sentence, wherever it stands
    for part, answer in (('findings', 'Hard exudates are clear around the macula.'), ('findings', 'The list is empty: I saw none.'), ('findings', 'It is clear.'),
                         ('findings', 'It is clear or possible.'),                                                 # five words of the task: an answer may be that short
                         ('measured', 'The probability is 90 % with a variance of 0.0002, which is very sure.'),
                         ('assessment', 'The two do not fit, and I do not decide for one of them.')):
        assert not R.said_over(part, answer), answer
    # the program writes that part: with no list of the model's, nothing else was wrong with those words
    said = 'FINDINGS: %s.\n%s' % (task, WRITES.split('\n', 1)[1])
    llm = Writer([PLANS, said], [call('classify_lesion', case_id='1'), decision('report', ['lesion'])])
    result = Agent(llm, [brightness_tool(**EYE)], report=True).run(picture(BRIGHT), case_id='1')
    assert result['seen'] is None and result['report']['findings']['by'] == 'program' and result['report']['findings']['faults'] == ['it is the task said over, not an answer']
    assert task not in result_text(result)


def test_a_look_that_ended_without_its_list_is_asked_for_the_list_once(monkeypatch):
    # MedGemma 2 E4B, 2026-12-23, two of six photographs with marks: it described the image, wrote this last sentence, and its turn was over
    calls = [call('classify_lesion', case_id='1'), decision('report', ['lesion'])]
    read = lambda words, **how: (lambda llm: (Agent(llm, [brightness_tool(**EYE)], report=True, **how).run(picture(BRIGHT), case_id='1'), llm))(Writer(words, list(calls)))  # noqa: E731
    result, llm = read([PLANS, SEES, WRITES], second_try=True)
    assert [kind for kind, _ in llm.asked] == ['say', 'say', 'call', 'call', 'say']
    second = llm.asked[1][1]
    assert second[-2]['content'] == PLANS and text_of(second[-1:]).startswith('Your answer has no list of lesions yet. Write the list now and nothing else')
    assert 'LESION: name | place in the image | clear or possible\nNames to use: haemorrhages (dark red blots), hard exudates (' in text_of(second[-1:]) and len(second) == 4      # in the conversation about the image
    assert result['seen'] == [dict(sign='hard exudates', place='around the macula', clear=True), dict(sign='haemorrhages', place='lower left', clear=False)]
    assert result['action'] == 'report' and result['report']['findings']['by'] == 'model'
    # asked once: after a second answer without the list nobody knows what it saw, and the case goes on
    result, llm = read([PLANS, PLANS, WRITES], second_try=True)
    assert [kind for kind, _ in llm.asked] == ['say', 'say', 'call', 'call', 'say'] and result['seen'] is None and result['report']['findings']['by'] == 'program'
    # not without second_try, and not when the list was there
    result, llm = read([PLANS, WRITES])
    assert [kind for kind, _ in llm.asked] == ['say', 'call', 'call', 'say'] and result['seen'] is None
    result, llm = read([SEES, WRITES], second_try=True)
    assert [kind for kind, _ in llm.asked] == ['say', 'call', 'call', 'say'] and len(result['seen']) == 2
    # whoever shows the case reads that it is still looking while it writes the list, and both turns are its look
    said = []
    result = Agent(Writer([PLANS, SEES, WRITES], list(calls)), [brightness_tool(**EYE)], report=True, second_try=True).run(
        picture(BRIGHT), case_id='1', on_turn=lambda messages, raw: said.append(stage(conversation(dict(messages=messages, raw=raw)), 'MedGemma')))
    assert said[:3] == ['Step 2 of 4: The classifier is reading the image.', 'Step 1 of 4: MedGemma is looking at the image.', 'Step 2 of 4: The classifier is reading the image.']
    assert [s[:11] for s in said] == ['Step %s of 4' % n for n in '21223444']
    assert [s['does'] for s in conversation(result) if s['who'] == 'model'] == ['look', 'look', 'ask', 'decide', 'report']
    # the words of the second question are part of the name of a run that can ask it, and of no other
    name = lambda **how: Agent(MockLLM(), [brightness_tool(**EYE)], **how).version()  # noqa: E731
    before = name(report=True, second_try=True), name(report=True), name(second_try=True)
    monkeypatch.setattr(R, 'LIST_NOW', R.LIST_NOW + ' Now.')
    assert name(report=True, second_try=True) != before[0] and (name(report=True), name(second_try=True)) == before[1:]


def test_the_stand_in_says_it_saw_none_when_it_is_asked_for_the_list_it_left_out():
    result = Agent(MockLLM(sees='A healthy retina.'), [brightness_tool(**EYE)], report=True, second_try=True).run(picture(BRIGHT), case_id='1')
    assert [s['text'] for s in conversation(result) if s['who'] == 'model' and s['does'] == 'look'] == ['A healthy retina.', 'LESION: none'] and result['seen'] == []
    assert Agent(MockLLM(sees='A healthy retina.'), [brightness_tool(**EYE)], report=True).run(picture(BRIGHT), case_id='1')['seen'] is None


def test_the_classifier_gets_the_image_and_not_the_notes():
    seen = []
    tool = ClassifierTool(lambda image: seen.append(image) or [[0.9], [0.92]], 'classify_lesion', 'd', ['lesion'], **EYE)
    tool.set_limits(0.2, 0.8)
    llm = Writer([SEES, WRITES], [call('classify_lesion', case_id='1'), decision('report', ['lesion'])])
    Agent(llm, [tool], report=True).run(picture(BRIGHT), case_id='1')
    assert len(seen) == 1 and np.array_equal(np.asarray(seen[0]), np.asarray(picture(BRIGHT)))


def test_what_it_saw_before_the_number_counts_against_the_number():
    # the tool says absent and the model gives in to it, but it had seen blood: a doctor reads
    for sees, action in (('LESION: haemorrhages | upper left | clear', 'refer'), ('LESION: haemorrhages | upper left | possible', 'report'),
                         ('LESION: microaneurysms | centre | clear', 'report'), ('LESION: none', 'report')):
        result, _ = run([sees, ''], DARK, present=(), absent=['lesion'])
        assert (result['action'], result['verdicts']) == (action, {'lesion': 'absent'}), sees
    result, _ = run(['LESION: haemorrhages | upper left | clear', ''], DARK, present=(), absent=['lesion'])
    assert result['why'] == 'the model saw haemorrhages in the image, and the tool says absent'
    assert 'MedGemma saw haemorrhages in the image, and the classifier says absent.' in result_card(result)
    assert result['report']['assessment']['text'].startswith('The two do not fit: MedGemma saw haemorrhages, and the classifier says absent.') and result['report']['next_step']['text'] == 'A doctor reads this image.'
    assert R.unexplained([dict(sign='scar', place='', clear=True)], {'a': 'absent', 'b': 'present'}) == [] == R.unexplained(None, {'a': 'absent'})


def test_the_notes_are_read_whatever_their_spelling():
    said, seen = R.notes('Based on the image:\n**LESION: Exudates** | Lower right. | Clear\nLESION: cotton wool spot | centre | possible\nLESION: cotton-wool spots | upper left | clear\n'
                         'LESION: vein occlusion | left | clear\nLESION: atrophy | centre | possible', SIGNS)
    assert said == 'Based on the image:'
    assert seen == [dict(sign='hard exudates', place='lower right', clear=True), dict(sign='cotton-wool spots', place='centre, upper left', clear=True),
                    dict(sign='vein occlusion', place='left', clear=True), dict(sign='scar or atrophy', place='centre', clear=False)]
    assert R.notes('All well.\nLESION: none', SIGNS) == ('All well.', []) and R.notes('All well.', SIGNS) == ('All well.', None)
    for nothing in ('None seen', 'No lesions', 'no haemorrhages | whole image | clear', 'Nothing', 'normal', 'Healthy', 'N/A', 'not seen'):
        assert R.notes('LESION: ' + nothing, SIGNS)[1] == [], nothing
    assert [s['sign'] for s in R.notes('LESION: nodule | centre | clear\nLESION: normal-tension cupping | disc | possible', SIGNS)[1]] == ['nodule', 'normal-tension cupping']
    assert R.notes('LESION: no red reflex | centre | clear', ['no red reflex'])[1] == [dict(sign='no red reflex', place='centre', clear=True)]      # a sign of the tool all the same
    assert 'left no list' in R.again(None) and 'saw no lesion' in R.again([])
    # a sentence of its planning that begins like a line of the list is none of its lines (MedGemma 2 E4B, 2026-12-23): it left no list
    planning = '- Lesions: The tool marked some areas. I need to check if I see them.'
    assert R.notes(planning, SIGNS)[1] is None
    assert R.notes(planning + '\nLESION: hard exudates | centre | clear', SIGNS)[1] == [dict(sign='hard exudates', place='centre', clear=True)]
    assert R.notes('LESION: None. The retina looks healthy, with no lesion anywhere in it.', SIGNS)[1] == []       # long, and still the answer "none"
    assert R.notes('LESION: hard exudates', SIGNS)[1] == [dict(sign='hard exudates', place='', clear=False)]       # a few words without bars are a line
    assert R.notes('LESION: hard exudates lower right', SIGNS)[1] == [dict(sign='hard exudates lower right', place='', clear=False)]       # four words: still one
    assert R.notes('LESION: pale patch lower right', SIGNS)[1] == [dict(sign='pale patch lower right', place='', clear=False)]             # also where they begin with no name it was given
    assert R.notes('- Lesions: The tool marked some areas.', SIGNS)[1] is None                                     # five: a sentence
    for sentence in ('Notable dark blots across the lower half', 'Otherwise the retina looks unremarkable to me'):
        assert R.notes('LESION: ' + sentence, SIGNS)[1] is None, sentence                                          # "Notable" is not "not", "Otherwise" not the name "other"
    # commas for its bars: a longer line that begins with a name it was given to use is a line of the list, kept as it was written
    assert R.notes('LESION: hard exudates, lower left, clear', SIGNS)[1] == [dict(sign='hard exudates, lower left, clear', place='', clear=False)]
    assert R.notes('LESION: hard exudates | centre | clear\nLESION: haemorrhages - lower left - possible', SIGNS)[1] == [
        dict(sign='hard exudates', place='centre', clear=True), dict(sign='haemorrhages - lower left - possible', place='', clear=False)]
    assert R.notes('LESION: other things that look odd here', SIGNS)[1] == [dict(sign='other things that look odd here', place='', clear=False)]
    assert R.notes('LESION: lesion, moderate or worse here', {'lesion, moderate or worse': ''})[1] == [dict(sign='lesion, moderate or worse here', place='', clear=False)]
    for nothing in ('No lesion is to be seen anywhere in this photograph.', 'Not one that I can make out in this image.', 'Nothing here looks different from a healthy retina.'):
        assert R.notes('LESION: ' + nothing, SIGNS)[1] == [], nothing
    # a name with nothing after it is the heading of its planning, and the form of a line said over is no lesion called "name"
    assert R.notes('Here is my plan:\n- Lesions:\n  - The tool marked some areas near the macula. I need to check them.', SIGNS)[1] is None
    assert R.notes('I will write:\n- `LESION: name | place in the image | clear or possible`', SIGNS)[1] is None
    # what is no line of the list stays in the description
    assert R.notes('The disc is on the left.\n%s\nLESION: hard exudates | centre | clear' % planning, SIGNS)[0] == 'The disc is on the left.\n%s' % planning
    assert R.notes('LESION: a pale area with a dark rim beside the optic disc | left | possible', SIGNS)[1][0]['place'] == 'left'       # with its bars, as long as it likes
    # a number before the name, as in a numbered list, is no part of the line, and goes with it; a numbered sentence stays where it was
    assert R.notes('1. The disc is on the left.\n2. LESION: hard exudates | centre | clear\n3) LESION: haemorrhages | lower left | possible', SIGNS) == (
        '1. The disc is on the left.', [dict(sign='hard exudates', place='centre', clear=True), dict(sign='haemorrhages', place='lower left', clear=False)])
    assert R.notes('10. LESION: hard exudates | centre | clear', SIGNS)[1] == [dict(sign='hard exudates', place='centre', clear=True)]       # a list may be longer than nine lines
    assert R.notes('1. Lesions: The tool marked some areas. I need to check if I see them.', SIGNS)[1] is None      # a numbered sentence of its planning is none of its lines either
    assert R.notes('2 lesions: hard exudates | centre | clear', SIGNS)[1] is None                                  # a count of lesions is no number of a list
    assert R.notes('How many I see:\n2.\nLESION: hard exudates | centre | clear', SIGNS) == (
        'How many I see:\n2.', [dict(sign='hard exudates', place='centre', clear=True)])                           # nor a number that ends the line before


def test_the_bars_of_its_notes_are_not_shown():
    assert R.parts_of('FINDINGS: spot | centre | clear\nMEASURED: **0.9**, sure\nASSESSMENT: Both fit.') == dict(findings='spot, centre, clear', measured='0.9 , sure', assessment='Both fit.')
    assert R.parts_of('FINDINGS: spot | centre | clear') == dict(findings='spot, centre, clear', measured='', assessment='')      # also where the answer is no whole report


def test_a_task_said_over_before_the_answer_is_not_taken_for_the_answer():
    # MedGemma 2 E4B, 2026-12-23: it wrote the three parts of the task once more, then its report. The first 'FINDINGS:' was the task
    said = ('The report must have three parts.\n- FINDINGS: List the lesions found, their location, and whether they are clear or possible.\n'
            '- MEASURED: Probability and variance.\n- ASSESSMENT: What follows from both.\n\n**Drafting the report:**\n\n'
            'FINDINGS: A spot in the centre, clear.\nMEASURED: 0.9, sure.\nASSESSMENT: Both fit.')
    assert R.parts_of(said) == dict(findings='A spot in the centre, clear.', measured='0.9, sure.', assessment='Both fit.')
    # a part that the answer did not reach again is missing: what stands under its name is of the task said over
    assert R.parts_of(said.rsplit('\n', 1)[0]) == dict(findings='A spot in the centre, clear.', measured='0.9, sure.', assessment='')
    # the last text of all, where the turn was cut in the middle of a sentence, does not displace the part that was whole
    # (the same answer of 2026-12-23 ended: "Let's refine:\nFINDINGS: Microaneurysms are scattered throughout the retina, haemorrhages are present in the lower half")
    whole = 'FINDINGS: I saw none.\nMEASURED: 0.9, sure.\nASSESSMENT: Both fit.'
    assert R.parts_of(whole + '\nFINDINGS: I saw') == R.parts_of(whole) == dict(findings='I saw none.', measured='0.9, sure.', assessment='Both fit.')
    assert R.parts_of(whole + '\nASSESSMENT:')['assessment'] == 'Both fit.'
    # ... also where the answer before it is no whole report (`half` has no MEASURED): after a whole one a second start displaces nothing anyway (next test)
    half = 'FINDINGS: I saw none.\nASSESSMENT: Both fit.'
    assert R.parts_of(half + '\nFINDINGS: I saw') == R.parts_of(half) == dict(findings='I saw none.', measured='', assessment='Both fit.')
    assert R.parts_of(half + '\nASSESSMENT:')['assessment'] == 'Both fit.'
    assert R.parts_of(half + '\nFINDINGS: I saw two spots (both clear).')['findings'] == 'I saw two spots (both clear).'       # a whole sentence: the last
    assert R.parts_of('FINDINGS: I saw') == dict(findings='I saw', measured='', assessment='')                              # the only text under its name stays
    # only the last text of all can have been cut by the end of the turn: parts that end without a full stop displace the task said over
    over = '- FINDINGS: List the lesions found, each with its place.\n- MEASURED: Probability and variance.\n- ASSESSMENT: What follows from both.\n'
    assert R.parts_of(over + 'FINDINGS: A spot in the centre, clear\nMEASURED: 0.9, sure\nASSESSMENT: Both fit.') == dict(
        findings='A spot in the centre, clear', measured='0.9, sure', assessment='Both fit.')
    # a sentence may end with ! or ?, and behind its full stop with a quotation mark: such a last text is whole
    assert R.parts_of(half + '\nFINDINGS: I saw what the tool calls "two spots."')['findings'] == 'I saw what the tool calls "two spots."'
    assert R.parts_of(half + '\nASSESSMENT: Do both fit? They do!')['assessment'] == 'Do both fit? They do!'
    # a part that the answer did not reach again is missing, wherever the answer ended: after its FINDINGS, both parts that follow;
    # and where it began again with MEASURED, the ASSESSMENT that stands before that
    assert R.parts_of(said.rsplit('\n', 2)[0]) == dict(findings='A spot in the centre, clear.', measured='', assessment='')
    again = 'FINDINGS: I saw none.\nMEASURED: Probability and variance.\nASSESSMENT: What follows from both.\nMEASURED: 0.9, sure.'
    assert R.parts_of(again) == dict(findings='I saw none.', measured='0.9, sure.', assessment='')
    # After its report the model may think on ('... diabetic retinopathy.\n\nWait, the user asked for "one to three short sentences ...':
    # seven of its 31 recorded reports of 2026-12-23 ended so). A part is one paragraph, the first under its name that says anything
    fits = dict(findings='I saw none.', measured='0.9, sure.', assessment='Both fit.')
    assert R.parts_of(whole + '\n\nWait, the prompt says: "no lists". I wrote none. Good.') == fits
    assert R.parts_of('**FINDINGS:**\n\nI saw none.\n\n**MEASURED:**\n\n0.9, sure.\n\n**ASSESSMENT:**\n\nBoth fit.\r\n\r\nI will now generate the final response.') == fits
    # and of a last text that broke off, the sentences it finished: where nothing stands under its name before, or only the task said over
    assert R.parts_of(whole + ' Wait, the') == fits
    assert R.parts_of(said + ' Wait, the prompt says "no')['assessment'] == 'Both fit.'
    assert R.parts_of(whole + '\nFINDINGS: I saw two. And a third') == fits                                                # a second start keeps the part that was whole
    assert R.parts_of(half + '\nFINDINGS: I saw two. And a third') == R.parts_of(half)                                     # ... also after an answer that is no whole report
    assert R.parts_of(again + '\nASSESSMENT: Both fit. Wait, the') == fits                                                 # of an earlier start is also what stands before a new MEASURED
    assert R.parts_of('FINDINGS: I saw none. The retina looks healthy. Wait, the')['findings'] == 'I saw none. The retina looks healthy.'      # all the sentences it finished
    # the task in its own words, quoted in a check after the report, displaces nothing; said over before the answer, the answer displaces it
    tasks = re.findall(r'(?m)^(FINDINGS|MEASURED|ASSESSMENT): (.*)$', R.REPORT)
    assert len(tasks) == 3 and R.parts_of(whole + '\n\nFinal check of the instructions:\n' + '\n'.join('* %s: %s' % task for task in tasks)) == fits
    assert R.parts_of(half + '\n\nFinal check of the instructions:\n' + '\n'.join('* %s: %s' % task for task in tasks))['findings'] == 'I saw none.'       # also after no whole report
    assert R.parts_of('\n'.join('%s: %s' % task for task in tasks) + '\n' + whole) == fits


def test_a_second_start_does_not_cost_a_whole_first_draft():
    # The answer falls into starts: a new one begins with every name that does not come later in the report than the name before it.
    # The report is the last start that is whole, all three parts from it; a later start that is not whole displaces nothing
    whole = 'FINDINGS: I saw none.\nMEASURED: 0.9, sure.\nASSESSMENT: Both fit.'
    fits = dict(findings='I saw none.', measured='0.9, sure.', assessment='Both fit.')
    assert R.parts_of(whole + '\nFINDINGS: I saw two spots (both clear).') == fits                                        # a second start that went no further than its FINDINGS
    assert R.parts_of(whole + '\nMEASURED: 0.9, very sure.') == fits                                                    # ... or that began with MEASURED
    assert R.parts_of(whole + '\nASSESSMENT: Do both fit? They do!') == fits                                            # ... or that is the last part once more
    second = 'FINDINGS: I saw two spots.\nMEASURED: 0.9, very sure.\nASSESSMENT: Both fit well.'
    better = dict(findings='I saw two spots.', measured='0.9, very sure.', assessment='Both fit well.')
    assert R.parts_of(whole + '\n' + second) == better                                                                  # two whole drafts: the second
    assert R.parts_of(whole + '\n' + second + '\nFINDINGS: I saw three') == better                                      # ... and a third start that broke off: still the second
    assert R.parts_of(whole + '\n' + second + ' Wait, the') == better                                                   # whole with the sentences that its last text finished
    assert R.parts_of(whole + '\n' + second.replace('well.', 'well, and the')) == fits                                  # not whole: its last text finished no sentence
    # The model checks itself against the task, name by name (two recorded answers of 2026-12-23, there with numbers:
    # '3. FINDINGS: lesions with place and clear/possible? Yes.'). A start that asks is no report, whether or not it quotes the number
    check = ['FINDINGS: lesions with place and clear/possible? Yes.', 'MEASURED: probability, variance, and plain words for certainty? Yes.', 'ASSESSMENT: what follows from both? Yes.']
    assert R.parts_of(whole + ''.join('\n- ' + line for line in check)) == fits
    assert R.parts_of(whole + ''.join('\n%d. %s' % (n, line) for n, line in enumerate(check, 3))) == fits
    assert R.parts_of(whole + ''.join('\n- ' + line for line in [check[0], 'MEASURED: probability 0.9 and variance given? Yes.', check[2]])) == fits
    # nor is a start with a part that is the task said over, or with an empty part: no part of it is taken, not even those that are answers
    tasks = re.findall(r'(?m)^(FINDINGS|MEASURED|ASSESSMENT): (.*)$', R.REPORT)
    assert R.parts_of(whole + '\nFINDINGS: %s\nMEASURED: 0.9, very sure.\nASSESSMENT: Both fit well.' % tasks[0][1]) == fits
    assert R.parts_of(whole + '\nFINDINGS:\nMEASURED: 0.9, very sure.\nASSESSMENT: Both fit well.') == fits
    # Where no start is whole, everything is as before. The task said over in other words has all three parts, but quotes no number:
    # the answer after it, which ended after its MEASURED, has no assessment. And two parts are no whole start
    over = 'FINDINGS: List the lesions found, each with its place.\nMEASURED: Probability and variance.\nASSESSMENT: What follows from both.'
    assert R.parts_of(over + '\nFINDINGS: I saw two.\nMEASURED: 0.9, sure.') == dict(findings='I saw two.', measured='0.9, sure.', assessment='')
    assert R.parts_of('FINDINGS: I saw none.\nMEASURED: 0.9, sure.') == dict(findings='I saw none.', measured='0.9, sure.', assessment='')
    # three parts in another order than the report's are two starts, and none of them whole: the assessment is of the earlier one
    assert R.parts_of('FINDINGS: I saw none.\nASSESSMENT: Both fit at 0.9.\nMEASURED: 0.9, sure.') == dict(findings='I saw none.', measured='0.9, sure.', assessment='')
    # a number before a name, as in a numbered list, is no part of the name; a count is no such number, nor is a number that ends the line before
    assert R.parts_of('1. FINDINGS: I saw none.\n2. MEASURED: 0.9, sure.\n3. ASSESSMENT: Both fit.') == fits
    assert R.parts_of('1) FINDINGS: I saw none.\n2) MEASURED: 0.9, sure.\n3) ASSESSMENT: Both fit.') == fits
    assert R.parts_of('3 findings: a spot, a blot and a scar.') == dict(findings='', measured='', assessment='')
    assert R.parts_of('FINDINGS: I saw none.\nMEASURED: The probability in per cent is\n90.\nASSESSMENT: Both fit.')['measured'] == 'The probability in per cent is 90.'


@pytest.mark.parametrize('part, words, wrong', [
    ('measured', 'The probability is 95 %, very sure.', 'the probability is missing'),                  # 95 is the level of the interval, not what was measured
    ('measured', 'The probability is 0.902, and 12 of 100 such eyes are ill.', 'a number that was not measured: 12'),
    ('measured', 'The probability is 93 %.', 'a number that was not measured: 93 %'),
    ('measured', 'The probability is 91 %.', 'the probability is missing'),                  # the upper end of the interval
    ('assessment', 'Cotton-wool spots support the result.', 'a lesion that was not noted: cotton-wool spots'),
    ('assessment', 'The eye is healthy.', '"healthy"'),
    ('assessment', 'The patient needs laser treatment.', '"laser"'),
    ('findings', 'Hard exudates are clear around the macula.', 'left out: haemorrhages'),
    ('findings', '', 'it is missing'),
    ('findings', 'none', 'it is one word')])
def test_a_part_that_says_what_nobody_saw_or_measured_is_written_by_the_program(part, words, wrong):
    said = dict(findings='Hard exudates around the macula, a possible hemorrhage lower left.', measured='The probability is 0.902.', assessment='Both fit.', **{})
    said[part] = words
    result, _ = run([SEES, '\n'.join('%s: %s' % (k.upper(), v) for k, v in said.items())])
    assert wrong in result['report'][part]['faults'] and result['report'][part]['by'] == 'program' and result['report'][part]['text'] != words
    assert all(result['report'][other]['by'] == 'model' for other in R.PARTS if other != part), result['report']
    assert 'Written by the program' in result_card(result)


def test_a_number_that_means_nothing_is_not_called_sure():
    # a picture of something else gets a number all the same: neither the model nor the program may make anything of it
    tool, angles = brightness_tool(**EYE), np.radians([0, 1, 3, 6, 10, 15, 21, 28, 36])
    tool.known = Known.learn(np.stack([np.cos(angles), np.sin(angles)], -1), refused=0.2)
    for features, action, by in (([1.0, 0.0], 'report', 'model'), ([0.0, 1.0], 'refer', 'program')):
        llm = Writer([SEES, WRITES], [call('classify_lesion', case_id='1'), decision('report', ['lesion'])])
        result = Agent(llm, [tool], report=True).run(dict(id='1', image=picture(BRIGHT), samples={'classify_lesion': [[0.892], [0.912]]}, features={'classify_lesion': features}))
        assert (result['action'], [result['report'][part]['by'] for part in R.PARTS]) == (action, ['model', by, by])
        assert result['findings'][0].get('unlike', False) == (by == 'program') == (R.UNKNOWN in text_of(llm.asked[-1][1]))
    assert result['report']['measured']['text'].endswith('0.892 to 0.912. That number says nothing here: the image is unlike all those the classifier knows.')
    assert result['report']['assessment']['text'].startswith('The classifier does not know images like this one, so its number neither supports nor contradicts what MedGemma saw.')
    assert 'very sure' not in result_card(result) and 'certain enough' not in result_text(result)


@pytest.mark.parametrize('words, by', [('which is very sure', 'program'), ('with a high degree of certainty', 'program'), ('which is reliable', 'program'), ('which is not certain enough', 'model'),
                                       ("which isn't certain", 'model'), ('so the certainty is low', 'model'), ('which is uncertain', 'model')])
def test_it_may_not_call_certain_what_the_limits_do_not(words, by):
    # 0.502 with a narrow interval lies between the limits: the passes agree, and still it is no answer
    said = 'FINDINGS: Hard exudates around the macula, a possible hemorrhage lower left.\nMEASURED: The probability is 0.502, %s.\nASSESSMENT: The two do not settle it.' % words
    result, _ = run([SEES, said], 128, final='refer', present=())
    assert (result['verdicts'], result['report']['measured']['by'], result['report']['assessment']['by']) == ({'lesion': 'refer'}, by, 'model'), result['report']
    assert (by == 'model') == (result['report']['measured']['faults'] == []) and (by == 'model' or 'That is not certain enough for an answer.' in result['report']['measured']['text'])


def test_a_classifier_without_limits_gets_a_report_that_says_so():
    """as one's own classifier in the app, before `calibrate`: a doctor reads the image, and nobody calls the number certain"""
    for validated in (True, False):
        llm = Writer([SEES, WRITES], [call('classify_lesion', case_id='1'), decision('report', ['lesion'])])
        result = Agent(llm, [brightness_tool(limits=None, **EYE)], report=True, require_validated=validated).run(picture(BRIGHT), case_id='1')
        measured = result['report']['measured']
        assert result['action'] == ('refer' if validated else 'report') and result['verdicts'] == {'lesion': None}
        assert measured['by'] == 'program' and measured['text'].endswith('The classifier has no limits yet, so nothing says whether that is certain enough.')
    assert R.together([], result['findings'], {'lesion': None}) == 'The classifier does not settle the question.'


def test_the_words_of_the_program_name_the_reader_and_the_classifier():
    seen, one = [dict(sign='scar', place='centre', clear=True)], [dict(finding='a', verdict='present')]
    assert R.noted([], 'MedGemma').startswith('MedGemma saw none') and R.noted(None).startswith('The model gave no readable list')
    assert R.together(seen, one, {'a': 'present'}, (), 'MedGemma') == 'Both point the same way: MedGemma saw scar, and the classifier says present.'
    assert R.together([], one, {'a': 'present'}, (), 'MedGemma') == 'The classifier says present, but MedGemma saw no sign of it. It may have overlooked them.'
    assert R.together(seen, one, {'a': 'refer'}) == 'The classifier does not settle the question, and what the model saw does not settle it either.'
    assert R.together([], one, {'a': 'absent'}, (), 'The stand-in for MedGemma').endswith('the classifier says absent, and the stand-in for MedGemma saw no sign that speaks against it.')


def test_a_part_that_is_right_is_left_as_it_was_written():
    for words in ('The probability is 90.2 % (variance 0.0002, 95 % interval 89.2 % to 91.1 %).', 'Probability 0.9, interval 0.89 to 0.91.', 'About 90 percent.',
                  'About 90 %, between 89 and 91 %.'):
        assert R.faults('measured', words, [], run([SEES, WRITES])[0]['findings'], SIGNS) == [], words
    assert R.faults('assessment', 'There are no cotton-wool spots. The yellow hard exudates fit.', [dict(sign='hard exudates', place='', clear=True)], [], SIGNS) == []


def test_the_page_shows_the_report_first_and_each_step_by_what_happens_in_it():
    result, _ = run([SEES, WRITES])
    card = result_card(result)
    order = [card.index(words) for words in ('Reported: lesion', '>Report<', 'What MedGemma sees in the image', 'What the classifier measured', 'Both together', 'Next step',
                                             'Variance 0.0002, 95 % interval 0.892 to 0.911')]
    assert order == sorted(order) and 'No doctor has checked this report.' in card and 'Written by the program' not in card
    assert 'MedGemma and the classifier agree, and the classifier is certain enough.' in card and 'The model: ' not in card
    steps = conversation(result)
    assert [s['does'] for s in steps if s['who'] == 'model'] == ['look', 'ask', 'decide', 'report'] and json.loads(json.dumps(steps)) == steps
    talk = conversation_card(steps, called='MedGemma')
    names = ['1. MedGemma looks at the image, before it knows any number', '2. MedGemma asks the classifier', '3. The classifier answers', '4. MedGemma weighs both and decides',
             '5. MedGemma writes the report']
    assert [talk.index(n) for n in names] == sorted(talk.index(n) for n in names) and 'turn' not in talk.split('</style>')[1].replace('mgt-turn', '')
    assert 'What MedGemma sees in the image: Hard exudates are clear' in result_text(result)


def test_a_model_that_saw_nothing_and_follows_the_number_is_not_said_to_agree():
    nothing = 'The disc is on the left.\nLESION: none'
    result, _ = run([nothing, WRITES])
    assert result['action'] == 'report' and result['findings_present'] == ['lesion'] and result['seen'] == []
    for shown in (result_card(result), result_text(result)):
        assert 'The classifier is certain enough. MedGemma saw no sign of it in the image, and goes by the classifier.' in shown and 'classifier agree' not in shown
        assert 'The classifier says present, but MedGemma saw no sign of it.' in shown
    result, _ = run([nothing, WRITES], DARK, present=(), absent=('lesion',))
    assert result['action'] == 'report' and 'MedGemma and the classifier agree, and the classifier is certain enough.' in result_card(result)      # nothing seen, and none there
    result, _ = run(['The disc is on the left.', WRITES.replace('The hard exudates support', 'Cotton-wool spots support')])
    assert result['seen'] is None and result['report']['assessment']['text'] == 'The classifier says present. What MedGemma saw in the image is not known: it left no readable list.'


def test_the_waiting_page_says_where_it_is():
    from medgemma_tools.phone import Cases
    pages = []

    class Watched(MockLLM):
        def say(self, messages):
            pages.append(cases.page(case_id)[0])
            return MockLLM.say(self, messages)

        def __call__(self, messages, tools):
            pages.append(cases.page(case_id)[0])
            return MockLLM.__call__(self, messages, tools)
    cases = Cases(Agent(Watched(), [brightness_tool(**EYE)], report=True), 'key-of-the-tests')
    case_id = cases.put_image(png(BRIGHT))
    assert 'Step' not in cases.page(case_id)[0].split('</style>')[-1]            # it waits: nothing has begun
    cases.read_next(wait=0)
    who = 'The stand-in for MedGemma'
    for page, words in zip(pages, ('Step 1 of 4: %s is looking at the image.' % who, 'Step 2 of 4: The classifier is reading the image.',
                                   'Step 3 of 4: %s is weighing what it saw against the classifier.' % who, 'Step 4 of 4: %s is writing the report.' % who)):
        assert words in page, words
    assert len(pages) == 4 and '>Report<' in cases.page(case_id)[0] and stage([]).startswith('Step 1 of 4')


def test_without_a_report_nothing_is_other_than_before():
    tool = brightness_tool()
    agent = Agent(MockLLM(), [tool])
    result = agent.run(picture(BRIGHT), case_id='1')
    assert 'seen' not in result and 'report' not in result and len(result['raw']) == 2 and agent.system == A.SYSTEM
    assert set(tool.describe()) == {'name', 'description', 'findings', 'limits', 'by', 'show_limits', 'version'} and 'variance' not in result['tool_answers']['classify_lesion']['findings'][0]
    names = {Agent(MockLLM(), [t], report=r).version() for t in (tool, brightness_tool(**EYE)) for r in (False, True)}
    assert len(names) == 4                                                       # what the model is told and asked is part of the name
    with pytest.raises(ValueError, match='has to look at the image'):
        Agent(MockLLM(), [tool], report=True, see_image=False)
    with pytest.raises(ValueError, match='no image'):
        Agent(MockLLM(), [tool], report=True).run(dict(id='1', samples={'classify_lesion': [[0.9], [0.92]]}))
    with pytest.raises(ValueError, match='mild: not among the signs: drusen'):
        brightness_tool(signs=SIGNS, mild=['drusen'])


def test_the_variance_is_that_of_the_numbers_the_model_is_told():
    tool = ClassifierTool(lambda image: [[0.1], [0.2], [0.3]], 'c', 'd', ['lesion'], variance=True)
    one = tool.run({'id': '1', 'image': 0})[0]['findings'][0]
    assert (one['probability'], one['variance'], one['standard_deviation']) == (0.2, 0.01, 0.1)              # (0.01 + 0 + 0.01) / 2
    limits = tool.set_limits(0.05, 0.9)
    limits['findings']['lesion']['recalibration'] = [1.0, 1.0]                                                # every logit up by 1: 0.2320, 0.4046, 0.5381
    p = [1 / (1 + (1 - q) / q * np.exp(-1)) for q in (0.1, 0.2, 0.3)]
    assert tool.run({'id': '1', 'image': 0})[0]['findings'][0]['variance'] == float('%.2g' % np.var(p, ddof=1))
    single = ClassifierTool(lambda image: [0.2], 'c', 'd', ['lesion'], variance=True)
    assert 'variance' not in single.run({'id': '1', 'image': 0})[0]['findings'][0]
    assert R.number(0.0000548) == '0.000055' and R.number(0.058) == '0.058'


def test_a_turn_in_words_tells_the_server_so(monkeypatch):
    from medgemma_tools import llm as L
    bodies = []

    class Answer:
        def __enter__(self):
            return self

        def __exit__(self, *error):
            pass

        def read(self, *n):
            return b'{"choices": [{"message": {"content": "LESION: none"}}]}'
    monkeypatch.setattr(L, 'ask', lambda request, timeout: bodies.append(json.loads(request.data)) or Answer())
    server = OpenAIServer('http://localhost:8080/v1', 'google/medgemma-2-E4B-it')
    assert server.say([{'role': 'user', 'content': 'x'}])['content'] == 'LESION: none' and server.called == 'MedGemma' and OpenAIServer('http://a/v1', 'qwen').called == 'The model'
    server([{'role': 'user', 'content': 'x'}], [A.DECISION])
    assert 'tools' not in bodies[0] and bodies[0]['chat_template_kwargs'] == {'enable_thinking': False} and bodies[0]['reasoning_budget_tokens'] == 0 and bodies[0]['max_tokens'] == L.SAID
    assert bodies[1]['tools'] == [A.DECISION] and 'chat_template_kwargs' not in bodies[1] and bodies[1]['max_tokens'] == 1024
    # after a tool has answered in the conversation (the one that marks lesions), the model reasons before its words as before a call:
    # nothing is switched off, and the turn has the length of a call
    after = [{'role': 'user', 'content': 'x'}, {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'a', 'type': 'function', 'function': {'name': 'mark', 'arguments': {}}}]},
             {'role': 'tool', 'tool_call_id': 'a', 'name': 'mark', 'content': '{}'}, {'role': 'user', 'content': 'y'}]
    assert server.say(after)['content'] == 'LESION: none' and len(bodies) == 3
    assert 'tools' not in bodies[2] and 'chat_template_kwargs' not in bodies[2] and 'reasoning_budget_tokens' not in bodies[2] and bodies[2]['max_tokens'] == 1024
    assert [m['role'] for m in bodies[2]['messages']] == ['user', 'assistant', 'tool', 'user']
    OpenAIServer('http://localhost:8080/v1', 'google/medgemma-2-E4B-it', thinking=False).say(after)        # whoever switched it off keeps it off
    assert bodies[3]['chat_template_kwargs'] == {'enable_thinking': False} and 'reasoning_budget_tokens' not in bodies[3] and bodies[3]['max_tokens'] == 1024
    # wherever in the conversation the tool answered: the report is written two turns after the marks
    words = [{'role': 'assistant', 'content': 'LESION: none'}, {'role': 'user', 'content': 'z'}]
    server.say(after + words)
    assert 'chat_template_kwargs' not in bodies[4] and 'reasoning_budget_tokens' not in bodies[4] and bodies[4]['max_tokens'] == 1024
    # and only a tool's answer does it: after words of the model's own, a turn in words is written as before
    server.say(after[:1] + words)
    assert bodies[5]['chat_template_kwargs'] == {'enable_thinking': False} and bodies[5]['reasoning_budget_tokens'] == 0 and bodies[5]['max_tokens'] == L.SAID


def test_the_page_writes_reports_unless_it_is_told_not_to(tmp_path, monkeypatch):
    from medgemma_tools import cli
    (tmp_path / 'bright_for_reports.py').write_text('def load():\n    return lambda image: [[0.9], [0.92]]\n', encoding='utf-8')
    (tmp_path / 'card.yaml').write_text('name: classify_lesion\ndescription: Reads one photograph.\nlabels: [lesion]\nloader: bright_for_reports:load\nvariance: true\n'
                                        'signs: {drusen: dull yellow spots, scar: pale}\nquestions: ["Where is the disc?"]\nmild: [drusen]\n', encoding='utf-8')
    made = []
    monkeypatch.setattr('medgemma_tools.phone.serve', lambda agent, *a, **k: made.append(agent))
    monkeypatch.setattr('medgemma_tools.phone.check', lambda *a: None)
    with pytest.warns(UserWarning, match='no limits'):
        for more in ([], ['--no-report'], ['--blind']):
            cli.main(['phone', '--tool', str(tmp_path / 'card.yaml'), '--llm', 'mock'] + more)
    assert [a.report for a in made] == [True, False, False]
    assert (made[0].signs, made[0].questions, made[0].mild) == ({'drusen': 'dull yellow spots', 'scar': 'pale'}, ['Where is the disc?'], {'drusen'}) and made[0].tools[0].variance
    with pytest.raises(SystemExit, match='--blind keeps it from it'):
        cli.main(['phone', '--tool', str(tmp_path / 'card.yaml'), '--llm', 'mock', '--blind', '--report'])
