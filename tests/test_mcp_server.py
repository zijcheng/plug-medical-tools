"""The tools over MCP: a case from its beginning to its outcome, and everything that must not get a case out unread.

The 'network' of these tests is the brightness of the image, in two passes 0.01 below and above it. The 95 % interval of
two passes 0.02 apart reaches 0.0095 to each side of their mean. With the limits of tests/helpers.py (absent up to 0.20,
present from 0.71, by the interval):

    brightness 230:  230 / 255 = 0.902, interval [0.892, 0.911]: present
    brightness 128:  128 / 255 = 0.502, interval [0.492, 0.511]: a doctor reads
    brightness  10:   10 / 255 = 0.039, interval [0.030, 0.049]: absent
"""
import inspect
import io
import json
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request

import pytest
from PIL import Image

from helpers import BRIGHT, DARK, MIDDLE, brightness_tool, limits_for, png, soon
from test_segment import classifier, marker
import medgemma_tools
from medgemma_tools import ClassifierTool
from medgemma_tools import mcp_server as M
from medgemma_tools import mcp_view as V
from medgemma_tools.agent import DECISION

def final(case_id, present=(), absent=(), action='final_diagnosis'):
    return dict(case_id=case_id, action=action, findings_present=list(present), findings_absent=list(absent), reason='Probability as the tool gives it.')


def examined(desk, brightness, tools=('classify_lesion',)):
    """a case with its image, read by the tools -> its id"""
    case_id = desk.call('new_case', {})[0]['case_id']
    desk.put_image(case_id, png(brightness))
    for name in tools:
        assert 'error' not in desk.call(name, {'case_id': case_id})[0]
    return case_id


# ------------------------------------------------------------------ a case from its beginning to its outcome
def test_a_case_from_new_case_to_the_result_page():
    tool = brightness_tool()
    desk = M.Desk(tool, 'https://tools.example/')
    new, shown = desk.call('new_case', {})
    case_id = new['case_id']
    assert new['page_for_the_image'] == 'https://tools.example/case/' + case_id and new['kept_for_minutes'] == 60 and shown is None
    assert 'photograph of the skin' in new['next'] and 'classify_lesion' in new['next']
    page, found = desk.page(case_id)
    assert found and 'Put the image here' in page and 'type="file"' in page and 'told the numbers, not shown the picture' in page

    assert desk.put_image(case_id, png(BRIGHT)) == 'The image is here. Go back to Claude and say so.'
    assert 'The image is here' in desk.page(case_id)[0] and 'data:image/png;base64,' in desk.page(case_id)[0]
    answer, shown = desk.call('classify_lesion', {'case_id': case_id})
    image = Image.open(io.BytesIO(png(BRIGHT)))
    assert answer == tool.run({'id': case_id, 'image': image})[0] and shown is None          # word for word what the agent tells MedGemma
    assert answer['findings'][0]['probability'] == 0.902 and answer['findings'][0]['interval_95'] == [0.892, 0.911]
    assert answer['findings'][0]['verdict_of_the_validated_rule'] == 'present'
    assert 'The image has been examined' in desk.page(case_id)[0]

    out, shown = desk.call('submit_decision', final(case_id, present=['lesion']))
    assert (out['outcome'], out['action'], out['findings_present'], out['findings_absent']) == ('Reported: lesion', 'report', ['lesion'], [])
    assert out['why'] == 'model and validated rule agree' and out['validated'] is True and out['page_of_the_result'] == new['page_for_the_image']
    assert out['in_words'].splitlines()[:3] == ['Case %s: Reported: lesion' % case_id, '  Model and validated rule agree.',
                                                '  lesion: Present. Probability 0.902, 95 % interval 0.892 to 0.911.']
    assert 'doctor' not in out['next']
    page, found = desk.page(case_id)
    assert found and 'Reported: lesion' in page and 'mgt-track' in page and 'type="file"' not in page
    assert desk.cases[case_id]['image'] is None                              # the picture is dropped with the decision


def test_absent_is_reported_too():
    desk = M.Desk(brightness_tool())
    out = desk.call('submit_decision', final(examined(desk, DARK), absent=['lesion']))[0]
    assert (out['outcome'], out['action'], out['findings_present'], out['findings_absent']) == ('Reported: nothing found', 'report', [], ['lesion'])


# ------------------------------------------------------------------ the guard has the last word
def test_claude_may_refer_what_the_rule_would_report():
    desk = M.Desk(brightness_tool())
    out = desk.call('submit_decision', final(examined(desk, BRIGHT), action='doctor_reads'))[0]
    assert (out['action'], out['why'], out['findings_present']) == ('refer', 'the model refers', [])
    assert 'call no finding present or absent yourself' in out['next']


def test_claude_cannot_report_what_the_rule_refers():
    desk = M.Desk(brightness_tool())
    for lists in (dict(present=['lesion']), dict(absent=['lesion'])):
        out = desk.call('submit_decision', final(examined(desk, MIDDLE), **lists))[0]
        assert (out['outcome'], out['action'], out['why']) == ('Referred to a doctor', 'refer', 'outside the validated limits')


def test_a_disagreement_is_referred():
    desk = M.Desk(brightness_tool())
    assert desk.call('submit_decision', final(examined(desk, BRIGHT), absent=['lesion']))[0]['why'] == 'model and tool disagree'
    assert desk.call('submit_decision', final(examined(desk, DARK), present=['lesion']))[0]['why'] == 'model and tool disagree'


def test_the_first_decision_is_the_decision():
    # otherwise a model could hand in one list after the other until one is let through
    desk = M.Desk(brightness_tool())
    case_id = examined(desk, BRIGHT)
    first = desk.call('submit_decision', final(case_id, absent=['lesion']))[0]
    assert first['action'] == 'refer'
    assert desk.call('submit_decision', final(case_id, present=['lesion']))[0] == first      # what the rule itself would have reported
    assert desk.call('classify_lesion', {'case_id': case_id})[0] == first                    # and nothing is measured again
    assert 'Referred to a doctor' in desk.page(case_id)[0]


@pytest.mark.parametrize('wrong', [dict(action='report'), dict(findings_present='lesion'), dict(findings_present=['lesion'], findings_absent=['lesion']),
                                   dict(findings_present=[]), dict(findings_present=['Lesion'])])
def test_a_malformed_decision_is_no_decision(wrong):
    desk = M.Desk(brightness_tool())
    case_id = examined(desk, BRIGHT)
    out = desk.call('submit_decision', dict(final(case_id, present=['lesion']), **wrong))[0]
    assert (out['action'], out['why']) == ('refer', 'no valid decision from the model')
    assert desk.call('submit_decision', final(case_id, present=['lesion']))[0] == out


def test_every_tool_must_be_used_before_the_decision():
    desk = M.Desk([brightness_tool(), brightness_tool('classify_mole', 'mole')])
    case_id = examined(desk, BRIGHT, tools=['classify_lesion'])
    assert desk.call('submit_decision', final(case_id, present=['lesion', 'mole']))[0] == {'error': 'call first: classify_mole'}
    assert desk.cases[case_id]['result'] is None                             # sent back, not decided: the case is still open
    desk.call('classify_mole', {'case_id': case_id})
    assert desk.call('submit_decision', final(case_id, present=['lesion', 'mole']))[0]['outcome'] == 'Reported: lesion, mole'


def test_a_tool_asked_twice_gives_its_first_answer_again():
    # A Bayesian network draws its passes anew at every run. Asked until the interval suits, it would get out a case that it refers.
    answers = iter([[[0.40], [0.80]], [[0.90], [0.96]]])                     # the first run is unsure, a second one would be sure
    tool = ClassifierTool(lambda image: next(answers), 'classify_lesion', 'd', ['lesion'])
    tool.use_limits(limits_for(tool))
    desk = M.Desk(tool)
    case_id = desk.call('new_case', {})[0]['case_id']
    desk.put_image(case_id, png(BRIGHT))
    first = desk.call('classify_lesion', {'case_id': case_id})[0]
    assert first['findings'][0]['probability'] == 0.6 and desk.call('classify_lesion', {'case_id': case_id})[0] == first
    assert desk.call('submit_decision', final(case_id, present=['lesion']))[0]['why'] == 'outside the validated limits'


def test_without_limits_and_require_validated():
    with pytest.warns(UserWarning, match='no limits for classify_lesion'):
        desk = M.Desk(brightness_tool(limits=None))
    out = desk.call('submit_decision', final(examined(desk, BRIGHT), present=['lesion']))[0]
    assert (out['action'], out['validated'], out['why']) == ('report', False, "the model's word alone, no limits to check it: lesion")
    desk = M.Desk(brightness_tool(limits=None), require_validated=True)
    assert desk.call('submit_decision', final(examined(desk, BRIGHT), present=['lesion']))[0]['why'] == 'no validated limits'


# ------------------------------------------------------------------ the image
def test_no_reading_without_an_image_and_no_other_image_after_the_reading():
    desk = M.Desk(brightness_tool(), 'https://tools.example')
    case_id = desk.call('new_case', {})[0]['case_id']
    assert desk.call('classify_lesion', {'case_id': case_id})[0] == {
        'error': 'case %s has no image yet: the user puts it at https://tools.example/case/%s' % (case_id, case_id)}
    desk.put_image(case_id, png(DARK))
    desk.put_image(case_id, png(MIDDLE))                                     # the wrong picture chosen: another one, as long as no tool has read it
    assert desk.call('classify_lesion', {'case_id': case_id})[0]['findings'][0]['probability'] == 0.502
    with pytest.raises(ValueError, match='examined already'):                # what was measured belongs to the image that was measured
        desk.put_image(case_id, png(BRIGHT))
    out = desk.call('submit_decision', final(case_id, present=['lesion']))[0]
    assert out['action'] == 'refer'
    with pytest.raises(ValueError, match='examined already'):
        desk.put_image(case_id, png(BRIGHT))


def test_every_case_has_its_own_image():
    desk = M.Desk(brightness_tool())
    dark, bright = examined(desk, DARK, tools=[]), examined(desk, BRIGHT, tools=[])
    assert desk.call('classify_lesion', {'case_id': dark})[0]['findings'][0]['probability'] == 0.039
    assert desk.call('classify_lesion', {'case_id': bright})[0]['findings'][0]['probability'] == 0.902
    assert desk.call('submit_decision', final(dark, absent=['lesion']))[0]['action'] == 'report'
    assert desk.cases[bright]['result'] is None


def test_what_is_no_image_is_refused():
    desk = M.Desk(brightness_tool())
    case_id = desk.call('new_case', {})[0]['case_id']
    for wrong in (b'', b'not an image', png(BRIGHT)[:40]):
        with pytest.raises(ValueError, match='no image the server can open'):
            desk.put_image(case_id, wrong)
    with pytest.raises(LookupError, match='No such case'):
        desk.put_image('0' * 20, png(BRIGHT))
    with pytest.raises(LookupError):                                         # asked before the bytes are looked at
        desk.put_image('0' * 20, b'not an image')
    assert desk.cases[case_id]['image'] is None


def test_a_photograph_is_read_as_it_was_held():
    # A phone stores the picture as the sensor lay, with a note of how it was held: 6 = turn it a quarter to the right.
    seen = []
    tool = ClassifierTool(lambda image: seen.append((image.size, image.getpixel((0, 0)))) or [0.5], 'classify_lesion', 'd', ['lesion'])
    desk = M.Desk(tool.set_limits(0.2, 0.7) and tool)
    held = Image.new('L', (4, 2), 0)                                         # 4 wide, 2 high, as stored; bright at the lower left
    held.putpixel((0, 1), 200)
    note = Image.Exif()
    note[0x0112] = 6
    buffer = io.BytesIO()
    held.save(buffer, 'PNG', exif=note)
    case_id = desk.call('new_case', {})[0]['case_id']
    desk.put_image(case_id, buffer.getvalue())
    desk.call('classify_lesion', {'case_id': case_id})
    assert seen == [((2, 4), 200)]                                           # 2 wide, 4 high; the lower left has come to the upper left
    shown = desk.cases[case_id]['thumb']                                     # and so it stands on the page of the case
    assert (shown.size, shown.getpixel((0, 0))) == ((2, 4), (200, 200, 200))


def test_an_image_is_kept_as_it_was_sent_and_refused_if_claude_could_not_be_shown_it():
    np = pytest.importorskip('numpy')
    desk, sent = M.Desk(brightness_tool()), png(BRIGHT)
    case_id = desk.call('new_case', {})[0]['case_id']
    desk.put_image(case_id, sent)
    assert desk.cases[case_id]['image'] is sent                              # unfolded, it would take thirty times the memory until the decision
    buffer = io.BytesIO()
    Image.fromarray(np.full((8, 8), 2600, dtype=np.uint16)).save(buffer, 'PNG')
    desk.put_image(case_id, buffer.getvalue())                               # 16 bits a pixel: for a tool that reads it itself ...
    seeing = M.Desk(brightness_tool(), show_image=True)
    with pytest.raises(ValueError, match='16 bits a pixel'):                 # ... but as a copy to look at it would be all white
        seeing.put_image(seeing.call('new_case', {})[0]['case_id'], buffer.getvalue())


def test_a_tool_that_fails_is_an_error_and_decides_nothing():
    def predict(image):
        raise RuntimeError('expected 3 channels')
    desk = M.Desk(ClassifierTool(predict, 'classify_lesion', 'd', ['lesion'], limits=None), require_validated=True)
    case_id = desk.call('new_case', {})[0]['case_id']
    desk.put_image(case_id, png(BRIGHT))
    assert desk.call('classify_lesion', {'case_id': case_id})[0] == {'error': 'the tool could not read the image: expected 3 channels'}
    assert desk.call('submit_decision', final(case_id, present=['lesion']))[0] == {'error': 'call first: classify_lesion'}


def test_claude_is_shown_the_image_only_when_asked_to():
    desk = M.Desk([brightness_tool(), brightness_tool('classify_mole', 'mole')])
    case_id = desk.call('new_case', {})[0]['case_id']
    desk.put_image(case_id, png(BRIGHT, size=(3000, 1500)))
    assert [desk.call(name, {'case_id': case_id})[1] for name in ('classify_lesion', 'classify_mole', 'classify_lesion')] == [None, None, None]
    assert 'You are not shown the image' in desk.instructions() and 'unless the image speaks against it' not in desk.instructions()

    desk = M.Desk([brightness_tool(), brightness_tool('classify_mole', 'mole')], show_image=True)
    case_id = desk.call('new_case', {})[0]['case_id']
    desk.put_image(case_id, png(BRIGHT, size=(3000, 1500)))
    answer, shown = desk.call('classify_lesion', {'case_id': case_id})
    copy = Image.open(io.BytesIO(shown))
    assert (copy.format, copy.size) == ('JPEG', (1024, 512)) and answer['findings'][0]['probability'] == 0.902      # a smaller copy; the tool read the image itself
    assert desk.call('classify_mole', {'case_id': case_id})[1] is None and desk.call('classify_lesion', {'case_id': case_id})[1] is None     # once
    assert 'follow it unless the image speaks against it' in desk.instructions() and 'The image comes with the first tool' in desk.instructions()
    assert 'Claude is sent a copy to look at' in desk.page(desk.call('new_case', {})[0]['case_id'])[0]


# ------------------------------------------------------------------ a tool that marks where lesions are
# The marker of test_segment.py: in every image a block of haemorrhage (0.9) and one pixel of hard exudate (0.6). In a photograph of
# 200 x 100 the line round the block is at columns 85 and 86 of row 30, and nothing is drawn at column 10 of row 90.
def with_the_image(desk):
    case_id = desk.call('new_case', {})[0]['case_id']
    desk.put_image(case_id, png(BRIGHT, size=(200, 100)))
    return case_id


def test_the_marks_come_before_the_classifier_and_stand_on_the_page_of_the_case():
    desk = M.Desk([classifier(), marker()], 'https://tools.example')         # in any order: the one that marks is asked first
    assert 'call mark_lesions first, then classify_lesion with this case_id, then submit_decision' in desk.call('new_case', {})[0]['next']
    case_id = with_the_image(desk)
    assert desk.call('classify_lesion', {'case_id': case_id}) == ({'error': 'call first: mark_lesions'}, None)
    answer, shown = desk.call('mark_lesions', {'case_id': case_id})
    image = Image.open(io.BytesIO(png(BRIGHT, size=(200, 100))))
    assert answer == marker().read({'id': case_id, 'image': image})['answer'] and shown is None      # word for word what MedGemma is told, and no picture
    assert [m['kind'] for m in desk.cases[case_id]['marks']['mark_lesions']] == ['haemorrhages', 'hard exudates']
    assert desk.call('submit_decision', final(case_id, present=['lesion']))[0] == {'error': 'call first: classify_lesion'}
    assert desk.call('classify_lesion', {'case_id': case_id})[0]['findings'][0]['probability'] == 0.902
    assert desk.call('mark_lesions', {'case_id': case_id}) == (answer, None)                         # asked again: its first answer
    out = desk.call('submit_decision', final(case_id, present=['lesion']))[0]
    assert out['action'] == 'report' and '  mark_lesions marked: haemorrhages: 1 mark; hard exudates: 1 mark' in out['in_words'].splitlines()
    page, card = desk.page(case_id)[0], desk.card(case_id)
    assert 'Where the segmentation network marked lesions' in page and 'class="mgt-picture"' in page and '2 marks' in page
    assert 'Where the segmentation network marked lesions' in card and '2 marks' in card and '<img' not in card      # through Claude go the numbers, no picture
    assert desk.cases[case_id]['image'] is None and list(desk.cases[case_id]['pictures']) == ['mark_lesions']


def test_claude_is_shown_the_image_with_the_marks_only_when_asked_to():
    desk = M.Desk([marker(), classifier()], show_image=True)
    case_id = with_the_image(desk)
    answer, shown = desk.call('mark_lesions', {'case_id': case_id})
    copy = Image.open(io.BytesIO(shown)).convert('RGB')
    line, plain = copy.getpixel((85, 30)), copy.getpixel((10, 90))
    assert copy.size == (200, 100) and line[2] - line[0] > 40 and max(plain) - min(plain) < 12 and min(plain) > 215      # light blue on the grey of the image
    assert desk.call('classify_lesion', {'case_id': case_id})[1] is None and desk.call('mark_lesions', {'case_id': case_id})[1] is None     # once
    seeing, blind, without = desk.instructions(), M.Desk([marker(), classifier()]).instructions(), M.Desk(classifier(), show_image=True).instructions()
    assert '2. Call every examination tool with the case id. Call mark_lesions first: it marks the places where it finds lesions' in seeing
    assert 'The image comes back with a line round every marked place' in seeing and 'no finding is present because of a mark' in seeing
    assert 'Call mark_lesions first' in blind and 'The image comes back' not in blind and 'You are not shown the image' in blind
    assert '2. Call every examination tool with the case id.\n3. ' in without and 'marks' not in without

    desk = M.Desk([marker(cut=0.95), classifier()], show_image=True)         # nothing reaches its cut: nothing is marked
    case_id = with_the_image(desk)
    answer, shown = desk.call('mark_lesions', {'case_id': case_id})
    copy = Image.open(io.BytesIO(shown)).convert('RGB')
    assert answer['marked'] == [] and max(copy.getpixel((85, 30))) - min(copy.getpixel((85, 30))) < 12              # the image as it is
    assert desk.call('classify_lesion', {'case_id': case_id})[1] is None
    desk.call('submit_decision', final(case_id, present=['lesion']))
    assert 'Nothing marked' in desk.page(case_id)[0] and 'class="mgt-picture"' not in desk.page(case_id)[0]


# ------------------------------------------------------------------ the cases
def test_cases_are_forgotten():
    now = [0.0]
    desk = M.Desk(brightness_tool(), keep=600, max_cases=3, clock=lambda: now[0])
    old = examined(desk, BRIGHT)
    now[0] = 599.0
    assert desk.page(old)[1] and desk.call('new_case', {})[0]['kept_for_minutes'] == 10
    now[0] = 601.0
    page, found = desk.page(old)
    assert not found and 'No such case' in page and old not in desk.cases
    assert 'no such tool or case' in desk.call('submit_decision', final(old, present=['lesion']))[0]['error']
    with pytest.raises(LookupError):
        desk.put_image(old, png(BRIGHT))
    ids = [desk.call('new_case', {})[0]['case_id'] for _ in range(4)]         # with the one of 599 s: five. The oldest two go.
    assert list(desk.cases) == ids[1:] and len(set(ids)) == 4 and all(len(i) == 20 for i in ids)


def test_the_hour_goes_on_while_the_machine_sleeps():
    assert inspect.signature(M.Desk).parameters['clock'].default is time.time      # time.monotonic stands still on a Mac whose lid is closed


def test_a_case_is_forgotten_on_time_though_nobody_asks_again(monkeypatch):
    uvicorn = pytest.importorskip('uvicorn')
    now, seen, before = [0.0], [], set(threading.enumerate())

    def run(desk, **how):                                                    # the server is up, and no request comes
        examined(desk, BRIGHT)
        now[0] = 600.0
        threading.Event().wait(1.2)                                          # the beat of a second has come by: ten minutes are not over yet
        seen.append(len(desk.cases))
        now[0] = 600.1
        soon(lambda: not desk.cases)
        seen.append(len(desk.cases))
    monkeypatch.setattr(uvicorn, 'run', run)
    monkeypatch.setattr(M, 'application', lambda desk, key: desk)
    M.serve(brightness_tool(), keep=600, clock=lambda: now[0])
    assert seen == [1, 0]
    assert soon(lambda: set(threading.enumerate()) <= before)                # the server has ended, and its beat with it


def test_what_is_no_tool_and_no_case():
    desk = M.Desk(brightness_tool())
    case_id = examined(desk, BRIGHT)
    for name, arguments in (('classify_lesion', {}), ('classify_lesion', {'case_id': 'another'}), ('classify_lesion', None), ('classify_lesion', {'case_id': None}),
                            ('read_ecg', {'case_id': case_id}), ('submit_decision', {'action': 'final_diagnosis'})):
        answer, shown = desk.call(name, arguments)
        assert shown is None and answer['error'].startswith('no such tool or case; the tools are new_case, classify_lesion, submit_decision'), (name, arguments)
    assert desk.cases[case_id]['result'] is None


def test_the_tools_as_claude_is_shown_them():
    tool = brightness_tool()
    new, read, decide = M.Desk(tool).schemas()
    assert new == {'name': 'new_case', 'description': M.NEW_CASE, 'parameters': {'type': 'object', 'properties': {}}}
    assert read['name'] == 'classify_lesion' and read['parameters'] == tool.schema()['function']['parameters']
    assert read['description'] == 'Reads one photograph of the skin. Takes the case_id of new_case, once the user has put the image on the page of the case.'
    asked = DECISION['function']['parameters']
    assert decide['name'] == 'submit_decision' and decide['description'].startswith(DECISION['function']['description'])
    assert decide['parameters']['required'] == ['case_id'] + asked['required'] and list(decide['parameters']['properties']) == ['case_id'] + list(asked['properties'])
    assert 'case_id' not in asked['properties'] and 'case_id' not in asked['required']       # the agent's own question is left as it was


def test_tools_this_server_cannot_offer():
    with pytest.raises(ValueError, match='new_case is taken'):
        M.Desk(brightness_tool('new_case'))
    with pytest.raises(ValueError, match='submit_decision is taken'):
        M.Desk(brightness_tool('submit_decision'))
    with pytest.raises(ValueError, match='read another field of the case: read_ecg'):
        M.Desk(ClassifierTool(lambda ecg: [0.5], 'read_ecg', 'd', ['AF'], input='ecg', limits=None), require_validated=True)


def test_names_are_written_into_the_page_as_text():
    tool = brightness_tool(finding='<b>lesion</b>', modality='<script>alert(1)</script>')
    desk = M.Desk(tool)
    case_id = desk.call('new_case', {})[0]['case_id']
    assert '<script>alert' not in desk.page(case_id)[0] and '&lt;script&gt;alert(1)&lt;/script&gt;' in desk.page(case_id)[0]
    desk.put_image(case_id, png(BRIGHT))
    desk.call('classify_lesion', {'case_id': case_id})
    desk.call('submit_decision', dict(final(case_id, present=['<b>lesion</b>']), reason='<img src=x onerror=alert(1)>'))
    page = desk.page(case_id)[0]
    assert 'Reported: &lt;b&gt;lesion&lt;/b&gt;' in page and '<b>lesion' not in page and '<img src=x' not in page
    assert '<script' not in desk.page('<script>')[0]


def test_the_key_must_be_hard_to_guess():
    assert M.check_key('a-key_of-16-chars') == 'a-key_of-16-chars'
    for wrong in ('', None, 'short', 'with a space in it 123', 'with/a/slash/in/it/123'):
        with pytest.raises(ValueError, match='16 or more'):
            M.check_key(wrong)


# ------------------------------------------------------------------ over MCP
def texts(result):
    return [json.loads(c.text) for c in result.content if c.type == 'text']


def test_listed_and_called_over_mcp():
    anyio = pytest.importorskip('anyio')
    pytest.importorskip('mcp')
    from mcp.client.client import Client

    async def conversation(show_image):
        desk = M.Desk(brightness_tool(), show_image=show_image)
        async with Client(M.protocol(desk)) as claude:
            tools = (await claude.list_tools()).tools
            assert [(t.name, t.description, t.input_schema) for t in tools] == [(s['name'], s['description'], s['parameters']) for s in desk.schemas()]
            early = await claude.call_tool('classify_lesion', {'case_id': 'none'})
            assert early.is_error and 'no such tool or case' in texts(early)[0]['error']
            new = await claude.call_tool('new_case', {})
            case_id = texts(new)[0]['case_id']
            assert not new.is_error and [c.type for c in new.content] == ['text']
            desk.put_image(case_id, png(BRIGHT))
            read = await claude.call_tool('classify_lesion', {'case_id': case_id})
            assert not read.is_error and [c.type for c in read.content] == (['text', 'image'] if show_image else ['text'])
            assert texts(read)[0]['findings'][0]['verdict_of_the_validated_rule'] == 'present'
            if show_image:
                import base64
                assert read.content[1].mime_type == 'image/jpeg' and Image.open(io.BytesIO(base64.b64decode(read.content[1].data))).size == (8, 8)
            out = await claude.call_tool('submit_decision', final(case_id, present=['lesion']))
            assert not out.is_error and texts(out)[0]['outcome'] == 'Reported: lesion'
            # every answer also as an object, for the page in the conversation; and with the decision the card, which is for the page alone
            assert new.structured_content == texts(new)[0] and read.structured_content == texts(read)[0] and out.structured_content == texts(out)[0]
            card = out.meta[V.CARD]
            assert V.CARD not in (new.meta or {}) and V.CARD not in (read.meta or {}) and V.CARD not in (early.meta or {})
            assert card.startswith('<div class="mgt-card"') and 'Reported: lesion' in card and 'mgt-track' in card and '<style' not in card and '<script' not in card
            assert ('<img' in card) == show_image                            # a copy of the image passes Claude's servers only where Claude is shown it anyway

    for show_image in (False, True):
        anyio.run(conversation, show_image)
    assert M.protocol(M.Desk(brightness_tool())).instructions == M.Desk(brightness_tool()).instructions()


def test_the_page_in_the_conversation_is_offered_with_the_first_and_the_last_tool():
    anyio = pytest.importorskip('anyio')
    pytest.importorskip('mcp')
    from mcp.client.client import Client

    async def asked():
        desk = M.Desk(brightness_tool(), 'https://tools.example:8443/')
        server = M.protocol(desk)
        assert server.extensions == {'io.modelcontextprotocol/ui': {}}
        async with Client(server) as claude:
            tools = {t.name: t.meta for t in (await claude.list_tools()).tools}
            names = {'ui': {'resourceUri': 'ui://medgemma-tools/case'}, 'ui/resourceUri': 'ui://medgemma-tools/case'}
            assert tools == {'new_case': names, 'classify_lesion': None, 'submit_decision': names}
            allowed = {'ui': {'csp': {'connectDomains': ['https://tools.example:8443']}, 'prefersBorder': False}}      # to send to this server, nothing else
            listed = (await claude.list_resources()).resources
            assert [(r.uri, r.mime_type, r.meta) for r in listed] == [('ui://medgemma-tools/case', 'text/html;profile=mcp-app', allowed)]
            page = (await claude.read_resource('ui://medgemma-tools/case')).contents[0]
            assert (page.uri, page.mime_type, page.meta) == ('ui://medgemma-tools/case', 'text/html;profile=mcp-app', allowed)
            assert page.text == V.view(desk.where(), medgemma_tools.__version__) and 'told the numbers, not shown the picture' in page.text
            with pytest.raises(Exception, match='no such resource'):
                await claude.read_resource('ui://medgemma-tools/another')

    anyio.run(asked)


def test_the_page_in_the_conversation_loads_nothing_and_keeps_a_text_a_text():
    page = V.view('One photograph. It goes to the server of the tools.', '1.2.3')
    assert '"One photograph. It goes to the server of the tools."' in page and "version: '1.2.3'" in page and "['medgemma-tools/card']" in page
    assert '__' not in page.replace('__proto__', '')                         # every place to fill in was filled in
    assert not re.search(r'(src|href)\s*=|@import|url\(|import\s', page)        # no script, style, font or picture of another address
    assert "protocolVersion: '2026-01-26'" in page and 'ui/notifications/size-changed' in page and 'ui/notifications/tool-result' in page
    hostile = V.view('</script><script>alert(1)</script>')                   # the name of a modality cannot end the script and begin another
    assert hostile.count('<script>') == 1 and hostile.count('</script>') == 1 and '"\\u003c/script>\\u003cscript>alert(1)\\u003c/script>"' in hostile
    assert V.resource_meta('http://127.0.0.1:8000')['ui']['csp'] == {'connectDomains': ['http://127.0.0.1:8000']}
    assert V.resource_meta('https://abc.example/some/path')['ui']['csp'] == {'connectDomains': ['https://abc.example']}


FRAME = """
class Element {
  constructor(tag) { Object.assign(this, {tag, children: [], files: [], value: '', textContent: '', dataset: {}}); }
  append(...more) { this.children.push(...more); }
  replaceChildren(...only) { this.children = only; }
  setAttribute() {}
  getBoundingClientRect() { return {height: 100}; }
  all() { return [this, ...this.children.flatMap(c => c.all())]; }
}
const main = new Element('main'), sent = [], posted = [];
globalThis.document = {getElementById: () => main, createElement: tag => new Element(tag), querySelectorAll: () => [], documentElement: new Element('html')};
globalThis.window = {parent: {postMessage: m => posted.push(m)}, addEventListener: () => {}};
let answer;
globalThis.fetch = async (address, how) => { sent.push(address + ' ' + how.body.name); if (!answer) throw new TypeError('Load failed'); return answer; };
const answers = (status, kind, text) => ({ok: status < 300, status, text: async () => text, headers: {get: () => kind}});
const part = name => main.all().find(e => e.tag === name || e.className === name);
(0, eval)(SCRIPT + '; globalThis.take = take;');
(async () => {
  const out = [];
  for (const [size, what] of [[5, null], [5, answers(502, 'text/html', '<!DOCTYPE html> Bad gateway')], [5, answers(400, 'text/plain; charset=utf-8', 'This is no image.')], [20971521, null],
                              [5, answers(200, 'text/plain; charset=utf-8', 'The image is here.')]]) {
    answer = what; sent.length = 0; posted.length = 0;
    take({case_id: '7', page_for_the_image: 'https://tools/case/7'}, false, '');
    const file = part('input');
    file.files = [{name: 'photo.jpg', size}]; file.value = 'photo.jpg';
    const done = file.onchange();
    await Promise.race([done, new Promise(r => setTimeout(r, 50))]);         // told Claude, it waits for the app to answer
    out.push([part('mgt-note mgt-said').textContent, file.value, sent.join(), posted.filter(m => m.method === 'ui/message').map(m => m.params.content[0].text).join()]);
  }
  console.log(JSON.stringify(out));
})();
"""


def test_the_button_in_the_conversation_says_what_went_wrong_and_takes_the_same_image_again(tmp_path):
    node = shutil.which('node')
    if node is None:
        pytest.skip('node is not installed: the script of the page is not run')
    script = V.view('One photograph.').split('<script>')[1].split('</script>')[0]
    (tmp_path / 'frame.js').write_text(FRAME.replace('SCRIPT', json.dumps(script)), encoding='utf-8')
    done = subprocess.run([node, str(tmp_path / 'frame.js')], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert done.returncode == 0, done.stderr
    lost, way = 'The image could not be sent from here. Open https://tools/case/7 and put it there.', 'https://tools/case/7 photo.jpg'
    assert json.loads(done.stdout) == [
        [lost, '', way, ''],                                                 # no connection. The choice is emptied: the same image can be chosen again
        [lost, '', way, ''],                                                 # the words of a tunnel are not shown as the server's
        ['This is no image.', '', way, ''],
        ['The image is larger than 20 MB.', '', '', ''],                     # said before it is sent for nothing
        ['Telling Claude ...', 'photo.jpg', way, 'The image of case 7 is there.']]


def http(method, address, data=None, headers=None):
    try:
        with urllib.request.urlopen(urllib.request.Request(address, data, headers or {}, method=method), timeout=30) as answer:
            return answer.status, answer.read().decode('utf-8'), {k.lower(): v for k, v in answer.headers.items()}
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode('utf-8'), {k.lower(): v for k, v in error.headers.items()}


def test_served_over_http(monkeypatch):
    """The whole road: the server on a port of this machine, Claude's side as an MCP client, the user's side as plain requests to the page."""
    anyio = pytest.importorskip('anyio')
    pytest.importorskip('mcp')
    uvicorn = pytest.importorskip('uvicorn')
    from mcp.client.client import Client

    key = 'a-key-for-the-tests-0123'
    desk = M.Desk(brightness_tool())
    server = uvicorn.Server(uvicorn.Config(M.application(desk, key), host='127.0.0.1', port=0, log_level='warning'))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        assert soon(lambda: server.started)
        base = 'http://127.0.0.1:%d' % server.servers[0].sockets[0].getsockname()[1]
        desk.public_url = base

        async def conversation(mode):
            async with Client('%s/%s/mcp' % (base, key), mode=mode) as claude:
                assert [t.name for t in (await claude.list_tools()).tools] == ['new_case', 'classify_lesion', 'submit_decision']
                new = texts(await claude.call_tool('new_case', {}))[0]
                page = new['page_for_the_image']
                assert page == '%s/case/%s' % (base, new['case_id'])

                status, text, headers = http('GET', page)                    # the user opens the page ...
                assert status == 200 and 'Put the image here' in text and headers['content-type'].startswith('text/html')
                assert headers['cache-control'] == 'no-store' and "default-src 'none'" in headers['content-security-policy']
                assert http('PUT', page, b'not an image')[:2] == (400, 'This is no image the server can open. PNG and JPEG are safe choices.')
                with monkeypatch.context() as smaller:
                    smaller.setattr(M, 'MAX_BYTES', 1000)
                    assert http('PUT', page, png(DARK) + b'\0' * 1000)[:2] == (413, 'The image is larger than 20 MB.')
                # The button in the conversation sends from another origin. The browser asks first whether it may, then sends.
                status, _, headers = http('OPTIONS', page, headers={'Origin': 'https://frame.example', 'Access-Control-Request-Method': 'PUT'})
                assert status == 204 and headers['access-control-allow-origin'] == '*' and headers['access-control-allow-methods'] == 'PUT'
                status, text, headers = http('PUT', page, png(DARK), {'Origin': 'https://frame.example'})                # ... and puts the image there
                assert (status, text) == (200, 'The image is here. Go back to Claude and say so.') and headers['access-control-allow-origin'] == '*'
                assert http('PUT', page, b'not an image', {'Origin': 'https://frame.example'})[2]['access-control-allow-origin'] == '*'       # a refusal can be read too
                assert 'access-control-allow-origin' not in http('GET', page)[2]                                         # the page of a case is not for other pages to read

                read = await claude.call_tool('classify_lesion', {'case_id': new['case_id']})
                assert texts(read)[0]['findings'][0]['interval_95'] == [0.03, 0.049]
                assert http('PUT', page, png(BRIGHT))[0] == 400              # too late for another image
                out = texts(await claude.call_tool('submit_decision', final(new['case_id'], absent=['lesion'])))[0]
                assert (out['outcome'], out['page_of_the_result']) == ('Reported: nothing found', page)
                status, text, _ = http('GET', page)
                assert status == 200 and 'Reported: nothing found' in text and 'Absent' in text

        for mode in ('auto', 'legacy'):                                      # the protocol of 2026, and the one that begins with a handshake
            anyio.run(conversation, mode)
        assert http('GET', base + '/case/' + '0' * 20)[0] == 404 and http('PUT', base + '/case/' + '0' * 20, png(DARK))[0] == 404
        # without the key there is no connector: not under another key, not at the usual place
        post = lambda path: http('POST', base + path, json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'}).encode())[0]  # noqa: E731
        assert post('/mcp') == 404 and post('/another-key-0123456789/mcp') == 404 and http('GET', base + '/')[0] == 404
    finally:
        server.should_exit = True
        thread.join(10)


def test_the_command_line_serves_the_tools_of_a_card(tmp_path, monkeypatch, capsys):
    pytest.importorskip('mcp')
    uvicorn = pytest.importorskip('uvicorn')
    from medgemma_tools.cli import main
    module = 'brightness_' + tmp_path.name.replace('-', '_')
    (tmp_path / (module + '.py')).write_text('import numpy as np\n\n\ndef load():\n    return lambda image: [np.asarray(image).mean() / 255]\n', encoding='utf-8')
    (tmp_path / 'card.yaml').write_text('name: classify_lesion\ndescription: Reads one photograph.\nlabels: [lesion]\nloader: %s:load\n' % module, encoding='utf-8')
    ran = []
    monkeypatch.setattr(uvicorn, 'run', lambda app, **how: ran.append((app, how)))
    main(['serve', '--tool', str(tmp_path / 'card.yaml'), '--public-url', 'https://tools.example/', '--key', 'a-key-for-the-tests-0123', '--port', '8123',
          '--require-validated'])
    out = capsys.readouterr().out
    assert 'Tools: classify_lesion' in out and '\n  https://tools.example/a-key-for-the-tests-0123/mcp\n' in out and 'cannot reach' not in out
    assert 'told the numbers and not shown the images' in out
    app, how = ran[0]
    assert how == {'host': '127.0.0.1', 'port': 8123, 'log_level': 'warning'}                # no line per request: the addresses hold the key
    assert sorted({route.path for route in app.routes}) == ['/a-key-for-the-tests-0123/mcp', '/case/{case_id}']

    monkeypatch.setenv('MEDGEMMA_TOOLS_MCP_KEY', 'the-key-of-the-environment')
    with pytest.warns(UserWarning, match='no limits for classify_lesion'):
        main(['serve', '--tool', str(tmp_path / 'card.yaml'), '--show-image'])
    out = capsys.readouterr().out
    assert '\n  http://127.0.0.1:8000/the-key-of-the-environment/mcp\n' in out and 'Claude cannot reach this address' in out and 'sent a copy of every image' in out
    monkeypatch.delenv('MEDGEMMA_TOOLS_MCP_KEY')
    main(['serve', '--tool', str(tmp_path / 'card.yaml'), '--require-validated'])
    first = capsys.readouterr().out
    main(['serve', '--tool', str(tmp_path / 'card.yaml'), '--require-validated'])
    assert first != capsys.readouterr().out and len(first.split('/')[3]) >= 32               # a new key at every start, hard to guess
