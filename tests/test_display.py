"""The result card: what it says is what the agent decided, nothing a case carries can change the page, and every
text can be read (contrast worked out with the formula of WCAG 2)."""
import base64
import io
import json
import re
import sys
import types
from html.parser import HTMLParser

import numpy as np
import pytest
from PIL import Image

from medgemma_tools import Agent, ClassifierTool, MockLLM, display, result_card, result_text, show
from medgemma_tools.display import conversation, conversation_card
from medgemma_tools.llm import ScriptedLLM


def lesion_tool():
    """three passes per case, 0.04 apart around the number the case carries; limits by hand: absent up to 0.2, present from 0.8"""
    tool = ClassifierTool(lambda p: [[p - 0.04], [p], [p + 0.04]], 'find_lesion', 'Reads one scan.', ['lesion'], by='interval')
    tool.set_limits(absent_below=0.2, present_above=0.8)
    return tool


def result_of(p, case_id='c-1', llm=None):
    return Agent(llm or MockLLM(), [lesion_tool()], see_image=False).run(p, case_id=case_id)


class Page(HTMLParser):
    """reads the card as a browser would: which elements there are, whether each one is closed, the text one can see"""

    def __init__(self, text):
        super().__init__(convert_charrefs=True)
        self.open, self.elements, self.words, self.balanced = [], [], [], True
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.elements.append((tag, dict(attrs)))
        if tag != 'img':
            self.open.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.elements.append((tag, dict(attrs)))

    def handle_endtag(self, tag):
        if not self.open or self.open.pop() != tag:
            self.balanced = False

    def handle_data(self, data):
        if self.open and self.open[-1] != 'style' and data.strip():
            self.words.append(data.strip())

    def of(self, name):
        return [attrs for tag, attrs in self.elements if attrs.get('class') == name]


# ------------------------------------------------------------------ what the card says
def test_the_card_says_what_the_agent_decided():
    # Passes 0.90, 0.94, 0.98: probability 0.94; the 95 % interval of three passes reaches from 0.90 + 0.05 * 0.04 = 0.902 to
    # 0.94 + 0.95 * 0.04 = 0.978. Its low end is above 0.8: present. The stand-in model follows the rule: reported.
    result = result_of(0.94)
    assert result['findings'] == [dict(finding='lesion', tool='find_lesion', probability=0.94, interval=[0.902, 0.978], level=95, verdict='present',
                                       limits=[0.2, 0.8], by='interval', validated=False)]
    page = Page(result_card(result))
    assert page.balanced and page.open == []
    assert page.words == ['Case c-1', 'Reported: lesion', 'Model and rule agree (limits set by hand, not validated).',
                          'lesion', 'Present', '0.940', '95 % interval 0.902 to 0.978',
                          'Limits set by hand, not validated: absent if the interval stays at or below 0.200, present at or above 0.800.',
                          'The model: Probabilities: lesion 0.940.', 'Research software. Not a medical device, and not for a diagnosis.']
    # the scale from 0 to 1: the rule decides by itself up to 0.2 and from 0.8; the interval from 0.902, 0.076 wide; the probability at 0.94
    assert [z['style'] for z in page.of('mgt-zone')] == ['left: 0; width: 20.0%'] and [z['style'] for z in page.of('mgt-zone mgt-right')] == ['left: 80.0%; right: 0']
    assert [b['style'] for b in page.of('mgt-band')] == ['left: 90.2%; width: 7.6%'] and [d['style'] for d in page.of('mgt-dot')] == ['left: 94.0%']
    # the same in words for whoever does not see the picture: on the scale, and on the card as a whole
    assert page.of('mgt-track')[0]['aria-label'].startswith('Probability 0.940, 95 % interval 0.902 to 0.978. Limits set by hand')
    assert page.of('mgt-card')[0]['aria-label'] == 'Case c-1. Reported: lesion' and page.of('mgt-go') and not page.of('mgt-stop')
    assert result_text(result).splitlines() == [
        'Case c-1: Reported: lesion', '  Model and rule agree (limits set by hand, not validated).',
        '  lesion: Present. Probability 0.940, 95 % interval 0.902 to 0.978.',
        '    Limits set by hand, not validated: absent if the interval stays at or below 0.200, present at or above 0.800.',
        '  The model: Probabilities: lesion 0.940.']


def test_a_referred_case_and_a_case_the_guard_stops():
    # Passes 0.46, 0.50, 0.54: the interval [0.462, 0.538] lies between the limits. The rule refers, and so does the model.
    page = Page(result_card(result_of(0.5, 'c-2')))
    assert page.words[:5] == ['Case c-2', 'Referred to a doctor', 'The model refers.', 'lesion', 'A doctor reads'] and '95 % interval 0.462 to 0.538' in page.words
    assert page.of('mgt-stop') and not page.of('mgt-go')                         # not by colour alone: another sign, and the words
    # a model that calls every case free of the finding, on a case the rule holds present: the guard refers it
    careless = MockLLM(decide=lambda answers: dict(action='final_diagnosis', findings_present=[], findings_absent=['lesion'], reason='Nothing to see.'))
    page = Page(result_card(result_of(0.94, 'c-3', careless)))
    assert page.words[:5] == ['Case c-3', 'Referred to a doctor', 'Model and tool disagree.', 'lesion', 'Present'] and 'The model: Nothing to see.' in page.words


def test_without_limits_and_without_an_interval_the_card_says_so():
    tool = ClassifierTool(lambda p: [p], 'find_nodule', 'Reads one scan.', ['nodule'])        # one pass, no limits
    with pytest.warns(UserWarning, match='no limits for find_nodule'):                        # said once more when the agent is made
        agent = Agent(MockLLM(), [tool], see_image=False)
    result = agent.run(0.81, case_id='c-4')
    page = Page(result_card(result))
    assert page.words == ['Case c-4', 'Reported: nodule', "The model's word alone, no limits to check it: nodule.", 'nodule', 'No limits', '0.810',
                          'One pass: no interval', 'No limits: nothing checks the model on this finding.', 'The model: Probabilities: nodule 0.810.',
                          'Research software. Not a medical device, and not for a diagnosis.']
    assert not page.of('mgt-zone') and not page.of('mgt-band') and [d['style'] for d in page.of('mgt-dot')] == ['left: 81.0%']
    # a side that is closed is named as closed
    one = dict(result['findings'][0], limits=[None, 0.9], by='probability', validated=True)
    assert display.limits_note(one) == 'Validated limits: never absent without a doctor, present at or above 0.900.'


# ------------------------------------------------------------------ what the model wrote
def test_the_conversation_in_order_and_as_text():
    result = result_of(0.9)
    steps = conversation(result)
    assert [s['who'] for s in steps] == ['instructions', 'agent', 'model', 'tool', 'model', 'tool']
    assert steps[0]['text'].startswith('You coordinate the reading of medical images.') and steps[1]['text'] == 'Case c-1: one image. Examine it and hand in your decision.'
    assert steps[2] == dict(who='model', turn=1, does='ask', reasoning='I examine the case with find_lesion first.', text='', calls=[dict(name='find_lesion', arguments={'case_id': 'c-1'})],
                            raw='<|channel>thought\nI examine the case with find_lesion first.\n<channel|><|tool_call>call:find_lesion{case_id:<|"|>c-1<|"|>}<tool_call|><|tool_response>')
    assert steps[3] == dict(who='tool', name='find_lesion', answer=result['tool_answers']['find_lesion']) and steps[3]['answer']['findings'][0]['interval_95'] == [0.862, 0.938]
    assert (steps[4]['turn'], steps[4]['does'], steps[4]['reasoning'], steps[4]['calls'][0]['name']) == (2, 'decide', 'Every tool has answered. I decide.', 'submit_decision')
    assert steps[4]['calls'][0]['arguments']['reason'] == 'Probabilities: lesion 0.900.' and steps[4]['raw'] == result['raw'][1] != result['raw'][0]
    assert steps[5] == dict(who='tool', name='submit_decision', answer={'status': 'received'})


def test_the_image_is_not_in_the_conversation():
    tool = ClassifierTool(lambda image: [0.9], 'find_lesion', 'Reads one scan.', ['lesion'])
    tool.set_limits(absent_below=0.2, present_above=0.8)
    result = Agent(MockLLM(), [tool]).run(Image.new('L', (8, 8), 200), case_id='c-1')
    assert isinstance(result['messages'][1]['content'][0]['image'], Image.Image)            # the model was shown it ...
    steps = conversation(result)
    assert steps[1] == {'who': 'agent', 'text': '[the image of the case]\nCase c-1: one image. Examine it and hand in your decision.'}        # ... and the text says so, no more
    assert json.loads(json.dumps(steps)) == steps                                           # text and numbers all the way down


def test_the_card_of_the_conversation_says_all_of_it():
    card = conversation_card(conversation(result_of(0.9)))
    page = Page(card)
    assert page.balanced and {tag for tag, _ in page.elements} == {'style', 'div', 'details', 'summary'} | {'span'}
    names = [w for w in page.words if re.match(r'\d\. ', w)]                                 # what happens, in words for whoever does not know the package
    assert names == ['1. The model asks the classifier', '2. The classifier answers', '3. The model weighs both and decides']
    at = page.words.index
    assert at(names[0]) < at('Its reasoning') < at('The instructions') < at('What it was asked') < at('Word for word') < at(names[1])
    assert page.words[at('Its reasoning') + 1] == 'I examine the case with find_lesion first.'
    assert page.words[at('The instructions') + 1].startswith('You coordinate the reading of medical images.')
    assert page.words[at(names[1]) + 1] == 'lesion: probability 0.900, 95 % interval 0.862 to 0.938'                # the numbers of the tool, to be read at once ...
    assert '"interval_95": [\n    0.862,\n    0.938\n   ]' in page.words[at('The answer of find_lesion in full') + 1]        # ... and its answer, whole
    assert page.words[at(names[2]) + 1] == 'Certain enough. Probabilities: lesion 0.900.'
    assert '1. MedGemma asks the classifier' in Page(conversation_card(conversation(result_of(0.9)), called='MedGemma')).words
    raw = [page.words[i + 1] for i, w in enumerate(page.words) if w == 'Word for word']
    assert len(raw) == 2 and raw[0].startswith('<|channel>thought\nI examine') and raw[1].startswith('<|channel>thought\nEvery tool has answered.')
    assert '<div class="mgt-card" role="group" aria-label="How this came about" data-theme="dark">' in conversation_card([], theme='dark')
    assert '<div class="mgt-card" role="group" aria-label="How this came about">' in card
    with pytest.raises(ValueError, match="theme: 'auto', 'light' or 'dark'"):
        conversation_card([], theme='blue')


def test_a_turn_without_a_call_and_a_turn_without_anything():
    silent = ScriptedLLM([{'content': 'I am not sure what to do.', 'tool_calls': []}, {'content': '', 'tool_calls': []}])
    steps = conversation(Agent(silent, [lesion_tool()], see_image=False, max_turns=3).run(0.9, case_id='c-1'))
    assert [s['who'] for s in steps] == ['instructions', 'agent', 'model', 'agent', 'model', 'agent', 'model', 'agent']     # after each: the agent asks for a call
    assert [(s['text'], s['calls'], s['raw']) for s in steps if s['who'] == 'model'] == [('I am not sure what to do.', [], ''), ('', [], ''), ('hm', [], '')]
    words = Page(conversation_card(steps)).words
    assert words[words.index('1. The model writes') + 1] == 'I am not sure what to do.' and words[words.index('2. The model writes') + 1] == 'No text and no call.'
    assert 'Word for word' not in words and words.count('What it was asked') == 4           # no words of its own from this model; the question and three reminders


def test_reasoning_that_is_not_handed_back_still_stands_in_the_words_of_the_turn():
    result = Agent(MockLLM(), [lesion_tool()], see_image=False, hand_back_reasoning=False).run(0.9, case_id='c-1')
    turn = conversation(result)[2]
    assert turn['reasoning'] == '' and 'I examine the case with find_lesion first.' in turn['raw']


# ------------------------------------------------------------------ nothing a case carries can change the page
def test_names_and_the_models_words_are_written_as_text_never_as_markup():
    attack = '<script>alert(1)</script><img src=x onerror=alert(2)>'
    result = dict(case_id=attack, action='report', findings_present=['a<b>&c'], why=attack, model=dict(reason=attack),
                  findings=[dict(finding='a<b>&c', tool='t', probability=0.9, interval=None, level=None, verdict='present', limits=[0.1, 0.8],
                                 by='probability', validated=True)])
    for card in (result_card(result), result_card(result, title=attack, theme='dark')):
        page = Page(card)
        assert page.balanced and {tag for tag, _ in page.elements} == {'style', 'div', 'svg', 'circle', 'path', 'span', 'p'}
        assert 'a<b>&c' in page.words and 'The model: ' + attack in page.words          # read back as the text it is
        assert '<script' not in card and '<img' not in card and 'a&lt;b&gt;&amp;c' in card
        assert not any(name.startswith('on') or name in ('href', 'src') for _, attrs in page.elements for name in attrs)

    steps = [dict(who='instructions', text=attack), dict(who='agent', text=attack), dict(who='tool', name=attack, answer={attack: attack}),
             dict(who='model', turn=1, reasoning=attack, text=attack, calls=[dict(name=attack, arguments={'case_id': attack})], raw=attack)]
    card = conversation_card(steps)
    page = Page(card)
    assert page.balanced and {tag for tag, _ in page.elements} == {'style', 'div', 'span', 'details', 'summary'}
    assert page.words.count(attack) == 5 and 'The answer of %s in full' % attack in page.words       # read back as the text it is
    assert '<script' not in card and '<img' not in card and not any(name.startswith('on') or name in ('href', 'src') for _, attrs in page.elements for name in attrs)


def test_the_card_loads_nothing_from_anywhere():
    assert not re.search(r'https?:|//|url\(|@import|<link|<script|<iframe', result_card(result_of(0.94)))
    card = result_card(result_of(0.94), image=np.zeros((8, 8, 3), np.uint8))     # the picture is written into the card, not linked
    (picture,) = [attrs for tag, attrs in Page(card).elements if tag == 'img']
    assert picture['src'].startswith('data:image/png;base64,') and picture['alt'] == 'The image of the case'


def test_the_picture_of_the_case_is_a_small_copy_inside_the_card():
    assert '<img' not in result_card(result_of(0.94))
    wide = np.zeros((200, 300, 3), np.uint8)                                     # 300 wide, 200 high: 112 wide, 200 * 112 / 300 = 75 high
    wide[:, :150] = 255
    (picture,) = [attrs for tag, attrs in Page(result_card(result_of(0.94), image=wide)).elements if tag == 'img']
    small = Image.open(io.BytesIO(base64.b64decode(picture['src'].split(',', 1)[1])))
    assert small.size == (112, 75) and small.getpixel((10, 40)) == (255, 255, 255) and small.getpixel((100, 40)) == (0, 0, 0)


# ------------------------------------------------------------------ light and dark, and text one can read
def luminance(rgb):
    """relative luminance of WCAG 2: each channel made linear, then weighted"""
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (v / 255 for v in rgb)]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(colour, background):
    lighter, darker = sorted((luminance(colour), luminance(background)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


def colour(text, background=None):
    """'#rrggbb' or 'rgba(r, g, b, a)' -> (r, g, b) as seen on the background"""
    if text.startswith('#'):
        return tuple(int(text[i:i + 2], 16) for i in (1, 3, 5))
    r, g, b, a = (float(v) for v in re.fullmatch(r'rgba\((.*)\)', text).group(1).split(','))
    return tuple(a * c + (1 - a) * back for c, back in zip((r, g, b), background))


def test_the_contrast_formula_on_known_pairs():
    assert round(contrast((0, 0, 0), (255, 255, 255)), 6) == 21                  # black on white, the largest there is
    assert round(contrast(colour('#767676'), (255, 255, 255)), 2) == 4.54        # the well-known lightest grey that passes on white ...
    assert round(contrast(colour('#777777'), (255, 255, 255)), 2) == 4.48        # ... and the next one, which does not
    assert colour('rgba(0, 0, 0, 0.5)', (255, 255, 255)) == (127.5, 127.5, 127.5)


@pytest.mark.parametrize('theme', ['light', 'dark'])
def test_every_text_can_be_read(theme):
    colours = display.THEMES[theme]
    background = colour(colours['bg'])
    for name in ('label', 'label2'):                                             # text: 4.5 to 1 or more
        assert contrast(colour(colours[name], background), background) >= 4.5, (theme, name)
    for name in ('go', 'stop', 'accent'):                                        # signs and the marks on the scale: 3 to 1 or more
        assert contrast(colour(colours[name], background), background) >= 3, (theme, name)
    # every text colour of the card is one of those just measured, and no text is smaller than 11 px (at the usual 16 px per rem)
    assert set(re.findall(r'(?<![-\w])color: var\(--mgt-(\w+)\)', display.STYLE)) == {'label', 'label2', 'go', 'stop'}
    assert not re.search(r'(?<![-\w])color: (?!var\()', display.STYLE)
    assert min(float(size) for size in re.findall(r'font-size: ([\d.]+)rem', display.STYLE)) * 16 >= 11


def test_light_and_dark_follow_the_system_unless_one_is_asked_for():
    result = result_of(0.94)
    assert 'data-theme' not in Page(result_card(result)).of('mgt-card')[0]
    assert Page(result_card(result, theme='dark')).of('mgt-card')[0]['data-theme'] == 'dark'
    assert Page(result_card(result, theme='light')).of('mgt-card')[0]['data-theme'] == 'light'
    assert '@media (prefers-color-scheme: dark) { .mgt-card:not([data-theme="light"])' in display.STYLE and '--mgt-bg: #1c1c1e;' in display.STYLE
    with pytest.raises(ValueError, match='theme'):
        result_card(result, theme='blue')


# ------------------------------------------------------------------ in a notebook a card, in a terminal text
def notebook(monkeypatch, shell):
    """IPython replaced by a stand-in: `shell` is the kind of session that is running (None: none)"""
    shown = []
    main, part = types.ModuleType('IPython'), types.ModuleType('IPython.display')
    main.get_ipython = lambda: None if shell is None else type(shell, (), {})()
    part.HTML, part.display = (lambda text: ('HTML', text)), shown.append
    monkeypatch.setitem(sys.modules, 'IPython', main)
    monkeypatch.setitem(sys.modules, 'IPython.display', part)
    return shown


def test_show_draws_in_a_notebook_and_prints_elsewhere(monkeypatch, capsys):
    result = result_of(0.94)
    shown = notebook(monkeypatch, 'ZMQInteractiveShell')                         # Jupyter
    show(result, theme='dark')
    assert shown == [('HTML', result_card(result, theme='dark'))] and capsys.readouterr().out == ''
    shown = notebook(monkeypatch, 'Shell')                                       # Colab
    show(result)
    assert shown == [('HTML', result_card(result))]
    for shell in ('TerminalInteractiveShell', None):                             # IPython in a terminal; plain Python with IPython installed
        shown = notebook(monkeypatch, shell)
        show(result)
        assert shown == [] and capsys.readouterr().out == result_text(result) + '\n'
    monkeypatch.setitem(sys.modules, 'IPython', None)                            # IPython not installed
    show(result)
    assert capsys.readouterr().out == result_text(result) + '\n'


def test_show_does_not_stop_at_a_name_the_console_cannot_print(monkeypatch):
    # an output that takes ASCII only, as a redirected one on Windows may: the name is written in escaped form (ä is \xe4, 肺 is \u80ba)
    result = dict(result_of(0.94), case_id='Fall-ä', findings_present=['Läsion 肺'])
    monkeypatch.setitem(sys.modules, 'IPython', None)
    written = io.BytesIO()
    monkeypatch.setattr(sys, 'stdout', io.TextIOWrapper(written, encoding='ascii', write_through=True))
    show(result)
    assert written.getvalue().splitlines()[0] == b'Case Fall-\\xe4: Reported: L\\xe4sion \\u80ba'


def test_the_small_copy_of_an_image_of_16_bits_shows_what_is_on_it():
    from medgemma_tools.display import small_copy
    x = np.full((300, 200), 1000, dtype=np.uint16)
    x[:150] = 3000                                                           # the upper half brighter: PIL alone would show one white area
    copy = small_copy(Image.fromarray(x), 60)
    assert copy.size == (40, 60) and copy.mode == 'RGB' and copy.getpixel((20, 5)) == (255, 255, 255) and copy.getpixel((20, 55)) == (0, 0, 0)
    assert small_copy(Image.fromarray(np.full((9, 9), 7, dtype=np.uint16))).getpixel((4, 4)) == (0, 0, 0)       # one value everywhere: nothing to divide by
