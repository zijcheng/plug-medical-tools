"""The page for a phone: an image from its upload to its result card, read by the agent on this machine.

The 'network' is the brightness of the image, as tests/helpers.py makes it: with limits of 0.20 and 0.71 an image of
brightness 230 (0.902) is present, one of 128 (0.502) goes to a doctor, one of 10 (0.039) is absent. The model is the
stand-in that does as the tools say, unless a test says otherwise.
"""
import json
import socket
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from helpers import BRIGHT, DARK, MIDDLE, brightness_tool, png
from medgemma_tools import Agent, ClassifierTool, MockLLM
from medgemma_tools import phone as P
from medgemma_tools.llm import ScriptedLLM

KEY = 'key-of-the-tests'


def cases_of(tool=None, llm=None, **how):
    return P.Cases(Agent(llm or MockLLM(), [tool or brightness_tool()], **({'require_validated': True} if tool is not None and tool.limits is None else {})), KEY, **how)


# ------------------------------------------------------------------ a case from the upload to the card
def test_an_image_from_the_phone_to_its_result_card():
    cases = cases_of()
    home, found = cases.page()
    assert found and 'Put the image here' in home and 'type="file"' in home and 'One photograph of the skin.' in home and 'http-equiv="refresh"' not in home

    case_id = cases.put_image(png(BRIGHT))
    page, found = cases.page(case_id)
    assert found and 'Reading the image' in page and 'The model is at work on this image.' in page
    assert '<meta http-equiv="refresh" content="3">' in page and 'data:image/png;base64,' in page       # it asks again by itself, and shows what was sent
    assert cases.read_next(wait=0) is True and cases.read_next(wait=0) is False                         # read; nothing else waits

    page, found = cases.page(case_id)
    assert found and 'Reported: lesion' in page and 'Model and validated rule agree.' in page and 'mgt-track' in page
    assert 'http-equiv="refresh"' not in page and '<a class="mgt-next" href="/%s/">Read another image</a>' % KEY in page
    case = cases.cases[case_id]
    assert case['image'] is None                                             # the picture is dropped when it has been read ...
    assert 'messages' not in case['result'] and 'raw' not in case['result']  # ... and so is the conversation, which holds it
    assert (case['result']['case_id'], case['result']['action'], case['result']['findings'][0]['probability']) == (case_id, 'report', 0.902)


def test_what_the_model_wrote_stands_under_the_card():
    cases = cases_of()
    case_id = cases.put_image(png(BRIGHT))
    assert 'What the model wrote' not in cases.page(case_id)[0] and cases.cases[case_id]['said'] is None      # nothing yet
    cases.read_next(wait=0)
    case, page = cases.cases[case_id], cases.page(case_id)[0]
    assert [s['who'] for s in case['said']] == ['instructions', 'agent', 'model', 'tool', 'model', 'tool']
    assert case['said'][1]['text'] == '[the image of the case]\nCase %s: one photograph of the skin. Examine it and hand in your decision.' % case_id
    assert case['said'][3]['answer'] == case['result']['tool_answers']['classify_lesion'] and case['said'][3]['answer']['findings'][0]['probability'] == 0.902
    assert json.loads(json.dumps(case['said'])) == case['said']             # text and numbers: the picture is not in it
    assert page.index('Reported: lesion') < page.index('What the model wrote') < page.index('Read another image')
    for words in ('The model, turn 1', 'I examine the case with classify_lesion first.', 'Calls classify_lesion', 'classify_lesion answered', '&quot;probability&quot;: 0.902',
                  'The model, turn 2', 'Calls submit_decision', '&quot;reason&quot;: &quot;Probabilities: lesion 0.902.&quot;', 'Word for word',
                  '&lt;|channel&gt;thought\nEvery tool has answered. I decide.', 'The instructions to the model'):
        assert words in page, words
    assert page.count('data:image/png;base64,') == 1                        # the small copy on the result card, and no other picture


def test_the_words_of_the_model_cannot_change_the_page():
    attack = '<script>alert(1)</script>'
    rude = ScriptedLLM([{'content': attack, 'reasoning': attack, 'raw': attack, 'tool_calls': [{'name': 'classify_lesion', 'arguments': {'case_id': attack}}]}])
    cases = cases_of(llm=rude)
    case_id = cases.put_image(png(BRIGHT))
    cases.read_next(wait=0)
    page = cases.page(case_id)[0]
    assert 'Referred to a doctor' in page and 'The model, turn 1' in page and page.count('&lt;script&gt;alert(1)&lt;/script&gt;') == 4 and attack not in page


def test_the_outcomes_are_the_agents():
    cases = cases_of()
    ids = [cases.put_image(png(b)) for b in (DARK, MIDDLE, BRIGHT)]
    while cases.read_next(wait=0):
        pass
    assert [cases.cases[i]['result']['action'] for i in ids] == ['report', 'refer', 'report']
    assert [cases.cases[i]['result']['why'] for i in ids] == ['model and validated rule agree', 'the model refers', 'model and validated rule agree']
    assert 'Reported: nothing found' in cases.page(ids[0])[0] and 'Referred to a doctor' in cases.page(ids[1])[0]


def test_the_guard_stops_a_reckless_model_here_too():
    reckless = MockLLM(decide=lambda answers: dict(action='final_diagnosis', findings_present=['lesion'], findings_absent=[], reason='It is there.'))
    cases = cases_of(llm=reckless)
    middle, dark = cases.put_image(png(MIDDLE)), cases.put_image(png(DARK))
    while cases.read_next(wait=0):
        pass
    assert (cases.cases[middle]['result']['action'], cases.cases[middle]['result']['why']) == ('refer', 'outside the validated limits')
    assert (cases.cases[dark]['result']['action'], cases.cases[dark]['result']['why']) == ('refer', 'model and tool disagree')


def test_images_are_read_in_the_order_they_came():
    now = [0.0]
    cases = cases_of(clock=lambda: now[0])
    ids = []
    for brightness in (BRIGHT, DARK, MIDDLE):
        ids.append(cases.put_image(png(brightness)))
        now[0] += 1
    assert 'The model is at work on this image.' in cases.page(ids[0])[0]
    assert '1 image before this one.' in cases.page(ids[1])[0] and '2 images before this one.' in cases.page(ids[2])[0]
    cases.read_next(wait=0)
    assert cases.cases[ids[0]]['result'] is not None and cases.cases[ids[1]]['result'] is None
    assert 'The model is at work on this image.' in cases.page(ids[1])[0] and '1 image before this one.' in cases.page(ids[2])[0]


def test_a_case_the_agent_fails_on_says_so_and_the_next_one_is_read():
    def predict(image):
        if image.size != (8, 8):
            raise RuntimeError('expected 8 by 8 pixels, <b>not</b> %d by %d' % image.size)
        return [0.9]
    tool = ClassifierTool(predict, 'classify_lesion', 'd', ['lesion'])
    cases = cases_of(tool)
    wrong, right = cases.put_image(png(BRIGHT, size=(4, 4))), cases.put_image(png(BRIGHT))
    assert cases.read_next(wait=0) and cases.read_next(wait=0)
    page, found = cases.page(wrong)
    assert found and 'The image could not be read' in page and 'RuntimeError: expected 8 by 8 pixels, &lt;b&gt;not&lt;/b&gt; 4 by 4' in page and '<b>not' not in page
    assert 'http-equiv="refresh"' not in page and cases.cases[wrong]['image'] is None and cases.cases[wrong]['said'] is None
    assert 'What the model wrote' not in page
    assert cases.cases[right]['result']['why'] == 'no validated limits'      # read, and referred: this tool has no limits


def test_what_is_no_image_is_refused_and_nothing_waits():
    cases = cases_of()
    for wrong in (b'', b'not an image', png(BRIGHT)[:40]):
        with pytest.raises(ValueError, match='no image the server can open'):
            cases.put_image(wrong)
    assert cases.cases == {} and cases.read_next(wait=0) is False


def test_cases_are_forgotten_also_while_they_wait():
    now = [0.0]
    cases = cases_of(keep=600, max_cases=2, clock=lambda: now[0])
    old = cases.put_image(png(BRIGHT))
    now[0] = 601.0
    page, found = cases.page(old)
    assert not found and 'No such case' in page and 'A case is kept for 10 minutes.' in page and old not in cases.cases
    assert cases.read_next(wait=0) is True                                   # it was waiting; there is nothing left of it to read
    ids = [cases.put_image(png(BRIGHT)) for _ in range(3)]
    assert list(cases.cases) == ids[1:] and len(set(ids)) == 3 and all(len(i) == 20 for i in ids)
    assert '<script' not in cases.page('<script>')[0]


def test_what_this_page_cannot_offer():
    agent = Agent(MockLLM(), [ClassifierTool(lambda ecg: [0.5], 'read_ecg', 'd', ['AF'], input='ecg')], require_validated=True)
    with pytest.raises(ValueError, match='read another field of the case: read_ecg'):
        P.Cases(agent, KEY)
    for wrong in ('', 'short', 'with a space'):
        with pytest.raises(ValueError, match='8 or more'):
            P.Cases(Agent(MockLLM(), [brightness_tool()]), wrong)


# ------------------------------------------------------------------ over HTTP
def http(method, address, data=None, headers=None):
    try:
        with urllib.request.urlopen(urllib.request.Request(address, data, headers or {}, method=method), timeout=30) as answer:
            return answer.status, answer.read().decode('utf-8'), {k.lower(): v for k, v in answer.headers.items()}
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode('utf-8'), {k.lower(): v for k, v in error.headers.items()}


def test_served_to_a_phone(monkeypatch):
    """The whole road: the page on a port of this machine, the phone's side as plain requests."""
    httpd, cases, address = P.server(Agent(MockLLM(), [brightness_tool()]), host='127.0.0.1', port=0, key=KEY)
    stop = threading.Event()
    threads = [threading.Thread(target=httpd.serve_forever, daemon=True), threading.Thread(target=cases.read_all, args=(stop,), daemon=True)]
    for thread in threads:
        thread.start()
    try:
        base = 'http://127.0.0.1:%d' % httpd.server_address[1]
        assert address == '%s/%s/' % (base, KEY)
        status, text, headers = http('GET', address)
        assert status == 200 and 'Put the image here' in text and headers['content-type'] == 'text/html; charset=utf-8'
        assert headers['cache-control'] == 'no-store' and "default-src 'none'" in headers['content-security-policy'] and 'Python' not in headers['server']
        assert http('GET', address.rstrip('/'))[0] == 200                    # with or without the last stroke

        assert http('PUT', address, b'not an image')[:2] == (400, 'This is no image the server can open. PNG and JPEG are safe choices.')
        with monkeypatch.context() as smaller:
            smaller.setattr(P, 'MAX_BYTES', 50)
            assert http('PUT', address, png(DARK))[:2] == (413, 'The image is larger than 0 MB.')
        status, text, headers = http('PUT', address, png(DARK))              # the phone sends the image and is told where its case is
        assert status == 201 and headers['location'].startswith('/%s/case/' % KEY)
        case_id = headers['location'].rsplit('/', 1)[1]
        for _ in range(500):
            status, text, _ = http('GET', base + headers['location'])
            if 'Reading the image' not in text:
                break
            threading.Event().wait(0.02)
        assert status == 200 and 'Reported: nothing found' in text and 'Absent' in text

        # without the key there is nothing: no page, no case, and no image is taken in
        other = 'key-of-another-x'
        assert len(other) == len(KEY)
        for path in ('/', '/%s/' % other, '/%s/case/%s' % (other, case_id), '/case/%s' % case_id, '/%s/elsewhere' % KEY):
            assert http('GET', base + path)[0] == 404, path
        for path in ('/', '/%s/' % other, '/%s/case/%s' % (KEY, case_id)):
            assert http('PUT', base + path, png(BRIGHT))[0] == 404, path
        assert http('GET', '%s/%s/case/%s' % (base, KEY, '0' * 20))[0] == 404 and len(cases.cases) == 1
    finally:
        stop.set()
        httpd.shutdown()
        httpd.server_close()


def test_the_address_a_phone_is_given():
    socket.inet_aton(P.lan_address())                                        # an address in numbers, whatever network this machine is in
    agent = Agent(MockLLM(), [brightness_tool()])
    keys = []
    for _ in range(2):
        httpd, cases, address = P.server(agent, host='127.0.0.1', port=0)
        httpd.server_close()
        assert address == 'http://127.0.0.1:%d/%s/' % (httpd.server_address[1], cases.key)
        keys.append(cases.key)
    assert keys[0] != keys[1] and all(len(k) == 10 and set(k) <= set(P.LETTERS) for k in keys)      # a new key at every start, short enough to type
    assert not set('0o1li') & set(P.LETTERS)
    httpd, cases, address = P.server(agent, port=0, key=KEY)                 # every network of this machine: the phone is told the address in its own
    httpd.server_close()
    assert address == 'http://%s:%d/%s/' % (P.lan_address(), httpd.server_address[1], KEY)


def test_the_command_line_serves_the_page(tmp_path, monkeypatch, capsys):
    from medgemma_tools.cli import main
    module = 'brightness_' + tmp_path.name.replace('-', '_')
    (tmp_path / (module + '.py')).write_text('import numpy as np\n\n\ndef load():\n    return lambda image: [np.asarray(image).mean() / 255]\n', encoding='utf-8')
    (tmp_path / 'card.yaml').write_text('name: classify_lesion\ndescription: Reads one photograph.\nlabels: [lesion]\nloader: %s:load\n' % module, encoding='utf-8')
    served = []

    def serve_forever(self):
        served.append(self.server_address)
        raise KeyboardInterrupt                                              # Ctrl-C at once
    monkeypatch.setattr(ThreadingHTTPServer, 'serve_forever', serve_forever)
    main(['phone', '--tool', str(tmp_path / 'card.yaml'), '--llm', 'mock', '--require-validated', '--host', '127.0.0.1', '--port', '0', '--key', KEY])
    out = capsys.readouterr().out
    assert 'Tools: classify_lesion' in out and 'Open this on this machine.' in out and '\n  http://127.0.0.1:%d/%s/\n' % (served[0][1], KEY) in out
    main(['phone', '--tool', str(tmp_path / 'card.yaml'), '--llm', 'mock', '--require-validated', '--port', '0'])
    out = capsys.readouterr().out
    assert served[1][0] == '0.0.0.0' and 'Open this on a phone in the same network as this machine.' in out
    assert '\n  http://%s:%d/' % (P.lan_address(), served[1][1]) in out
