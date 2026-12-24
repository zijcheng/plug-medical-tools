"""The page for a phone: an image from its upload to its result card, read by the agent on this machine.

The 'network' is the brightness of the image, as tests/helpers.py makes it: with limits of 0.20 and 0.71 an image of
brightness 230 (0.902) is present, one of 128 (0.502) goes to a doctor, one of 10 (0.039) is absent. The model is the
stand-in that does as the tools say, unless a test says otherwise.
"""
import inspect
import io
import json
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest
from PIL import Image

from helpers import BRIGHT, DARK, MIDDLE, brightness_tool, png, soon
from medgemma_tools import Agent, ClassifierTool, MockLLM, offline
from medgemma_tools import phone as P
from medgemma_tools.llm import OpenAIServer, ScriptedLLM
from medgemma_tools.pages import AGAIN, PICK, PRESS, open_image
from medgemma_tools.tunnel import Tunnel
from test_tunnel import ADDRESS, NAMED, REGISTERED, STAY, stand_in

KEY = 'key-of-the-tests'                                                     # 16 characters: long enough for online too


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
    assert '<noscript><meta http-equiv="refresh" content="3"></noscript>' in page and 'setTimeout(go, 3 * 1000)' in page      # it asks again by itself ...
    assert 'data:image/png;base64,' in page                                                             # ... and shows what was sent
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
    assert 'How this came about' not in cases.page(case_id)[0] and cases.cases[case_id]['said'] is None      # nothing yet
    cases.read_next(wait=0)
    case, page = cases.cases[case_id], cases.page(case_id)[0]
    assert [s['who'] for s in case['said']] == ['instructions', 'agent', 'model', 'tool', 'model', 'tool']
    assert case['said'][1]['text'] == '[the image of the case]\nCase %s: one photograph of the skin. Examine it and hand in your decision.' % case_id
    assert case['said'][3]['answer'] == case['result']['tool_answers']['classify_lesion'] and case['said'][3]['answer']['findings'][0]['probability'] == 0.902
    assert json.loads(json.dumps(case['said'])) == case['said']             # text and numbers: the picture is not in it
    assert page.index('Reported: lesion') < page.index('How this came about') < page.index('Read another image')
    for words in ('1. The stand-in for MedGemma asks the classifier', 'I examine the case with classify_lesion first.', '2. The classifier answers', 'lesion: probability 0.902, 95 % interval',
                  '&quot;probability&quot;: 0.902', '3. The stand-in for MedGemma weighs both and decides', 'Certain enough. Probabilities: lesion 0.902.', 'Word for word',
                  '&lt;|channel&gt;thought\nEvery tool has answered. I decide.', 'The instructions'):
        assert words in page, words
    assert page.count('data:image/png;base64,') == 1                        # the small copy on the result card, and no other picture


def test_the_page_shows_what_has_been_said_while_the_model_is_at_work():
    here, go, now = threading.Event(), threading.Event(), [0.0]

    class Slow(MockLLM):
        def __call__(self, messages, tools):
            if len(messages) > 2:                                            # its second turn: the tool has answered, the decision is still to come
                here.set()
                go.wait(60)
            return MockLLM.__call__(self, messages, tools)
    cases = cases_of(llm=Slow(), clock=lambda: now[0])
    case_id = cases.put_image(png(BRIGHT))
    now[0] = 30.0                                                            # it waited half a minute before the model got to it
    reader = threading.Thread(target=cases.read_next, kwargs=dict(wait=0), daemon=True)
    reader.start()
    assert here.wait(60)
    now[0] = 72.0
    page = cases.page(case_id)[0]
    go.set()
    assert 'Reading the image' in page and 'The model is at work on this image. 42 s so far.' in page and 'http-equiv="refresh"' in page and 'Reported' not in page
    assert '1. The stand-in' in page and '2. The classifier answers' in page and '&quot;probability&quot;: 0.902' in page and 'weighs both' not in page
    reader.join(60)
    page = cases.page(case_id)[0]
    assert 'Reported: lesion' in page and page.count('asks the classifier') == 1 and '3. The stand-in for MedGemma weighs both and decides' in page and 'http-equiv="refresh"' not in page


def test_the_words_of_the_model_cannot_change_the_page():
    attack = '<script>alert(1)</script>'
    rude = ScriptedLLM([{'content': attack, 'reasoning': attack, 'raw': attack, 'tool_calls': [{'name': 'classify_lesion', 'arguments': {'case_id': attack}}]}])
    cases = cases_of(llm=rude)
    case_id = cases.put_image(png(BRIGHT))
    cases.read_next(wait=0)
    page = cases.page(case_id)[0]
    assert 'Referred to a doctor' in page and '1. The model asks the classifier' in page and page.count('&lt;script&gt;alert(1)&lt;/script&gt;') == 3 and attack not in page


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
    assert 's so far.' not in ''.join(cases.page(i)[0] for i in ids)         # nobody has begun yet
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


def test_a_report_is_kept_for_its_hour_however_long_the_reading_took():
    now = [0.0]

    class Slow(MockLLM):
        def __call__(self, messages, tools):
            now[0] += 500.0                                                  # two turns: together longer than a case is kept
            return MockLLM.__call__(self, messages, tools)
    cases = cases_of(llm=Slow(), keep=600, clock=lambda: now[0])
    first, second = cases.put_image(png(BRIGHT)), cases.put_image(png(BRIGHT))
    assert cases.unread() == 2 and cases.read_next(wait=0) and now[0] == 1000.0 and cases.unread() == 1
    assert 'Reported: lesion' in cases.page(first)[0] and 'The model is at work on this image.' in cases.page(second)[0]      # the second has waited all the while
    now[0] = 1600.0
    assert cases.page(first)[1]                                              # counted from the report
    now[0] = 1600.1
    page, found = cases.page(first)
    assert not found and 'No such case' in page and 'A case is kept for 10 minutes.' in page
    assert cases.read_next(wait=0) and 'Reported: lesion' in cases.page(second)[0] and cases.unread() == 0


def test_online_cases_are_forgotten_also_while_they_wait():
    now = [0.0]
    cases = cases_of(through='Cloudflare', keep=600, max_cases=2, clock=lambda: now[0])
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


def test_served_to_a_phone(monkeypatch, capsys):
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
            assert http('PUT', address, png(DARK))[:2] == (413, 'The image is larger than 20 MB.')
        status, text, headers = http('PUT', address, png(DARK))              # the phone sends the image and is told where its case is
        assert status == 201 and headers['location'].startswith('/%s/case/' % KEY)
        case_id = headers['location'].rsplit('/', 1)[1]
        soon(lambda: 'Reading the image' not in http('GET', base + headers['location'])[1])
        status, text, _ = http('GET', base + headers['location'])
        assert status == 200 and 'Reported: nothing found' in text and 'Absent' in text

        # without the key there is nothing: no page, no case, and no image is taken in
        other = 'key-of-another-x'
        assert len(other) == len(KEY)
        for path in ('/', '/%s/' % other, '/%s/case/%s' % (other, case_id), '/case/%s' % case_id, '/%s/elsewhere' % KEY):
            assert http('GET', base + path)[0] == 404, path
        for path in ('/', '/%s/' % other, '/%s/case/%s' % (KEY, case_id)):
            assert http('PUT', base + path, png(BRIGHT))[0] == 404, path
        assert http('GET', '%s/%s/case/%s' % (base, KEY, '0' * 20))[0] == 404 and len(cases.cases) == 1
        assert KEY not in ''.join(capsys.readouterr())                       # no line per request: in a log it would open every result to whoever reads it
    finally:
        stop.set()
        httpd.shutdown()
        httpd.server_close()


@pytest.mark.parametrize('through', [None, 'Cloudflare'])
def test_an_image_is_forgotten_on_time_though_nobody_opens_the_page_again(through):
    now = [0.0]
    httpd, cases, _ = P.server(Agent(MockLLM(), [brightness_tool()]), host='127.0.0.1', port=0, key=KEY, through=through, keep=600, clock=lambda: now[0])
    beats, tidy = [], httpd.service_actions
    httpd.service_actions = lambda: tidy() or beats.append(now[0])              # counts how often the server's own beat has come by
    thread = threading.Thread(target=httpd.serve_forever, kwargs=dict(poll_interval=0.01), daemon=True)
    thread.start()

    def beat():
        since = len(beats)
        return soon(lambda: len(beats) >= since + 2)                         # one that began after this call
    try:
        read, waiting = cases.put_image(png(BRIGHT)), cases.put_image(png(BRIGHT))
        assert cases.read_next(wait=0) and cases.cases[read]['thumb'] is not None and cases.cases[waiting]['image'] is not None
        now[0] = 600.0
        assert beat() and list(cases.cases) == [read, waiting]               # an hour, here ten minutes, is what the page promises: not less
        now[0] = 600.1
        assert beat() and list(cases.cases) == ([] if through else [waiting])        # no request came. Near by, what has not been read yet waits on
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_a_page_opens_without_asking_the_network_for_a_name(tmp_path, monkeypatch):
    """as Python's own server does. Where the network does not answer, a Mac waits 35 seconds"""
    monkeypatch.setattr(socket, 'getfqdn', lambda *address: pytest.fail('it asked'))
    httpd, _, address = P.server(Agent(MockLLM(), [brightness_tool()]), host='127.0.0.1', port=0, key=KEY)
    assert address == 'http://127.0.0.1:%d/%s/' % (httpd.server_port, KEY)
    httpd.server_close()
    (tmp_path / 'config.json').write_text('{}', encoding='utf-8')
    offline.server(tmp_path, port=0).server_close()                          # the page without a server behind it, shown on this machine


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


# ------------------------------------------------------------------ online
def test_the_page_says_which_way_an_image_goes():
    here, there = OpenAIServer('http://127.0.0.1:8080/v1', 'm'), OpenAIServer('https://gpu.example.org/v1', 'm')
    say = lambda through=None, llm=None, **how: P.Cases(Agent(llm or MockLLM(), [brightness_tool()], **how), KEY, through).page()[0]  # noqa: E731
    near, far = say(), say('Cloudflare')
    assert 'It is read on the machine this page comes from.' in near and 'internet' not in near and 'Send only an image' not in near
    assert 'It goes over the internet, through Cloudflare, which can see it, to the machine that reads it, and is forgotten there within 60 minutes.' in far
    assert 'Send only an image you may send this way, without a name on it.' in far and 'read on the machine this page comes from' not in far
    # a language model on another machine is shown the image: the page says that too, near by or online, unless the agent keeps the image from it
    assert say(llm=here) == near
    for page in (say(llm=there), say('Cloudflare', there)):
        assert 'The language model that looks at it runs at gpu.example.org.' in page and 'Send only an image' in page
    assert say(llm=there, see_image=False) == near


def test_online_the_lock_is_a_long_one_and_only_the_tunnel_is_listened_to():
    agent = Agent(MockLLM(), [brightness_tool()])
    with pytest.raises(ValueError, match='16 or more'):
        P.server(agent, port=0, key='fifteen-letters', through='Cloudflare')
    httpd, cases, address = P.server(agent, port=0, through='Cloudflare')
    httpd.server_close()
    assert len(cases.key) == 24 and httpd.server_address[0] == '127.0.0.1' and address == 'http://127.0.0.1:%d/%s/' % (httpd.server_address[1], cases.key)


def test_an_address_of_ones_own(monkeypatch, capsys):
    agent = Agent(MockLLM(), [brightness_tool()])
    monkeypatch.setattr(ThreadingHTTPServer, 'serve_forever', lambda self: (_ for _ in ()).throw(KeyboardInterrupt))
    P.serve(agent, port=0, key=KEY, public_url='https://eyes.example.org/')
    out = capsys.readouterr().out
    assert re.search(r'Your tunnel or host has to lead from there to this page at http://127\.0\.0\.1:[1-9][0-9]*\n', out)
    assert 'Open this anywhere.' in out and '\n  https://eyes.example.org/%s/\n' % KEY in out and 'Images come through eyes.example.org, are read here' in out
    with pytest.raises(ValueError, match='over https'):
        P.serve(agent, port=0, key=KEY, public_url='http://eyes.example.org')
    with pytest.raises(ValueError, match='one of the two'):
        P.serve(agent, port=0, key=KEY, public_url='https://eyes.example.org', online=True)


def test_online_from_the_tunnel_to_the_card_and_the_end_of_both(tmp_path, monkeypatch, capsys):
    """The page is served behind a stand-in tunnel; a phone's requests come to the address the tunnel leads to. Then the tunnel breaks."""
    program, noted = stand_in(tmp_path, NAMED, REGISTERED, STAY)
    opened = []
    monkeypatch.setattr(P, 'Tunnel', lambda target: opened.append(Tunnel(target, program=program)) or opened[-1])
    page = threading.Thread(target=P.serve, args=(Agent(MockLLM(), [brightness_tool()]),), kwargs=dict(port=0, key=KEY, online=True), daemon=True)
    page.start()
    assert soon(lambda: opened and opened[0].connected)
    base = noted()['arguments'][-1]                                          # where the tunnel leads to: this machine alone
    assert base.startswith('http://127.0.0.1:')
    status, _, headers = http('PUT', '%s/%s/' % (base, KEY), png(BRIGHT))
    assert status == 201
    soon(lambda: 'Reading the image' not in http('GET', base + headers['location'])[1])
    text = http('GET', base + headers['location'])[1]
    assert 'Reported: lesion' in text and 'How this came about' in text
    opened[0].process.kill()                                                 # the tunnel breaks: nobody can reach the page any more, so it ends and says so
    page.join(60)
    out = capsys.readouterr().out
    assert not page.is_alive() and '\n  %s/%s/\n' % (ADDRESS, KEY) in out and 'Images come through Cloudflare, are read here' in out
    assert 'The tunnel has closed, and with it the address.' in out


def test_the_end_of_the_page_is_the_end_of_the_tunnel(tmp_path, monkeypatch, capsys):
    program, _ = stand_in(tmp_path, NAMED, REGISTERED, STAY)
    opened = []
    monkeypatch.setattr(P, 'Tunnel', lambda target: opened.append(Tunnel(target, program=program)) or opened[-1])
    monkeypatch.setattr(ThreadingHTTPServer, 'serve_forever', lambda self: (_ for _ in ()).throw(KeyboardInterrupt))
    P.serve(Agent(MockLLM(), [brightness_tool()]), online=True)
    assert not opened[0].target.endswith(':8000')                                                                 # any free port: another program may have that one
    assert opened[0].process.poll() is not None and 'The tunnel has closed' not in capsys.readouterr().out        # closed by the page: that is no news


def test_the_address_as_a_code_for_the_camera(monkeypatch, capsys):
    np, cv2 = pytest.importorskip('numpy'), pytest.importorskip('cv2')
    pytest.importorskip('qrcode')

    def read(text):
        """the letters of the terminal as a picture, read by OpenCV as a camera would"""
        rows, begin, end = [], '\x1b[30;107m', '\x1b[0m'                       # black on white, whatever the colours of the terminal are
        for line in [line for line in text.split('\n') if line.startswith(begin)]:
            letters = line[len(begin):-len(end)]
            rows += [[c in '▀█' for c in letters], [c in '▄█' for c in letters]]
        for size in (4, 6, 8):                                               # OpenCV misses a good code at one size now and then, and reads it at another
            dark = np.kron(np.array(rows), np.ones((size, size))) > 0
            found = cv2.QRCodeDetector().detectAndDecode(np.where(dark, 0, 255).astype(np.uint8))[0]
            if found:
                break
        return found

    agent = Agent(MockLLM(), [brightness_tool()])
    monkeypatch.setattr(ThreadingHTTPServer, 'serve_forever', lambda self: (_ for _ in ()).throw(KeyboardInterrupt))
    how = dict(port=0, key=KEY, host='127.0.0.1', public_url='https://five-made-up-words-here.trycloudflare.com')
    P.serve(agent, **how)
    assert '\x1b' not in capsys.readouterr().out                             # into a file: no code
    monkeypatch.setattr(sys.stdout, 'isatty', lambda: True)
    P.serve(agent, **how)
    assert read(capsys.readouterr().out) == 'https://five-made-up-words-here.trycloudflare.com/%s/' % KEY
    P.serve(agent, port=0, key=KEY)                                          # in the network of this machine too ...
    out = capsys.readouterr().out
    assert '\n  %s\n' % read(out) in out
    P.serve(agent, port=0, key=KEY, host='127.0.0.1')                        # ... but not where no phone comes
    assert '\x1b' not in capsys.readouterr().out
    monkeypatch.setitem(sys.modules, 'qrcode', None)                         # not installed: the address alone
    P.serve(agent, **how)
    out = capsys.readouterr().out
    assert '\x1b' not in out and 'https://five-made-up-words-here.trycloudflare.com/%s/' % KEY in out


def test_a_port_that_is_taken_is_said_in_words(monkeypatch):
    from medgemma_tools import cli
    monkeypatch.setattr(cli, 'make_agent', lambda a: pytest.fail('the model was loaded first'))
    with socket.socket() as other:
        other.bind(('127.0.0.1', 0))
        other.listen()
        port = other.getsockname()[1]
        with pytest.raises(SystemExit, match='Port %d is taken by another program on this machine. Another one: --port %d' % (port, port + 1)):
            cli.main(['phone', '--tool', 'card.yaml', '--host', '127.0.0.1', '--port', str(port)])
    with pytest.raises(OSError):                                             # another fault of the address keeps its trace
        cli.main(['phone', '--tool', 'card.yaml', '--host', '203.0.113.7', '--port', '0'])


def test_only_a_missing_tunnel_is_said_without_a_trace(monkeypatch):
    from medgemma_tools import cli

    def broken(a, report=False):
        raise RuntimeError('size mismatch for head.weight')
    monkeypatch.setattr(cli, 'make_agent', broken)
    with pytest.raises(RuntimeError, match='size mismatch'):                 # not a SystemExit: where it came from is worth knowing
        cli.main(['phone', '--tool', 'card.yaml'])


@pytest.mark.filterwarnings('ignore:no limits for')
def test_what_the_command_line_is_told_reaches_the_page_and_its_agent(tmp_path, monkeypatch, capsys):
    from medgemma_tools import cli
    module = 'brightness_' + tmp_path.name.replace('-', '_')
    (tmp_path / (module + '.py')).write_text('import numpy as np\n\n\ndef load():\n    return lambda image: [np.asarray(image).mean() / 255]\n', encoding='utf-8')
    (tmp_path / 'card.yaml').write_text('name: classify_lesion\ndescription: Reads one photograph.\nlabels: [lesion]\nloader: %s:load\n' % module, encoding='utf-8')
    served, make = [], cli.make_agent
    monkeypatch.setattr(cli, 'make_agent', lambda a, report=False: served.append(make(a, report)) or served[-1])
    monkeypatch.setattr(ThreadingHTTPServer, 'serve_forever', lambda self: served.append(self.server_address) or (_ for _ in ()).throw(KeyboardInterrupt))
    for how in ([], ['--public-url', 'https://eyes.example.org', '--second-try', '--require-validated', '--blind']):
        cli.main(['phone', '--tool', str(tmp_path / 'card.yaml'), '--llm', 'mock', '--port', '0'] + how)
    out = capsys.readouterr().out
    assert [(a.second_try, a.require_validated, a.see_image) for a in served[::2]] == [(False, False, True), (True, True, False)]
    assert [address[0] for address in served[1::2]] == ['0.0.0.0', '127.0.0.1'] and 'https://eyes.example.org/' in out          # behind an address of one's own: the tunnel alone


def test_near_by_and_online_at_once_the_tunnel_does_not_lead_to_another_program(monkeypatch):
    ways = (dict(online=True), dict(public_url='https://eyes.example.org'))
    with socket.socket() as other:                                           # a notebook, say, that listens to this machine alone
        other.bind(('127.0.0.1', 0))
        other.listen()
        port = other.getsockname()[1]
        for how in ways:
            with pytest.raises(OSError):
                P.check(host='0.0.0.0', port=port, **how)
        # Linux refuses a page that listens everywhere while another program has the port on one address: there the lines above pass
        # whether 127.0.0.1 is asked or not. So the same again with a stand-in for a system that lets the page start: only 127.0.0.1 is taken
        asked = []

        class Server:
            def __init__(self, address, handler):
                asked.append(address)
                if address[0] == '127.0.0.1':
                    raise OSError('this address is taken')

            def server_close(self):
                pass
        monkeypatch.setattr(P, 'Server', Server)
        for how in ways:
            with pytest.raises(OSError):
                P.check(host='0.0.0.0', port=port, **how)
    assert asked == [('0.0.0.0', port), ('127.0.0.1', port)] * 2


def test_online_without_the_program_is_said_before_the_model_is_loaded(monkeypatch):
    from medgemma_tools import cli, tunnel
    monkeypatch.setattr(tunnel.shutil, 'which', lambda program: None)
    monkeypatch.setattr(cli, 'make_agent', lambda a: pytest.fail('the model was loaded first'))
    with pytest.raises(SystemExit, match='brew install cloudflared'):
        cli.main(['phone', '--tool', 'card.yaml', '--online'])


@pytest.mark.parametrize('how, said', [(['--key', 'abc'], '8 or more'), (['--key', 'fifteen-letters', '--public-url', 'https://eyes.example.org'], '16 or more'),
                                       (['--public-url', 'eyes.example.org'], 'over https'), (['--public-url', 'https://example.org/eyes/'], 'without a path')])
def test_a_wrong_address_is_said_before_the_model_is_loaded(monkeypatch, how, said):
    from medgemma_tools import cli
    monkeypatch.setattr(cli, 'make_agent', lambda a: pytest.fail('the model was loaded first'))
    with pytest.raises(SystemExit, match=said):
        cli.main(['phone', '--tool', 'card.yaml', '--port', '0'] + how)


# ------------------------------------------------------------------ what is sent
def test_an_image_waits_as_it_was_sent_and_is_opened_when_its_turn_comes():
    cases = P.Cases(Agent(MockLLM(), [brightness_tool()]), KEY)
    sent = png(BRIGHT)
    case_id = cases.put_image(sent)
    assert cases.cases[case_id]['image'] is sent                             # unfolded, a hundred photographs of a phone would fill the memory of the machine
    assert cases.read_next() and cases.cases[case_id]['result']['findings_present'] == ['lesion'] and cases.cases[case_id]['image'] is None


def test_images_that_arrive_together_are_unfolded_one_after_the_other(monkeypatch):
    at_work, most = [], []

    def slow(data):                                                          # 35 KB can unfold to 47 MB: eight of them at once took 650
        at_work.append(data)
        most.append(len(at_work))
        time.sleep(0.02)
        at_work.pop()
        return Image.new('RGB', (8, 8))
    monkeypatch.setattr(P, 'open_image', slow)
    cases = cases_of()
    senders = [threading.Thread(target=cases.put_image, args=(b'an image',)) for _ in range(6)]
    for step in (threading.Thread.start, threading.Thread.join):
        for sender in senders:
            step(sender)
    assert len(cases.cases) == 6 and most == [1] * 6


def test_the_hour_goes_on_while_the_machine_sleeps():
    # time.monotonic stands still on a Mac whose lid is closed: what was sent in the evening would still be there in the morning
    assert inspect.signature(P.Cases).parameters['clock'].default is time.time


def test_an_image_the_model_cannot_be_shown_is_refused_at_once():
    np = pytest.importorskip('numpy')
    buffer = io.BytesIO()
    Image.fromarray(np.full((8, 8), 2600, dtype=np.uint16)).save(buffer, 'PNG')          # 16 bits a pixel: shown to the model, it would be all white
    with pytest.raises(ValueError, match='16 bits a pixel'):
        P.Cases(Agent(MockLLM(), [brightness_tool()]), KEY).put_image(buffer.getvalue())
    cases = P.Cases(Agent(MockLLM(), [brightness_tool()], see_image=False), KEY)          # a tool that reads it itself still gets it
    assert cases.put_image(buffer.getvalue()) in cases.cases


def test_no_other_program_is_started_on_what_a_stranger_sent(monkeypatch):
    from PIL import EpsImagePlugin
    started, page_of_postscript = [], io.BytesIO()
    Image.new('RGB', (8, 8), (200, 30, 30)).save(page_of_postscript, 'EPS')
    monkeypatch.setattr(EpsImagePlugin, 'Ghostscript', lambda *how, **more: started.append(how) or Image.new('RGB', (8, 8)).im)
    Image.open(io.BytesIO(page_of_postscript.getvalue())).load()
    assert len(started) == 1                                                 # Pillow itself does start it
    with pytest.raises(ValueError, match='no image the server can open'):
        open_image(page_of_postscript.getvalue())
    assert len(started) == 1
    for kind in ('PNG', 'JPEG', 'WEBP', 'TIFF', 'BMP'):
        buffer = io.BytesIO()
        Image.new('RGB', (8, 8), (200, 30, 30)).save(buffer, kind)
        assert open_image(buffer.getvalue()).size == (8, 8)


BROWSER = """
const page = {file: {}, said: {}, pick: {}}, done = [], out = [];
const document = {getElementById: id => page[id]}, location = {href: 'here', assign: to => done.push('to ' + to), reload: () => done.push('again')};
let answer;
const fetch = async (address, how) => { done.push('sent ' + how.body.name); if (!answer) throw new TypeError('Load failed'); return answer; };
SCRIPT
const answers = (status, kind, text, more) => ({ok: status < 300, status, text: async () => text, headers: {get: name => ({'Content-Type': kind, ...more})[name] || null}});
(async () => {
  for (const [size, what] of [
      [5, answers(201, 'text/plain; charset=utf-8', 'The image is here.', {Location: '/key/case/1'})],
      [5, answers(200, 'text/plain; charset=utf-8', 'The image is here.')],
      [5, null],
      [5, answers(400, 'text/plain; charset=utf-8', 'This is no image.')],
      [5, answers(502, 'text/html', '<!DOCTYPE html> Bad gateway')],
      [5, answers(530, 'text/plain', 'error code: 1033')],
      [20971521, null]]) {
    answer = what; done.length = 0; page.said.textContent = '';
    page.file.files = [{name: 'photo.jpg', size}]; page.file.value = 'photo.jpg';
    await page.file.onchange();
    out.push([page.said.textContent, page.file.value, done.join(', ')]);
  }
  console.log(JSON.stringify(out));
})();
"""


def test_the_button_says_what_went_wrong_and_takes_the_same_image_again(tmp_path):
    node = shutil.which('node')
    if node is None:
        pytest.skip('node is not installed: the script of the page is not run')
    script = PICK.split('<script>')[1].split('</script>')[0]
    (tmp_path / 'page.js').write_text(BROWSER.replace('SCRIPT', script), encoding='utf-8')
    done = subprocess.run([node, str(tmp_path / 'page.js')], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert done.returncode == 0, done.stderr
    lost = 'The image could not be sent. Try again.'
    assert json.loads(done.stdout) == [
        ['Sending the image ...', '', 'sent photo.jpg, to /key/case/1'], ['Sending the image ...', '', 'sent photo.jpg, again'],
        [lost, '', 'sent photo.jpg'],                                        # no connection. The choice is emptied: the same image can be chosen again
        ['This is no image.', '', 'sent photo.jpg'],
        [lost, '', 'sent photo.jpg'], [lost, '', 'sent photo.jpg'],          # not this page's words but those of the tunnel before it
        ['The image is larger than 20 MB.', '', '']]                         # said before it is sent for nothing


PRESSES = """
const said = {textContent: ''}, went = [], out = [];
const button = {dataset: {go: '/key/update'}};
let answer;
globalThis.said = said;
globalThis.document = {querySelectorAll: () => [button], body: {textContent: ''}};
globalThis.sessionStorage = {getItem: () => null, setItem: () => {}, removeItem: () => {}};
globalThis.location = {assign: where => went.push(where)};
globalThis.fetch = async (where, how) => { went.push(how.method + ' ' + where); if (!answer) throw new TypeError('Load failed'); return answer; };
SCRIPT
(async () => {
  for (const [there, words] of [['/key/case/1', 'The image is here.'], [null, 'This is the newest version.'], []]) {
    answer = words && {headers: {get: () => there}, text: async () => words};
    said.textContent = ''; went.length = 0;
    await button.onclick();
    out.push([said.textContent, went.join(', ')]);
  }
  console.log(JSON.stringify(out));
})();
"""


def test_a_button_goes_where_the_server_says_or_shows_what_it_says(tmp_path):
    node = shutil.which('node')
    if node is None:
        pytest.skip('node is not installed: the script of the page is not run')
    (tmp_path / 'page.js').write_text(PRESSES.replace('SCRIPT', PRESS.split('<script>')[1].split('</script>')[0]), encoding='utf-8')
    done = subprocess.run([node, str(tmp_path / 'page.js')], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [['One moment ...', 'PUT /key/update, /key/case/1'], ['This is the newest version.', 'PUT /key/update'],
                                       ['There is no answer. Is the program still running?', 'PUT /key/update']]


UPDATES = """
const [mine, before, status, pages] = CASE;                                                  // pages: what the server shows, one after the other; null: no answer
const said = {textContent: ''}, log = [], kept = before ? {before} : {};
const button = {dataset: {go: '/key/update'}, textContent: 'Update'}, pick = {textContent: 'Choose the image'};
let now = 0;
Date.now = () => now;
globalThis.said = said;
globalThis.setTimeout = (go, ms) => { now += ms; if (pages.length) setImmediate(go); };       // no more pages: the time stands still
globalThis.document = {querySelectorAll: what => what === 'button' ? [pick, button] : [button], body: {textContent: mine}};
globalThis.sessionStorage = {getItem: k => kept[k] || null, setItem: (k, v) => { kept[k] = v; }, removeItem: k => { delete kept[k]; }};
globalThis.location = {href: '/key/', reload: () => log.push('drawn anew')};
globalThis.fetch = async (where, how) => {
  if (how) return {status, headers: {get: () => null}, text: async () => 'The words of the server.'};
  const page = pages.length > 1 && pages[0] === 'LATE' && now < 200000 ? null : pages[0] === 'LATE' ? (pages.shift(), pages.shift()) : pages.shift();
  if (!page) throw new TypeError('Load failed');
  return {ok: true, text: async () => page};
};
process.on('exit', () => console.log(JSON.stringify([said.textContent, log, kept.before || null, button.textContent, !!pick.disabled])));
{ SCRIPT }
if (status) button.onclick();
"""
OLD, NEW, NEWER = ('Version %s of 2026-12-24.' % commit for commit in ('aaaaaaa', 'bbbbbbb', 'ccccccc'))


@pytest.mark.parametrize('case, expected', [
    # the server goes away and comes back as the next version: the page waits, and is drawn anew
    ([OLD, None, 202, [OLD, OLD, None, None, NEW]], ['The words of the server.', ['drawn anew'], OLD[:-1], 'Updating ...', True]),
    # it comes back as the same version, whose foot says why
    ([OLD, None, 202, [OLD, None, OLD + ' No space left.']], ['The words of the server.', ['drawn anew'], OLD[:-1], 'Updating ...', True]),
    # a page older than the server does not take the version that is about to go for the new one
    ([OLD, None, 202, [NEW, NEW, None]], ['The words of the server.', [], None, 'Updating ...', True]),
    ([OLD, None, 202, [NEW, NEW, None, NEWER]], ['The words of the server.', ['drawn anew'], NEW[:-1], 'Updating ...', True]),
    # there is nothing newer, but this page was drawn before the last update
    ([OLD, None, 200, [NEW]], ['The words of the server.', ['drawn anew'], OLD[:-1], 'Update', False]),
    ([NEW, None, 200, [NEW]], ['The words of the server.', [], None, 'Update', False]),
    # it takes long: said, the buttons are given back, and the page still waits
    ([OLD, None, 202, [OLD, 'LATE', OLD]], ['The update is taking longer than usual. This page keeps waiting for it. If nothing comes, click the icon of the app.', [], None, 'Update', False]),
    # what the page says once it is drawn anew
    ([NEW, OLD[:-1], 0, []], ['Updated. This is now version bbbbbbb of 2026-12-24.', [], None, 'Update', False]),
    ([OLD, OLD[:-1], 0, []], ['The update did not go through. The foot of this page says why.', [], None, 'Update', False])])
def test_the_page_follows_an_update_to_its_end(tmp_path, case, expected):
    node = shutil.which('node')
    if node is None:
        pytest.skip('node is not installed: the script of the page is not run')
    script = PRESS.split('<script>')[1].split('</script>')[0]
    (tmp_path / 'page.js').write_text(UPDATES.replace('CASE', json.dumps(case)).replace('SCRIPT', script), encoding='utf-8')
    done = subprocess.run([node, str(tmp_path / 'page.js')], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == expected


# ------------------------------------------------------------------ the page that waits, run as a browser would
WAITS = """
const why = {textContent: 'as the page came'}, log = [], answers = ANSWERS;
globalThis.setTimeout = (go, ms) => { log.push(ms); if (answers.length) go(); };            // no more answers: the time stands still
globalThis.document = {querySelector: name => name === '.mgt-why' ? why : null};
globalThis.location = {href: 'https://a.trycloudflare.com/key/case/1', reload: () => log.push('drawn anew')};
globalThis.fetch = async where => { const status = answers.shift(); if (!status) throw new TypeError('Load failed'); log.push(status); return {status}; };
process.on('exit', () => console.log(JSON.stringify([log, why.textContent])));
SCRIPT
"""


@pytest.mark.parametrize('answers, log, said', [
    ([200], [3000, 200, 'drawn anew'], 'as the page came'),
    ([502, 0, 530, 200], [3000, 502, 3000, 3000, 530, 3000, 200, 'drawn anew'], 'There is no answer at the moment. This page keeps asking.'),     # 0: no connection
    ([404], [3000, 404, 'drawn anew'], 'as the page came')])                 # the case has been forgotten: the page that says so is this server's own
def test_a_page_that_waits_outlives_a_tunnel_that_is_away_for_a_moment(tmp_path, answers, log, said):
    node = shutil.which('node')
    if node is None:
        pytest.skip('node is not installed: the script of the page is not run')
    script = AGAIN.replace('SECONDS', '3').split('<script>')[1].split('</script>')[0]
    (tmp_path / 'page.js').write_text(WAITS.replace('ANSWERS', json.dumps(answers)).replace('SCRIPT', script), encoding='utf-8')
    done = subprocess.run([node, str(tmp_path / 'page.js')], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [log, said]
