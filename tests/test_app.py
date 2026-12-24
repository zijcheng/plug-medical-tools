"""The app on a laptop: MedGemma 2 and the page start together, answer this laptop alone, and end together, however they end.

In the place of llama.cpp stands a small program that takes its arguments, listens where it is told and answers as llama.cpp does,
also while a model is being loaded; in the place of MedGemma 2 the stand-in that does as the tools say.
"""
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from helpers import BRIGHT, MIDDLE, png, soon
from medgemma_tools import MockLLM
from medgemma_tools import app as A
from medgemma_tools import cards
from medgemma_tools import install as I  # noqa: E741

ROOT = Path(__file__).resolve().parent.parent
KEY = 'key-of-the-tests'
LLAMA = '''
import os, sys
from http.server import BaseHTTPRequestHandler
from socketserver import TCPServer                                           # HTTPServer would first ask the network for a name, see phone.Server
port = int(sys.argv[sys.argv.index('--port') + 1])
print('started with', ' '.join(sys.argv[1:]), flush=True)
if '%(does)s' == 'fails':
    sys.exit('not enough memory')
class Answer(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(503 if os.path.exists(__file__ + '.loading') else 200)
        self.end_headers()
    def log_message(self, *args):
        pass
TCPServer(('127.0.0.1', port), Answer).serve_forever()
'''
CARD = '''name: classify_lesion
description: Reads one image.
modality: photograph of the skin
labels: [lesion]
loader: brightness_of_app:load
notes: A classifier for <tests>.
'''


@pytest.fixture
def home(tmp_path, monkeypatch):
    """a folder as install.py leaves it, with stand-ins for the large parts"""
    home = tmp_path / 'home'
    (home / 'tool' / 'examples').mkdir(parents=True)
    (home / 'tool' / 'tool.yaml').write_text(CARD, encoding='utf-8')
    (home / 'tool' / 'brightness_of_app.py').write_text('import numpy as np\n\n\ndef load():\n    return lambda image: [np.asarray(image).mean() / 255]\n', encoding='utf-8')
    (home / 'tool' / 'tool.limits.json').write_text(json.dumps(dict(made_from=dict(tool='classify_lesion', findings=['lesion'], version=None), validated=True, samples=None,
                                                                    findings=dict(lesion=dict(recalibration=None, limits=dict(probability=[0.2, 0.71]))))), encoding='utf-8')
    (home / 'tool' / 'examples' / 'a bright one.png').write_bytes(png(BRIGHT))
    (home / 'tool' / 'examples' / '.hidden.png').write_bytes(b'')
    for name in ('model', 'eyes'):
        (home / name).write_bytes(b'')
    settings = dict(engine=llama(tmp_path, 'answers'), model=str(home / 'model'), eyes=str(home / 'eyes'), tool=str(home / 'tool' / 'tool.yaml'), key=KEY,
                    environment=dict(NAMED_BY_THE_APP='yes'), version=['ab' * 20, '2026-12-22'])
    I.write(home / 'settings.json', settings)
    monkeypatch.setenv('NAMED_BY_THE_APP', 'no')
    monkeypatch.setattr('medgemma_tools.llm.OpenAIServer', lambda url, model: MockLLM())
    monkeypatch.setattr(A, 'PORT', 0)                                        # any that is free: the tests may run beside an app
    monkeypatch.setattr(A, 'awake', lambda: __import__('contextlib').nullcontext())
    yield home
    while Running.started:                                                   # what a test that failed has left
        Running.started.pop().kill()


def llama(folder, does):
    """a program that stands in for llama-server"""
    script = folder / ('llama_%s.py' % does)
    script.write_text(LLAMA % dict(does=does), encoding='utf-8')
    if os.name == 'nt':
        program = folder / ('llama_%s.bat' % does)
        program.write_text('@"%s" "%s" %%*\n' % (sys.executable, script), encoding='utf-8')
    else:
        program = folder / ('llama_%s.sh' % does)
        program.write_text('#!/bin/sh\nexec %s %s "$@"\n' % (shlex.quote(sys.executable), shlex.quote(str(script))), encoding='utf-8')
        program.chmod(0o755)
    return str(program)


class Running:
    """serve in a thread, as the icon runs it in a process of its own"""
    started = []

    def __init__(self, home, **how):
        self.home, self.failed, self.engines = home, [], []

        def engine(*args):
            self.engines.append(A.Engine(*args))
            self.started.append(self.engines[-1].process)
            return self.engines[-1]

        def run():
            try:
                A.serve(home, browser=False, engine=engine, **how)
            except Exception as failed:
                self.failed.append(failed)
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def address(self):
        soon(lambda: I.read(self.home / 'running.json').get('address') or not self.thread.is_alive())
        assert not self.failed, self.failed
        return I.read(self.home / 'running.json').get('address')

    def over(self):
        return not self.thread.is_alive()

    def ended(self):
        self.thread.join(60)
        return not self.thread.is_alive() and self.engines[0].process.poll() is not None and not (self.home / 'running.json').exists()


def ask(address, method='GET', data=None):
    try:
        with urllib.request.urlopen(urllib.request.Request(address, data=data, method=method), timeout=20) as answer:
            return answer.status, answer.headers, answer.read().decode('utf-8')
    except urllib.error.HTTPError as answer:
        return answer.code, answer.headers, answer.read().decode('utf-8')


# ------------------------------------------------------------------ from the click to the result
def test_an_example_is_read_from_the_click_to_the_card(home):
    loading = home.parent / 'llama_answers.py.loading'
    loading.write_bytes(b'')
    app = Running(home)
    address = app.address()
    assert re.fullmatch(r'http://127\.0\.0\.1:\d+/%s/' % KEY, address)       # this laptop alone
    page = ask(address)[2]
    assert 'It is read on this laptop and goes nowhere else.' in page and 'a bright one' in page and page.count('<img') == 1
    assert 'A classifier for &lt;tests&gt;.' in page and 'Version abababa of 2026-12-22.' in page and 'data-go="/%s/update"' % KEY in page and A.MODEL_DECIDES in page
    status, headers, _ = ask(address + 'example/0', 'PUT', b'')
    assert status == 201 and headers['Location'].startswith('/%s/case/' % KEY)
    case = address[:-len('/%s/' % KEY)] + headers['Location']
    assert 'MedGemma 2 is starting, which can take a minute.' in ask(case)[2]
    loading.unlink()
    soon(lambda: 'Reported: lesion' in ask(case)[2])
    assert 'Reported: lesion' in ask(case)[2] and os.environ['NAMED_BY_THE_APP'] == 'yes'
    started = (home / 'medgemma.log').read_text(encoding='utf-8')
    assert ' --host 127.0.0.1 ' in started and ' --offline ' in started and ' --sleep-idle-seconds 600 ' in started       # nobody else is answered, nothing is fetched
    assert ' -lv 1\n' in started                                             # its warnings can hold words about an image, and this file stays
    assert ask(address + 'example/1', 'PUT', b'')[0] == 404 and ask(address.replace(KEY, 'another') + 'stop', 'PUT', b'')[0] == 404 and not app.over()
    assert I.end_running(home) and app.ended() and not app.failed


MARKS = '''name: mark_lesions
description: Marks the lesions in one image.
modality: photograph of the skin
kinds: [spots]
loader: marks_of_app:load
notes: Marks of <tests>.
'''


def with_marks(folder, **more):
    """beside the classifier's card in this folder, the card of a tool that marks a square of 2 x 2 in every image (of 8 x 8 parts)"""
    (folder / 'lesions.yaml').write_text(MARKS + ''.join('%s: %s\n' % one for one in more.items()), encoding='utf-8')
    (folder / 'marks_of_app.py').write_text('import numpy as np\n\n\ndef load(*checkpoint):\n    def predict(image):\n        maps = np.zeros((1, 8, 8))\n'
                                                   '        maps[0, 2:4, 2:4] = 0.9\n        return maps\n    return predict\n', encoding='utf-8')


def test_a_classifier_can_bring_a_tool_that_marks_lesions(home):
    with_marks(home / 'tool')
    app = Running(home)
    address = app.address()
    page = ask(address)[2]
    assert 'A classifier for &lt;tests&gt;.' in page and 'Marks of &lt;tests&gt;.' in page and 'not installed' not in page
    case = address[:-len('/%s/' % KEY)] + ask(address + 'example/0', 'PUT', b'')[1]['Location']
    soon(lambda: 'Reported: lesion' in ask(case)[2])
    page = ask(case)[2]
    # triage-first order: classifier FIRST -> clean visual review SECOND -> optional localization THIRD -> decides
    order = [page.index(words) for words in ('Where the segmentation network marked lesions', '1 mark', 'class="mgt-picture"', 'Spots',
                                             'asks the classifier', 'looks at the image', 'asks the segmentation network where to look', 'weighs both and decides')]
    assert order == sorted(order) and 'Reported: lesion' in page and 'before the classifier has given a number' not in page
    assert I.end_running(home) and app.ended() and not app.failed


def test_without_its_weights_the_tool_that_marks_is_left_out_and_the_page_says_so(home):
    with_marks(home / 'tool', checkpoint='not_there.pt')
    assert A.marker_of(home / 'tool' / 'tool.yaml') == (None, True)
    (home / 'tool' / 'not_there.pt').write_bytes(b'')
    marker, brought = A.marker_of(home / 'tool' / 'tool.yaml')
    assert marker.name == 'mark_lesions' and brought
    (home / 'tool' / 'not_there.pt').unlink()
    app = Running(home)
    address = app.address()
    assert A.NO_MARKS in ask(address)[2]
    case = address[:-len('/%s/' % KEY)] + ask(address + 'example/0', 'PUT', b'')[1]['Location']
    soon(lambda: 'Reported: lesion' in ask(case)[2])
    assert 'Reported: lesion' in ask(case)[2] and 'class="mgt-picture"' not in ask(case)[2] and 'segmentation network' not in ask(case)[2]
    assert I.end_running(home) and app.ended() and not app.failed
    (home / 'tool' / 'lesions.yaml').unlink()
    assert A.marker_of(home / 'tool' / 'tool.yaml') == (None, False)


@pytest.mark.skipif(os.name == 'nt', reason='on Windows a window stands for the app, not an icon')
def test_it_ends_with_the_process_of_its_icon(home):
    icon = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    app = Running(home, owner=icon.pid)
    assert app.address() and not app.over()
    icon.kill()
    icon.wait()
    assert app.ended() and not app.failed


def test_it_says_why_when_medgemma_does_not_start(home, tmp_path):
    I.write(home / 'settings.json', dict(I.read(home / 'settings.json'), engine=llama(tmp_path, 'fails')))
    app = Running(home)
    app.thread.join(60)
    assert app.ended() and 'MedGemma 2 has stopped. Is there enough memory?' in str(app.failed[0]) and 'not enough memory' in str(app.failed[0])


def test_what_is_missing_is_named_before_anything_starts(home):
    I.write(home / 'settings.json', dict(I.read(home / 'settings.json'), model=str(home / 'gone.gguf')))
    with pytest.raises(I.Stopped, match='gone.gguf is missing'):
        A.serve(home, browser=False, engine=None)
    I.write(home / 'settings.json', {'engine': 'x'})
    with pytest.raises(I.Stopped, match='model is missing'):
        A.serve(home, browser=False, engine=None)


def test_a_classifier_that_cannot_be_loaded_leaves_no_medgemma_behind(home):
    (home / 'tool' / 'tool.yaml').write_text(CARD.replace('brightness_of_app:load', 'nowhere_at_all:load'), encoding='utf-8')
    app = Running(home)
    app.thread.join(60)
    assert app.ended() and 'nowhere_at_all' in str(app.failed[0])


# ------------------------------------------------------------------ one app, and its command
def test_there_is_one_app_at_a_time(tmp_path):
    first = I.hold(tmp_path / 'app.lock')
    assert first is not None
    script = 'import sys; from pathlib import Path; from medgemma_tools.install import hold; sys.exit(3 if hold(Path(sys.argv[1]) / "app.lock") is None else 0)'
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'))
    assert subprocess.run([sys.executable, '-c', script, str(tmp_path)], env=env).returncode == 3
    first.close()                                                            # as when the process ends, however it ends
    assert subprocess.run([sys.executable, '-c', script, str(tmp_path)], env=env).returncode == 0


def test_the_second_click_shows_the_app_that_runs(home, monkeypatch):
    shown = []
    monkeypatch.setattr(A, 'home_of', lambda: home)
    monkeypatch.setattr(A, 'open_browser', shown.append)
    app, lock = Running(home), I.hold(home / 'app.lock')
    A.main([])                                                               # it waits until the first one has a page
    assert shown == [app.address()]
    threading.Timer(0.3, lock.close).start()                                 # the process ends a moment after its page
    A.main(['--stop'])
    assert app.ended()


HANGS = '''import json, os, signal, sys, time
from pathlib import Path
from medgemma_tools import install as I
home = Path(sys.argv[1])
lock = I.hold(home / 'app.lock')
if sys.argv[2] == 'deaf':
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
I.write(home / 'engine.json', dict(app=os.getpid()))
print('it hangs', flush=True)
time.sleep(60)
'''


@pytest.mark.parametrize('how', ['', 'deaf'])
def test_an_app_that_hangs_can_be_ended(home, monkeypatch, capsys, how):
    """it holds its lock and its page does not answer"""
    if how and os.name == 'nt':
        pytest.skip('nothing there is deaf to this')
    process = subprocess.Popen([sys.executable, '-c', HANGS, str(home), how], stdout=subprocess.PIPE, env=dict(os.environ, PYTHONPATH=str(ROOT / 'src')))
    try:
        assert process.stdout.readline().strip() == b'it hangs'
        monkeypatch.setattr(A, 'home_of', lambda: home)
        monkeypatch.setattr(A, 'end_process', lambda home: I.end_process(home, wait=1))
        A.main(['--stop'])
        assert process.wait(30) is not None and 'The app has been ended.' in capsys.readouterr().out
    finally:
        process.kill()
        process.wait()


def test_a_classifier_of_ones_own_is_kept(home, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(A, 'home_of', lambda: home)
    monkeypatch.setattr(A, 'serve', lambda *a, **k: None)
    own, before = home / 'tool' / 'own.yaml', I.read(home / 'settings.json')
    with pytest.raises(SystemExit, match='There is no card at'):
        A.main(['--tool', str(own)])
    own.write_text(CARD.replace('app:load', 'app:lode'), encoding='utf-8')
    with pytest.raises(SystemExit, match='own.yaml cannot be used, and nothing has been changed'):      # or every later start would fail
        A.main(['--tool', str(own)])
    assert I.read(home / 'settings.json') == before
    own.write_text(CARD, encoding='utf-8')
    A.main(['--tool', str(own)])
    assert I.read(home / 'settings.json')['tool'] == str(own) and I.read(home / 'settings.json')['key'] == KEY
    A.main(['--stop'])
    assert 'not running' in capsys.readouterr().out


def test_a_card_that_is_no_text_is_refused_like_any_other(home, monkeypatch):
    monkeypatch.setattr(A, 'home_of', lambda: home)
    own, before = home / 'tool' / 'own.yaml', I.read(home / 'settings.json')
    own.write_bytes(CARD.encode('utf-16'))                                   # as the older PowerShell writes with >
    with pytest.raises(SystemExit, match='own.yaml cannot be used, and nothing has been changed. UnicodeDecodeError'):
        A.main(['--tool', str(own)])
    assert I.read(home / 'settings.json') == before


def test_a_classifier_named_while_the_app_is_loading_takes_its_place(home, monkeypatch):
    monkeypatch.setattr(A, 'home_of', lambda: home)
    own, served, shown, load = home / 'tool' / 'own.yaml', [], [], cards.tool_from_card
    own.write_text(CARD, encoding='utf-8')
    monkeypatch.setattr(cards, 'tool_from_card', lambda card, **how: (time.sleep(0 if Path(card) == own else 2), load(card, **how))[1])
    app, lock = Running(home), I.hold(home / 'app.lock')
    threading.Thread(target=lambda: (app.thread.join(), lock.close()), daemon=True).start()      # with its process goes its lock
    while not app.engines:
        time.sleep(0.01)
    assert not (home / 'running.json').exists()                              # it loads the classifier before, and has no page yet
    monkeypatch.setattr(A, 'open_browser', shown.append)
    monkeypatch.setattr(A, 'serve', lambda *a, **k: served.append((I.read(home / 'settings.json')['tool'], I.hold(home / 'app.lock'))))
    A.main(['--tool', str(own)])
    assert app.ended() and shown == [] and served == [(str(own), None)]      # not the page of the other one, but an app of its own, which holds the lock


def test_what_a_card_names_in_the_terminal_is_there_at_the_next_click(home, tmp_path, monkeypatch):
    monkeypatch.setattr(A, 'home_of', lambda: home)
    monkeypatch.setattr(A, 'serve', lambda *a, **k: None)
    mine, practice = tmp_path / 'mine', home / 'practice' / 'tool.yaml'
    for folder in (mine, practice.parent):
        folder.mkdir()
        (folder / 'tool.yaml').write_text(CARD, encoding='utf-8')
        shutil.copy(home / 'tool' / 'brightness_of_app.py', folder)
    (mine / 'tool.yaml').write_text(CARD + 'python_path: ["${MY_CODE}"]\n', encoding='utf-8')
    monkeypatch.setenv('MY_CODE', str(mine))
    A.main(['--tool', str(mine / 'tool.yaml')])
    assert I.read(home / 'settings.json')['environment'] == dict(MY_CODE=str(mine))      # an icon knows nothing of this terminal

    def fails(*args, **how):
        raise RuntimeError('it is gone')
    monkeypatch.setattr(A, 'serve', fails)
    eye = home / 'eye'
    eye.mkdir()
    (eye / 'tool.yaml').write_text(CARD, encoding='utf-8')                   # an install of the eye classifier that got no weights leaves its card
    for names, back in ((), practice), (I.WEIGHTS[:2], eye / 'tool.yaml'):
        for name in names:
            (eye / name).write_bytes(b'')
        with pytest.raises(SystemExit) as ended:
            A.main([])
        assert 'with your classifier %s' % (mine / 'tool.yaml') in str(ended.value) and str(ended.value).endswith('app --tool "%s"' % back)      # the way back
    monkeypatch.setattr(A, 'serve', lambda *a, **k: None)
    A.main(['--tool', str(practice)])
    assert I.read(home / 'settings.json')['environment'] == {} and I.read(home / 'settings.json')['tool'] == str(practice)


def test_what_the_card_of_the_marks_names_is_kept_too_and_one_that_cannot_be_used_is_not_taken(home, tmp_path, monkeypatch):
    monkeypatch.setattr(A, 'home_of', lambda: home)
    monkeypatch.setattr(A, 'serve', lambda *a, **k: None)
    mine, before = tmp_path / 'mine', I.read(home / 'settings.json')
    mine.mkdir()
    (mine / 'tool.yaml').write_text(CARD, encoding='utf-8')
    shutil.copy(home / 'tool' / 'brightness_of_app.py', mine)
    with_marks(mine, checkpoint='${MARKS_OF_MINE}/marks.pt')
    with pytest.raises(SystemExit, match='cannot be used, and nothing has been changed. KeyError: .*MARKS_OF_MINE'):
        A.main(['--tool', str(mine / 'tool.yaml')])                          # the card of the marks names what this terminal has not set
    assert I.read(home / 'settings.json') == before
    monkeypatch.setenv('MARKS_OF_MINE', str(tmp_path / 'weights'))
    A.main(['--tool', str(mine / 'tool.yaml')])                              # its weights are not there: the classifier is taken, without marks
    assert I.read(home / 'settings.json')['environment'] == dict(MARKS_OF_MINE=str(tmp_path / 'weights'))
    (tmp_path / 'weights').mkdir()
    (tmp_path / 'weights' / 'marks.pt').write_bytes(b'')
    (mine / 'lesions.yaml').write_text((mine / 'lesions.yaml').read_text(encoding='utf-8').replace('marks_of_app:load', 'no_marks_of_app:load'), encoding='utf-8')
    (mine / 'no_marks_of_app.py').write_text('def load(checkpoint):\n    raise RuntimeError("these are no weights")\n', encoding='utf-8')
    with pytest.raises(SystemExit, match='cannot be used, and nothing has been changed. RuntimeError: these are no weights'):
        A.main(['--tool', str(mine / 'tool.yaml')])


def test_a_card_the_app_could_not_start_with_is_not_taken(home, tmp_path, monkeypatch):
    monkeypatch.setattr(A, 'home_of', lambda: home)
    monkeypatch.setattr(A, 'serve', lambda *a, **k: None)
    mine, before = tmp_path / 'mine', I.read(home / 'settings.json')
    mine.mkdir()
    (mine / 'tool.yaml').write_text(CARD, encoding='utf-8')
    shutil.copy(home / 'tool' / 'brightness_of_app.py', mine)
    with_marks(mine)
    # the card of the marks itself in the place of a classifier's: nothing would decide, and beside itself it would be there twice
    with pytest.raises(SystemExit, match='cannot be used, and nothing has been changed. ValueError: mark_lesions marks lesions, and the app needs the card of a classifier'):
        A.main(['--tool', str(mine / 'lesions.yaml')])
    # two tools of one name: an agent refuses them, at every start
    (mine / 'lesions.yaml').write_text(MARKS.replace('name: mark_lesions', 'name: classify_lesion'), encoding='utf-8')
    with pytest.raises(SystemExit, match='cannot be used, and nothing has been changed. ValueError: every tool needs a name of its own'):
        A.main(['--tool', str(mine / 'tool.yaml')])
    # a classifier's card under the name of the marks: it would be asked as a second classifier that nobody named
    (mine / 'lesions.yaml').write_text(CARD.replace('name: classify_lesion', 'name: classify_other'), encoding='utf-8')
    with pytest.raises(SystemExit, match='cannot be used, and nothing has been changed. ValueError: .*lesions.yaml is no card of a tool that marks lesions'):
        A.main(['--tool', str(mine / 'tool.yaml')])
    # a tool that reads another field of a case than its image: the page of the app has nothing else to give it, and would not start
    with_marks(mine)
    (mine / 'lesions.yaml').write_text((mine / 'lesions.yaml').read_text(encoding='utf-8').rstrip('\n') + '\ninput: fundus\n', encoding='utf-8')
    with pytest.raises(SystemExit, match='cannot be used, and nothing has been changed. ValueError: a case of the app is an image; these tools read another field of the case: mark_lesions'):
        A.main(['--tool', str(mine / 'tool.yaml')])
    assert I.read(home / 'settings.json') == before
    with_marks(mine)
    A.main(['--tool', str(mine / 'tool.yaml')])                              # the pair as it is meant
    assert I.read(home / 'settings.json')['tool'] == str(mine / 'tool.yaml') and [tool.name for tool in A.tools_of(mine / 'tool.yaml')[0]] == ['mark_lesions', 'classify_lesion']
    assert A.tools_of(mine / 'tool.yaml')[0][1].show_limits is False         # MedGemma is not told them


def test_a_full_disk_leaves_no_medgemma_behind(home, monkeypatch):
    def full(path, values):
        raise OSError(28, 'No space left on device')
    monkeypatch.setattr(A, 'write', full)
    app = Running(home)
    app.thread.join(60)
    assert app.ended() and 'No space left' in str(app.failed[0])


@pytest.mark.parametrize('limits', [True, False])
def test_medgemma_decides_and_no_limit_overrules_it(home, limits):
    """an image between the limits, 0.20 and 0.71: the stand-in calls it present from 0.5, and that goes out"""
    (home / 'tool' / 'examples' / 'a bright one.png').write_bytes(png(MIDDLE))
    if not limits:                                                           # a classifier that never had any is read in the same way
        (home / 'tool' / 'tool.limits.json').unlink()
    app = Running(home)
    address = app.address()
    assert A.MODEL_DECIDES in ask(address)[2]
    case = address[:-len('/%s/' % KEY)] + ask(address + 'example/0', 'PUT', b'')[1]['Location']
    soon(lambda: 'Reported: ' in ask(case)[2] or 'Referred to' in ask(case)[2])
    page = ask(case)[2]
    assert 'Reported: ' in page and 'decided this by itself. No limit has checked it.' in page and 'No limit is used' in page
    assert not any(words in page for words in ('Validated limits', 'validated limits', '0.710', 'certain enough: its interval'))
    assert I.end_running(home) and app.ended() and not app.failed


def test_a_click_while_the_last_one_is_ending_starts_a_new_one(home, monkeypatch):
    served, lock = [], I.hold(home / 'app.lock')
    monkeypatch.setattr(A, 'home_of', lambda: home)
    monkeypatch.setattr(A, 'serve', lambda *a, **k: served.append(a))
    threading.Timer(0.6, lock.close).start()                                 # llama.cpp needs a moment to end
    began = time.monotonic()
    A.main([])
    assert served and time.monotonic() - began < 30 and not (home / 'problem.txt').exists()


def test_a_click_during_an_update_starts_nothing_and_says_so(home, monkeypatch):
    monkeypatch.setattr(A, 'home_of', lambda: home)
    monkeypatch.setattr(A, 'serve', lambda *a, **k: pytest.fail('it started the old one'))
    with I.hold(home / 'install.lock'), I.hold(home / 'app.lock'), pytest.raises(SystemExit, match='being installed or updated'):
        A.main([])
    assert 'It opens by itself' in (home / 'problem.txt').read_text(encoding='utf-8')


@pytest.mark.parametrize('option', [['--stop'], ['--tool', 'tool/own.yaml']])
def test_during_an_update_nothing_is_ended_or_changed(home, monkeypatch, option):
    """the installer holds app.lock then: it is no app that hangs, and what is written now would be lost"""
    monkeypatch.setattr(A, 'home_of', lambda: home)
    monkeypatch.setattr(A, 'end_process', lambda home: pytest.fail('it ended something'))
    monkeypatch.chdir(home)
    (home / 'tool' / 'own.yaml').write_text(CARD, encoding='utf-8')
    before = I.read(home / 'settings.json')
    with I.hold(home / 'install.lock'), I.hold(home / 'app.lock'), pytest.raises(SystemExit, match='being installed or updated.*Try again'):
        A.main(option)
    assert I.read(home / 'settings.json') == before


def test_a_window_does_not_close_with_the_reason_in_it(home, monkeypatch, capsys):
    asked = []
    monkeypatch.setattr(A, 'home_of', lambda: home)
    monkeypatch.setattr(A, 'serve', lambda *a, **k: (_ for _ in ()).throw(I.Stopped('Is there enough memory?')))
    monkeypatch.setattr('builtins.input', lambda text: asked.append(text))
    with pytest.raises(SystemExit) as ended:
        A.main(['--window'])
    assert ended.value.code == 1 and asked == ['Press Enter to close this window.'] and 'Is there enough memory?' in capsys.readouterr().out

    def full(*args, **how):
        raise OSError(28, 'No space left on device')
    monkeypatch.setattr(Path, 'write_text', full)                            # problem.txt cannot be written: the window says it all the same
    with pytest.raises(SystemExit):
        A.main(['--window'])
    assert len(asked) == 2 and 'Is there enough memory?' in capsys.readouterr().out


def test_update_pressed_twice_is_one_update(home, monkeypatch):
    class Installer:
        ended = None

        def poll(self):
            return self.ended
    started = []
    monkeypatch.setattr(A, 'update', lambda where: started.append(Installer()) or started[-1])
    app = Running(home)
    address = app.address()
    answers = [ask(address + 'update', 'PUT', b'') for _ in range(2)]        # 202: the page waits for the next version
    assert all(a[0] == 202 and 'A newer version is there' in a[2] for a in answers) and len(started) == 1
    started[0].ended = 1                                                     # it ended, and this app still runs: the next press tries again
    ask(address + 'update', 'PUT', b'')
    assert len(started) == 2
    monkeypatch.setattr(A, 'update', lambda where: None)
    started[1].ended = 0
    answer = ask(address + 'update', 'PUT', b'')
    assert answer[0] == 200 and answer[2] == 'This is the newest version.'
    assert I.end_running(home) and app.ended()


def test_update_does_not_end_the_app_while_an_image_is_read(home, monkeypatch):
    go, started, said = threading.Event(), [], []

    class Slow(MockLLM):
        def __call__(self, messages, tools):
            go.wait(60)
            return MockLLM.__call__(self, messages, tools)
    monkeypatch.setattr('medgemma_tools.llm.OpenAIServer', lambda url, model: Slow())
    monkeypatch.setattr(A, 'update', lambda where: started.append(where))
    app = Running(home)
    address = app.address()
    assert ask(address + 'example/0', 'PUT', b'')[0] == 201
    assert ask(address + 'update', 'PUT', b'')[2] == 'An image is being read. Press Update again when its report is there.' and started == []
    go.set()
    soon(lambda: said.append(ask(address + 'update', 'PUT', b'')[2]) or 'is being read' not in said[-1])
    assert said[-1] == 'This is the newest version.' and started == [home]
    assert I.end_running(home) and app.ended()


def test_medgemma_of_an_app_that_was_killed_is_ended(home, monkeypatch, capsys):
    left = subprocess.Popen([sys.executable, '-c', 'import socket, time; s = socket.create_server(("127.0.0.1", 0)); print(s.getsockname()[1], flush=True); time.sleep(60)'], stdout=subprocess.PIPE)
    port = int(left.stdout.readline())
    other = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    try:
        with A.socket.socket() as nobody:                                    # a port nobody listens on: the number of that process is another program's now
            nobody.bind(('127.0.0.1', 0))
            I.write(home / 'engine.json', dict(address='http://127.0.0.1:%d' % nobody.getsockname()[1], pid=other.pid))
            A.end_left_behind(home)
        assert other.poll() is None and not (home / 'engine.json').exists()
        I.write(home / 'engine.json', dict(address='http://127.0.0.1:%d' % port, pid=left.pid))
        monkeypatch.setattr(A, 'home_of', lambda: home)
        A.main(['--stop'])                                                   # the app itself is gone
        assert left.wait(30) is not None and other.poll() is None and 'not running' in capsys.readouterr().out
    finally:
        for process in (left, other):
            process.kill()
            process.wait()


def test_a_start_that_fails_leaves_its_reason_for_the_icon(home, monkeypatch):
    def fails(*args, **how):
        raise RuntimeError('no such thing')
    monkeypatch.setattr(A, 'home_of', lambda: home)
    monkeypatch.setattr(A, 'serve', fails)
    with pytest.raises(SystemExit):
        A.main(['--no-browser'])
    assert (home / 'problem.txt').read_text(encoding='utf-8') == 'Plug Medical Tools could not start. RuntimeError: no such thing'
    monkeypatch.setattr(A, 'serve', lambda *args, **how: None)
    A.main(['--no-browser'])
    assert not (home / 'problem.txt').exists()


def test_without_the_install_it_says_where_to_get_it(tmp_path, monkeypatch):
    monkeypatch.setattr(A, 'home_of', lambda: tmp_path)
    with pytest.raises(SystemExit, match='not installed on this laptop'):
        A.main([])


@pytest.mark.skipif(os.name == 'nt', reason='Windows is asked by a call, and starts nothing')
def test_the_laptop_is_kept_awake_while_an_image_is_read(tmp_path, monkeypatch):
    """by whatever program this desktop goes by. It ends with the reading, and so does what it runs"""
    monkeypatch.undo()
    for name in ('gnome-session-inhibit', 'systemd-inhibit'):
        (tmp_path / name).write_text('#!/bin/sh\necho "$@" > "$0.asked"\nsleep 60 &\necho $! > "$0.runs"\nwait\n', encoding='utf-8')
        (tmp_path / name).chmod(0o755)
    monkeypatch.setenv('PATH', '%s:%s' % (tmp_path, os.environ['PATH']))
    monkeypatch.setattr(A.platform, 'system', lambda: 'Linux')

    def runs(name):
        noted = tmp_path / (name + '.runs')
        assert soon(lambda: noted.is_file() and noted.read_text(encoding='utf-8').strip())
        return int(noted.read_text(encoding='utf-8'))
    with A.awake():
        numbers = [runs(name) for name in ('gnome-session-inhibit', 'systemd-inhibit')]
        assert all(I.alive(n) for n in numbers)
    assert soon(lambda: not any(I.alive(n) for n in numbers), 30)            # not by themselves, after a minute
    assert '--inhibit idle:suspend ' in (tmp_path / 'gnome-session-inhibit.asked').read_text(encoding='utf-8') and '--what=idle:sleep ' in (tmp_path / 'systemd-inhibit.asked').read_text(encoding='utf-8')
    monkeypatch.setenv('PATH', str(tmp_path / 'nothing here'))
    assert A.keepers() == []                                                 # a system without either still reads the image


def test_medgemma_is_run_as_everywhere_else():
    """the README and the script of the eye classifier give llama.cpp the same options"""
    def flags(words):
        return {tuple(w for w in words[i:i + 2] if not w.startswith('-') or w == words[i]) for i in range(len(words)) if words[i].startswith('-')}
    script = (ROOT / 'examples' / 'fundus' / 'online.sh').read_text(encoding='utf-8').replace('\\\n', ' ').split('llama-server -hf ', 1)[1].split('\n')[0].split()
    assert flags(A.OPTIONS) == flags(script) - {('--port', '"$port"'), ('-lv', '2')}


# ------------------------------------------------------------------ the pictures to try
def test_the_practice_classifier_brings_one_picture_for_each_answer(tmp_path):
    pytest.importorskip('torch')
    folder = tmp_path / 'practice'
    shutil.copytree(ROOT / 'examples' / 'card', folder, ignore=shutil.ignore_patterns('cases', '__pycache__', '*.limits.json', '*.npz'))
    # The practice card draws new dropout masks at every read, so a picture that one read cannot decide may be decided by the next:
    # 'hard to tell' was reported once on a Linux machine of GitHub, where the picture that was picked lay close to a limit. With a
    # seed every read of a picture draws the same masks, and a picture that was picked for an answer gets that answer again
    with open(folder / 'tool.yaml', 'a', encoding='utf-8') as card:
        card.write('\nseed: 0\n')
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), OMP_NUM_THREADS='1', MEDGEMMA_TOOLS_DEVICE='cpu')
    for command in ([folder / 'make_cases.py'], ['-m', 'medgemma_tools.cli', 'calibrate', folder / 'tool.yaml', '--cases', folder / 'cases' / 'validation.csv'],
                    ['-m', 'medgemma_tools.app', '--pick-examples', folder / 'tool.yaml']):
        done = subprocess.run([sys.executable] + [str(c) for c in command], capture_output=True, text=True, encoding='utf-8', env=env, timeout=300)
        assert done.returncode == 0, done.stdout + done.stderr
    assert [name for name, _ in A.examples_of(folder / 'tool.yaml')] == ['clear spot', 'hard to tell', 'no spot']
    said = {}
    for name in ('clear spot', 'hard to tell', 'no spot'):
        said[name] = subprocess.run([sys.executable, '-m', 'medgemma_tools.cli', 'run', '--tool', str(folder / 'tool.yaml'), '--image', str(folder / 'examples' / (name + '.png')), '--llm', 'mock'],
                                    capture_output=True, text=True, encoding='utf-8', env=env, timeout=300).stdout.splitlines()[0].split(': ', 1)[1]
    assert said == {'clear spot': 'Reported: spot', 'hard to tell': 'Referred to a doctor', 'no spot': 'Reported: nothing found'}
