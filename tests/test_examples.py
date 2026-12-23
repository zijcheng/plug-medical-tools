"""The examples run as they stand, and say what the README says they say."""
import os
import shutil
import signal
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest
from PIL import Image

from helpers import soon

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / 'examples'


def run(*command):
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src') + os.pathsep + os.environ.get('PYTHONPATH', ''), OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
               PYTHONIOENCODING='utf-8', MEDGEMMA_TOOLS_DEVICE='cpu')
    done = subprocess.run([sys.executable] + [str(c) for c in command], capture_output=True, text=True, encoding='utf-8', timeout=900, env=env)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


def test_the_examples_are_the_ones_the_readme_names():
    assert sorted(p.name for p in EXAMPLES.iterdir() if p.name != '__pycache__' and not p.name.startswith('.')) == ['01_quickstart.py', '02_pytorch_bayesian.py', '03_medgemma.py', 'card', 'fundus']
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    assert all('examples/' + name in readme for name in ('01_quickstart.py', '02_pytorch_bayesian.py', '03_medgemma.py', 'card/', 'fundus/'))


def test_quickstart():
    # brightness 50, 128 and 210 of 255: a dark image is reported free of the finding, a grey one goes to a doctor, a bright one is reported with it
    out = run(EXAMPLES / '01_quickstart.py').splitlines()
    cases = [line for line in out if line.startswith('Case ')]
    assert cases == ['Case dark: Reported: nothing found', 'Case grey: Referred to a doctor', 'Case bright: Reported: pneumonia']
    assert out[1] == '  Model and validated rule agree.' and out[out.index(cases[1]) + 1] == '  The model refers.'
    assert sum('Validated limits: absent if the probability stays at or below' in line for line in out) == 3


def test_a_bayesian_pytorch_network():
    pytest.importorskip('torch')
    out = run(EXAMPLES / '02_pytorch_bayesian.py')
    lines = out.splitlines()
    assert 'No Finding' not in out                                              # a label that is no finding is not reported
    assert lines[0].startswith('nodule ') and lines[1].startswith('effusion ') and all('held against the 95 % interval' in line for line in lines[:2])
    assert [line.split(':')[0] for line in lines if line.startswith('Case ')] == ['Case test-0', 'Case test-1', 'Case test-2']
    assert sum(', 95 % interval ' in line for line in lines) == 6 and sum('    Validated limits: ' in line for line in lines) == 6      # two findings per case
    # trained further, the network is another one: the limits of stage 1 are refused, then set again
    assert lines[-2:] == ['stage 2: these limits were made from another network or other findings', 'stage 2: limits set again on the same validation cases']


def test_a_card_on_the_command_line(tmp_path):
    pytest.importorskip('torch')
    # the walk-through of examples/card/make_cases.py, in a copy of the examples so that nothing is written into the repository
    card_folder = tmp_path / 'card'
    shutil.copytree(EXAMPLES / 'card', card_folder, ignore=shutil.ignore_patterns('cases', '__pycache__', '*.limits.json', '*.npz'))
    card, cases = card_folder / 'tool.yaml', card_folder / 'cases'
    assert 'validation.csv (600 cases)' in run(card_folder / 'make_cases.py')
    out = run('-m', 'medgemma_tools.cli', 'calibrate', card, '--cases', cases / 'validation.csv')
    assert '600 validation cases (one per person), 20 passes per case' in out and (card_folder / 'tool.limits.json').exists()
    assert 'find_spot knows 600 images of 600 people.' in run('-m', 'medgemma_tools.cli', 'known', card, '--cases', cases / 'validation.csv')
    Image.new('L', (32, 32), 255).save(cases / 'white.png')                 # no square on noise: unlike every image of the validation
    assert 'This case is unlike those the tool knows: the numbers say nothing about it.' in run('-m', 'medgemma_tools.cli', 'run', '--tool', card, '--image', cases / 'white.png', '--llm', 'mock')
    out = run('-m', 'medgemma_tools.cli', 'run', '--tool', card, '--image', cases / 'images' / 'test_0.png', '--llm', 'mock')
    assert out.startswith('Case case-0001: ') and '  spot: ' in out and ', 95 % interval ' in out and 'Validated limits: ' in out
    out = run('-m', 'medgemma_tools.cli', 'evaluate', '--tool', card, '--cases', cases / 'test.csv', '--out', cases / 'results.jsonl', '--llm', 'mock')
    assert '200 cases:' in out and 'guarded' in out and (cases / 'results.csv').exists()


def test_the_medgemma_example_is_sound_python_and_names_its_options():
    # it needs the model, so here it is compiled and its options are read; tests/test_real_model.py runs the model itself
    text = (EXAMPLES / '03_medgemma.py').read_text(encoding='utf-8')
    compile(text, '03_medgemma.py', 'exec')
    assert all(option in text for option in ("'--image'", "'--model'", "'--device'", "'--offline'")) and 'MedGemma(a.model, device=a.device, local_files_only=a.offline)' in text


# ------------------------------------------------------------------ one command for the model and the page
MODEL = '''
import http.server, os, signal, socketserver, sys, time
log, how = open(sys.argv[1], 'a', buffering=1, encoding='utf-8'), sys.argv[2:]
print('model', *how, file=log)
if os.path.exists(sys.argv[1] + '.fails'):
    sys.exit(3)

def stop(*_):
    print('model stopped', file=log)
    os._exit(0)

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/die':
            os._exit(9)
        ready = time.time() > began + 1.5                        # loading takes a while, and the server says so
        body = b'{"status":"ok"}' if ready else b'{"error":{"message":"Loading model"}}'
        self.send_response(200 if ready else 503)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass

signal.signal(signal.SIGTERM, stop)
began = time.time()
socketserver.TCPServer.allow_reuse_address = True
socketserver.TCPServer(('127.0.0.1', int(how[how.index('--port') + 1])), Handler).serve_forever()
'''


# ... and for the page: it asks the model whether it is there, and stays if it is told to
PAGE = r'''import os, signal, sys, time, urllib.request

log, how = open(sys.argv[1], 'a', buffering=1, encoding='utf-8'), sys.argv[2:]
print('page', *how, file=log)
opened = urllib.request.build_opener(urllib.request.ProxyHandler({})).open(how[how.index('--url') + 1][:-len('/v1')] + '/health')
print(opened.read().decode(), file=log)

def stop(*_):
    print('page stopped', file=log)
    os._exit(0)

if os.environ.get('STAYS'):
    signal.signal(signal.SIGTERM, stop)
    print('page stays', file=log)
    time.sleep(60)
'''


@pytest.fixture
def online(tmp_path):
    """online.sh with stand-ins for the programs it starts, each of which writes down how it was called -> (run it, its log)"""
    if os.name == 'nt' or shutil.which('curl', path=os.defpath) is None:
        pytest.skip('a shell script that asks with curl')
    shutil.copytree(EXAMPLES / 'fundus', tmp_path / 'examples' / 'fundus', ignore=shutil.ignore_patterns('__pycache__', '*.npz'))
    (tmp_path / 'examples' / 'fundus' / 'tool.limits.json').write_text('{}', encoding='utf-8')
    (tmp_path / 'model.py').write_text(MODEL, encoding='utf-8')
    (tmp_path / 'page.py').write_text(PAGE, encoding='utf-8')
    programs, log = tmp_path / 'bin', tmp_path / 'log'
    programs.mkdir()
    for name, text in {'llama-server': 'exec "%s" "%s" "%s" "$@"' % (sys.executable, tmp_path / 'model.py', log), 'caffeinate': 'exit 0', 'cloudflared': 'exit 0',
                       'python': 'exec "%s" "$@"' % sys.executable,
                       'medgemma-tools': 'exec "%s" "%s" "%s" "$@"' % (sys.executable, tmp_path / 'page.py', log)}.items():
        (programs / name).write_text('#!/bin/sh\n%s\n' % text, encoding='utf-8')
        (programs / name).chmod(0o755)
    # nothing but the stand-ins and the system: were one broken, the real program further on in the PATH would load a model or go online
    env = dict(os.environ, PATH='%s:/usr/bin:/bin' % programs, FUNDUS_DR=str(tmp_path))

    def begin(*more, **other):
        def as_in_a_terminal():                                              # tests that run in the background ignore Ctrl-C, and the script would inherit that
            for name in ('SIGHUP', 'SIGINT', 'SIGQUIT', 'SIGTERM'):
                signal.signal(getattr(signal, name), signal.SIG_DFL)
        return subprocess.Popen(['sh', str(tmp_path / 'examples' / 'fundus' / 'online.sh')] + list(more), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8',
                                env=dict(env, **other), cwd=str(tmp_path.parent), preexec_fn=as_in_a_terminal)

    def end(script):
        """waits for its end -> (its status, what it said of a problem, the lines its programs wrote)"""
        problem = script.communicate(timeout=60)[1]
        return script.returncode, problem, log.read_text(encoding='utf-8').splitlines() if log.exists() else []

    def start(*more, **other):
        return end(begin(*more, **other))
    start.begin, start.end = begin, end
    return start, log


def test_the_page_starts_when_the_model_is_there_and_both_end_together(online):
    start, _ = online
    status, problem, lines = start('--port', '8123')
    assert status == 0, problem
    model, page, answer, end = lines
    port = model.split('--port ')[1].split()[0]
    assert '-hf ggml-org/medgemma-2-E4B-it-GGUF:Q4_K_M' in model and '--cors-origins localhost' in model
    assert page == ('page phone --tool examples/fundus/tool.yaml --require-validated --second-try --online --llm server --url http://127.0.0.1:%s/v1 '
                    '--model medgemma-2-E4B-it --port 8123' % port)
    assert (answer, end) == ('{"status":"ok"}', 'model stopped')             # not while it was loading; and it does not stay behind


def test_the_network_that_marks_lesions_is_asked_too_where_its_weights_are(online, tmp_path):
    start, log = online
    (tmp_path / 'lesions.pt').touch()                                        # fallback 4-class Bayesian card when pretrained file is absent
    status, problem, lines = start()
    assert status == 0, problem
    assert lines[1].startswith('page phone --tool examples/fundus/lesions_bayesian.yaml --triage-first --tool examples/fundus/tool.yaml --require-validated --second-try --online ')
    log.unlink()
    (tmp_path / 'fundus_lesions_pretrained.safetensors').touch()             # default pretrained binary localizer takes precedence
    status, problem, lines = start()
    assert status == 0, problem
    assert lines[1].startswith('page phone --tool examples/fundus/lesions.yaml --triage-first --tool examples/fundus/tool.yaml --require-validated --second-try --online ')


def staying(online, **other):
    """the script with a page that stays, at the moment both are up -> (the script, the address of the model)"""
    start, log = online
    script = start.begin(STAYS='1', **other)
    lines = lambda: log.read_text(encoding='utf-8').splitlines() if log.exists() else []  # noqa: E731
    if soon(lambda: 'page stays' in lines()):
        return script, lines()[1].split('--url ')[1].split('/v1')[0]
    script.kill()
    pytest.fail('the page did not start: %s' % lines())


def test_the_page_ends_with_the_model(online):
    # a proxy for everything, as in a hospital, and nobody at its address: the script asks the model directly
    script, model = staying(online, http_proxy='http://127.0.0.1:9', no_proxy='', NO_PROXY='')
    with pytest.raises(OSError):
        urllib.request.build_opener(urllib.request.ProxyHandler({})).open(model + '/die', timeout=10)
    status, problem, lines = online[0].end(script)
    assert status == 1 and 'MedGemma 2 has stopped, and the page ends with it.' in problem and lines[-1] == 'page stopped'      # not a page that takes images nobody reads


@pytest.mark.parametrize('how', ['TERM', 'HUP', 'INT', 'QUIT'], ids=['kill', 'its window is closed', 'Ctrl-C', 'Ctrl-backslash'])
def test_stopped_from_outside_the_script_leaves_nothing_behind(online, how):
    script, _ = staying(online)
    script.send_signal(getattr(signal, 'SIG' + how))                         # to the script alone: page and model have to be ended by it
    status, _, lines = online[0].end(script)
    assert status == 1 and sorted(lines[-2:]) == ['model stopped', 'page stopped']


def test_no_page_without_the_model(online):
    start, log = online
    Path(str(log) + '.fails').touch()
    status, problem, lines = start()
    assert status == 1 and 'MedGemma 2 did not start.' in problem and [line.split()[0] for line in lines] == ['model']


def test_what_is_missing_is_said_before_the_model_is_started(online, tmp_path):
    start, _ = online
    status, problem, lines = start(FUNDUS_DR='')
    assert status != 0 and 'FUNDUS_DR' in problem and 'the folder of the weights' in problem and not lines
    (tmp_path / 'bin' / 'medgemma-tools').unlink()
    status, problem, lines = start(PATH=str(tmp_path / 'bin') + ':/usr/bin:/bin')            # as in a terminal without the Python environment
    assert status == 1 and 'The program medgemma-tools is not found.' in problem and not lines


def test_the_readme_starts_the_model_as_the_script_does():
    def flags(text):
        words = text.replace('\\\n', ' ').split('llama-server -hf ', 1)[1].split('\n')[0].split()
        return {tuple(w for w in words[i:i + 2] if not w.startswith('-') or w == words[i]) for i in range(len(words)) if words[i].startswith('-')}
    readme, script = flags((ROOT / 'README.md').read_text(encoding='utf-8')), flags((EXAMPLES / 'fundus' / 'online.sh').read_text(encoding='utf-8'))
    assert readme - {('--port', '8080')} == script - {('--port', '"$port"'), ('-lv', '2')} and ('--image-max-tokens', '1120') in readme
