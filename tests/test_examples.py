"""The examples run as they stand, and say what the README says they say."""
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, 'examples')


def run(*command, **more):
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, 'src') + os.pathsep + os.environ.get('PYTHONPATH', ''), OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    done = subprocess.run([sys.executable] + list(command), capture_output=True, text=True, timeout=900, env=env, **more)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


def test_quickstart():
    out = run(os.path.join(EXAMPLES, '01_quickstart.py')).splitlines()
    assert out[0].startswith('validated limits') and [line.split()[0] for line in out[2:]] == ['dark', 'grey', 'bright']
    assert 'report' in out[2] and 'present' not in out[2] and 'refer' in out[3] and 'report present: pneumonia' in out[4]


def test_several_tools():
    out = run(os.path.join(EXAMPLES, '04_multiple_tools.py'))
    assert 'No Finding' not in out and out.count('limits by') == 4
    lines = [line for line in out.splitlines() if '->' in line]
    assert 'report present: Effusion' in lines[0] and 'report present: Atrial fibrillation' in lines[1] and 'refer' in lines[2]
    assert 'Effusion present, Cardiomegaly refer, Pneumothorax absent, Atrial fibrillation absent' in out


def test_pytorch_classifier():
    pytest.importorskip('torch')
    out = run(os.path.join(EXAMPLES, '02_pytorch_classifier.py')).splitlines()
    assert out[0].startswith('deterministic') and 'by probability' in out[0] and out[1].startswith('MC dropout') and 'by interval' in out[1]
    numbers = lambda line: [int(word) for word in line.replace(',', ' ').replace(';', ' ').split() if word.isdigit()]  # noqa: E731
    (_, out_obedient, wrong_obedient, alone_obedient), (_, out_reckless, wrong_reckless, alone_reckless) = numbers(out[2]), numbers(out[3])
    assert alone_reckless > 300 and alone_obedient < 40                 # by itself the reckless model calls every case with a spot free of it ...
    assert wrong_reckless <= wrong_obedient and out_reckless < out_obedient             # ... and with the guard only what the rule lets out goes out


def test_bayesian_continual_learning():
    pytest.importorskip('torch')
    out = run(os.path.join(EXAMPLES, '03_bayesian_continual_learning.py'))
    assert 'after stage 2 (trained on A, then B) the limits of stage 1 are refused' in out and '"version": "stage 1"' in out and 'calibrate again' in out
    assert 'limits set again, on validation cases of A and B' in out and "'interval_95'" in out and 'from a hospital the network was trained on: True' in out


def test_a_card_on_the_command_line(tmp_path):
    pytest.importorskip('torch')
    # the walk-through of examples/make_toy_cases.py, in a copy of the examples so that nothing is written into the repository
    examples = tmp_path / 'examples'
    shutil.copytree(EXAMPLES, examples, ignore=shutil.ignore_patterns('toy_cases', '__pycache__', '*.limits.json'))
    card, cases = str(examples / 'cards' / 'spot_classifier.yaml'), examples / 'toy_cases'
    assert 'validation.csv (600 cases)' in run(str(examples / 'make_toy_cases.py'))
    out = run('-m', 'medgemma_tools.cli', 'calibrate', card, '--cases', str(cases / 'validation.csv'))
    assert '600 validation cases (one per person), 20 passes per case' in out and (examples / 'cards' / 'spot_classifier.limits.json').exists()
    out = run('-m', 'medgemma_tools.cli', 'run', '--tool', card, '--image', str(cases / 'images' / 'test_0.png'), '--llm', 'mock')
    assert 'find_spot / spot: probability' in out and ('REPORT without a doctor' in out or 'REFER: a doctor reads' in out)
    out = run('-m', 'medgemma_tools.cli', 'evaluate', '--tool', card, '--cases', str(cases / 'test.csv'), '--out', str(cases / 'results.jsonl'), '--llm', 'mock')
    assert '200 cases:' in out and 'guarded' in out and (cases / 'results.csv').exists()


def test_the_medgemma_example_is_at_least_sound_python():
    # it needs a GPU and the model, so here it is only compiled; tests/real_model runs the model itself
    compile(open(os.path.join(EXAMPLES, '05_medgemma2.py')).read(), '05_medgemma2.py', 'exec')
