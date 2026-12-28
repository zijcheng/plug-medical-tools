"""The examples run as they stand, and say what the README says they say."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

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
