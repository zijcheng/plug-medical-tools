"""The Colab notebook: sound as a file, opened by the badge in the README, and its CPU cells run as they stand."""
import json
import re
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / 'notebooks' / 'quickstart_colab.ipynb'
REPOSITORY = 'https://github.com/zijcheng/plug-medical-tools'
COLAB = 'https://colab.research.google.com/github/zijcheng/plug-medical-tools/blob/main/notebooks/quickstart_colab.ipynb'


@pytest.fixture(scope='module')
def cells():
    return json.loads(PATH.read_text(encoding='utf-8'))['cells']


def text(cell):
    return ''.join(cell['source'])


def code(cells, *tags):
    """the code cells that carry exactly these tags (none: the cells that run anywhere)"""
    return [text(c) for c in cells if c['cell_type'] == 'code' and set(c['metadata'].get('tags', [])) == set(tags)]


def python(cell):
    """a cell without the lines that are commands of the notebook (%pip ...)"""
    return '\n'.join(line for line in cell.splitlines() if not line.lstrip().startswith(('%', '!')))


def test_the_file_is_a_notebook_that_jupyter_and_colab_open(cells):
    notebook = json.loads(PATH.read_text(encoding='utf-8'))
    assert (notebook['nbformat'], notebook['nbformat_minor']) == (4, 5) and notebook['metadata']['kernelspec']['name'] == 'python3'
    names = [c['id'] for c in cells]
    assert len(set(names)) == len(names) and all(re.fullmatch(r'[A-Za-z0-9_-]{1,64}', name) for name in names)
    for c in cells:
        assert c['cell_type'] in ('markdown', 'code') and isinstance(c['metadata'], dict) and text(c).strip()
        assert all(isinstance(line, str) for line in c['source']) and all(line.endswith('\n') for line in c['source'][:-1])
        if c['cell_type'] == 'code':                                             # nothing that was run is stored: no outputs, no pictures
            assert c['outputs'] == [] and c['execution_count'] is None
        else:
            assert 'outputs' not in c and 'execution_count' not in c
    assert 4 <= len([c for c in cells if c['cell_type'] == 'code']) <= 8         # a few cells
    try:
        import nbformat
    except ImportError:
        return
    nbformat.validate(nbformat.reads(PATH.read_text(encoding='utf-8'), as_version=4))


def test_the_badge_in_the_readme_opens_this_notebook():
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    badge = '[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](%s)' % COLAB
    assert badge in readme.splitlines()[:5]                                      # near the top
    assert COLAB.split('/blob/main/')[1] == PATH.relative_to(ROOT).as_posix() and COLAB.split('/blob/main/')[0].endswith('github/zijcheng/plug-medical-tools')


def test_it_installs_the_package_and_holds_no_token(cells):
    first = next(c for c in cells if c['cell_type'] == 'code')
    assert first['metadata'].get('tags') == ['install'] and text(first) == '%%pip install -q "git+%s"' % REPOSITORY
    whole = PATH.read_text(encoding='utf-8')
    assert not re.search(r'hf_[A-Za-z0-9]{20,}', whole) and '26B' not in whole     # no token; the small model only


def test_the_part_for_a_gpu_logs_in_and_runs_medgemma(cells):
    install, run = code(cells, 'gpu')
    assert '%%pip install -q "medgemma-tools[medgemma] @ git+%s"' % REPOSITORY in install
    assert "userdata.get('HF_TOKEN')" in install and 'login(token=token)' in install and 'except ImportError' in install
    assert 'Agent(MedGemma(), [find_lesion])' in run and 'show(' in run
    for cell in (install, run):                                                  # they need a GPU and the model: here they are only compiled
        compile(python(cell), 'cell', 'exec')


def test_the_cpu_cells_run_and_end_as_the_notebook_says(cells, monkeypatch, capsys):
    shown = []                                                                   # what a notebook would draw: IPython replaced by a stand-in
    main, part = types.ModuleType('IPython'), types.ModuleType('IPython.display')
    main.get_ipython = lambda: type('Shell', (), {})()                           # Colab's kind of session
    part.HTML, part.display = (lambda page: page), shown.append
    monkeypatch.setitem(sys.modules, 'IPython', main)
    monkeypatch.setitem(sys.modules, 'IPython.display', part)
    space = {'__name__': '__main__'}
    with warnings.catch_warnings():
        for kind in (RuntimeWarning, UserWarning):                               # a warning would be shown to the reader: none is expected
            warnings.simplefilter('error', kind)
        for cell in code(cells):
            exec(compile(python(cell), 'cell', 'exec'), space)

    # the home-made classifier: a patch of 16 grey levels on black is 16 - 16 * 256 / 4096 = 15 brighter than the scan as a whole
    scan = np.zeros((64, 64))
    scan[24:40, 24:40] = 16
    assert space['contrast'](scan) == 15 and space['find_lesion'].samples({'image': scan}).shape == (20, 1)

    (line,) = capsys.readouterr().out.splitlines()                               # the one line the notebook prints: the limits
    low, high = (float(v) for v in re.fullmatch(r'Absent if the 95 % interval stays at or below (0\.\d+), present at or above (0\.\d+)\. '
                                                r'In between, a doctor reads\.', line).groups())
    assert 0.01 < low < 0.5 < high < 0.99                                        # limits inside the scale: the made-up problem is no trivial one

    part_of = lambda name, card: re.search(r'<div class="mgt-%s">(?:<svg.*?</svg><span>)?(.*?)</' % name, card).group(1)  # noqa: E731
    assert [(part_of('case', card), part_of('status', card)) for card in shown] == [
        ('Case clear', 'Reported: nothing found'), ('Case faint', 'Referred to a doctor'), ('Case marked', 'Reported: lesion'),
        ('Case marked', 'Referred to a doctor')]
    assert part_of('why', shown[3]) == 'Model and tool disagree.'                # the careless model against the guard
    assert all('<img class="mgt-thumb"' in card and 'Validated limits: ' in card for card in shown)
