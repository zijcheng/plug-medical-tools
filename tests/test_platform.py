"""The same files on Windows, macOS and Linux: text is UTF-8 whatever the system's own encoding is, paths are built
for the system that runs, and nothing leans on a Unix shell.

Two kinds of test. The source is read and checked (every file opened as text names its encoding, no path or command
of one system). And the package is run in a process whose own encoding is ASCII, where a file opened without
`encoding=` fails on Linux as it would on a Windows machine."""
import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from medgemma_tools.cards import limits_path, within
from medgemma_tools.cli import main

ROOT = Path(__file__).resolve().parent.parent
ONE_SYSTEM = re.compile(r'(?<![\w.:/-])/(?:tmp|home|SAN|Users|mnt|var|usr)/')       # a path that exists on one kind of machine only


# ------------------------------------------------------------------ the source, read
def audit(source):
    """[(line, what)] for everything in a piece of Python that works on one system only"""
    found = [(source.count('\n', 0, m.start()) + 1, 'a path of one system') for m in ONE_SYSTEM.finditer(source)]
    value = lambda node: node.value if isinstance(node, ast.Constant) else None  # noqa: E731
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        f, keywords = node.func, {k.arg: k.value for k in node.keywords}
        name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ''
        if isinstance(f, ast.Name) and name == 'open':
            mode = value(node.args[1]) if len(node.args) > 1 else value(keywords['mode']) if 'mode' in keywords else 'r'
            if not (isinstance(mode, str) and 'b' in mode) and 'encoding' not in keywords:
                found.append((node.lineno, 'a text file opened without its encoding'))
        if isinstance(f, ast.Attribute) and name in ('read_text', 'write_text') and 'encoding' not in keywords:
            found.append((node.lineno, 'a text file read or written without its encoding'))
        if (value(keywords.get('text')) or value(keywords.get('universal_newlines'))) and 'encoding' not in keywords:
            found.append((node.lineno, "another program's output read without its encoding"))
        if value(keywords.get('shell')) or (isinstance(f, ast.Attribute) and name in ('system', 'popen') and getattr(f.value, 'id', '') == 'os'):
            found.append((node.lineno, 'a command handed to a shell'))
    return sorted(found)


def sources():
    """(name, Python text) of every file of the package, the examples, the tests and the notebooks"""
    for folder in ('src', 'examples', 'tests', 'notebooks'):
        for path in sorted((ROOT / folder).rglob('*')):
            if '__pycache__' in path.parts or path.suffix not in ('.py', '.ipynb'):
                continue
            text = path.read_text(encoding='utf-8')
            if path.suffix == '.ipynb':                                          # the code cells, without the lines that are commands of the notebook
                cells = [''.join(c['source']) for c in json.loads(text)['cells'] if c['cell_type'] == 'code']
                text = '\n'.join(line for cell in cells for line in cell.splitlines() if not line.lstrip().startswith(('%', '!')))
            yield str(path.relative_to(ROOT)), text


def test_the_audit_finds_what_it_is_there_to_find():
    bad = '\n'.join([
        "open('a')",                                                 # 1: text, no encoding
        "open('a', 'rb')",                                           #    bytes: nothing to name
        "open('a', 'w', encoding='utf-8')",
        "p.read_text()",                                             # 4
        "p.write_text('x', encoding='utf-8')",
        "subprocess.run(c, text=True)",                              # 6
        "subprocess.run(c, text=True, encoding='utf-8')",
        "os.system('ls')",                                           # 8
        "subprocess.run(c, shell=True)",                             # 9
        "x = '/" + "tmp/out'",                                       # 10 (written in two parts, so that this file passes its own check)
        "y = 'https://example.org/usr/share'",                       #    part of an address, not a path
        "open(p, mode)",                                             # 12: the mode is not known to be bytes
        "Image.open(p)",                                             #    not the built-in open
    ])
    assert [line for line, _ in audit(bad)] == [1, 4, 6, 8, 9, 10, 12]


def test_no_file_leans_on_one_system():
    files = dict(sources())
    assert len(files) > 20 and 'src/medgemma_tools/cli.py'.replace('/', os.sep) in files and any(name.endswith('.ipynb') for name in files)
    found = {name: audit(text) for name, text in files.items()}
    assert not any(found.values()), {name: f for name, f in found.items() if f}


# ------------------------------------------------------------------ paths
def test_paths_of_a_card_are_built_for_the_system_that_runs(tmp_path):
    card = {'folder': str(tmp_path), 'file': str(tmp_path / 'my.card.yaml')}
    assert within(card, 'weights/stage 3.pt') == str(tmp_path / 'weights' / 'stage 3.pt')        # written with / in the card, on every system
    assert within(card, str(tmp_path / 'elsewhere' / 'w.pt')) == str(tmp_path / 'elsewhere' / 'w.pt')       # from the root: as it is
    assert limits_path(card) == str(tmp_path / 'my.card.limits.json')
    assert limits_path(dict(card, limits='out/limits.json')) == str(tmp_path / 'out' / 'limits.json')


CARD = """name: find_lesion
description: Liest ein Bild (Größe beliebig).
labels: ["%s"]
loader: brightness:load
"""
LOADER = "import numpy as np\n\n\ndef load():\n    return lambda image: [np.asarray(image).mean() / 255]\n"


def test_a_folder_with_a_space_and_letters_of_other_alphabets(tmp_path, capsys):
    folder = tmp_path / 'Übung 肺 1'
    folder.mkdir()
    (folder / 'brightness_here.py').write_text(LOADER, encoding='utf-8')
    (folder / 'card.yaml').write_text((CARD % 'Läsion 肺').replace('brightness:', 'brightness_here:'), encoding='utf-8')
    Image.new('L', (4, 4), 230).save(folder / 'bright.png')
    with pytest.warns(UserWarning, match='no limits for find_lesion'):           # a tool without limits: said, and the case still runs
        main(['run', '--tool', str(folder / 'card.yaml'), '--image', str(folder / 'bright.png'), '--llm', 'mock', '--case-id', 'Fall-ä'])
    out = capsys.readouterr().out                                                # 230 / 255 = 0.902; no limits: the model's word, present from 0.5
    assert 'Case Fall-ä: Reported: Läsion 肺' in out and 'Läsion 肺: No limits. Probability 0.902, one pass: no interval.' in out


# ------------------------------------------------------------------ a system whose own encoding is not UTF-8
ROUND_TRIP = '''
import json
import locale
import sys
from pathlib import Path

from PIL import Image

from medgemma_tools import Agent, MockLLM, tool_from_card
from medgemma_tools import evaluate as E
from medgemma_tools.cli import main, read_cases

folder, finding, person = Path(sys.argv[1]), 'Läsion 肺', 'Zoë β'
print('encoding of this system:', locale.getpreferredencoding(False))

# A card, a table of cases and limits as an editor or a spreadsheet program writes them: UTF-8, the table with the mark put first.
(folder / 'brightness.py').write_bytes(%(loader)r.encode('utf-8'))
(folder / 'card.yaml').write_bytes((%(card)r %% finding).encode('utf-8'))
Image.new('L', (4, 4), 230).save(folder / 'bright.png')                         # 230 / 255 = 0.902
Image.new('L', (4, 4), 10).save(folder / 'dark.png')                            # 10 / 255 = 0.039
table = 'id,image,person,%%s\\nFall-ä,bright.png,%%s,1\\nFall-b,bright.png,P 2,1\\nFall-c,dark.png,P 3,0\\nFall-d,dark.png,P 4,0\\n' %% (finding, person)
(folder / 'cases.csv').write_bytes(('\\ufeff' + table).encode('utf-8'))

tool = tool_from_card(folder / 'card.yaml')
assert tool.labels == [finding] and tool.description == 'Liest ein Bild (Größe beliebig).', (tool.labels, tool.description)
tool.set_limits(absent_below=0.1, present_above=0.8)
(folder / 'card.limits.json').write_bytes(json.dumps(tool.limits, ensure_ascii=False).encode('utf-8'))
tool = tool_from_card(folder / 'card.yaml')                                      # finds the limits next to the card
assert tool.limits['findings'][finding]['limits'] == {'probability': [0.1, 0.8]}, tool.limits
tool.save_limits(folder / 'again.json')
assert tool.load_limits(folder / 'again.json') == tool.limits

cases = list(read_cases(folder / 'cases.csv', [tool]))
assert [(c['id'], c['person'], c['y']) for c in cases] == [('Fall-ä', person, {finding: 1.0}), ('Fall-b', 'P 2', {finding: 1.0}),
                                                           ('Fall-c', 'P 3', {finding: 0.0}), ('Fall-d', 'P 4', {finding: 0.0})], cases

records = Agent(MockLLM(), [tool]).run_dataset(cases, out=str(folder / 'results.jsonl'))
assert [r['id'] for r in records] == ['Fall-ä', 'Fall-b', 'Fall-c', 'Fall-d']
(folder / 'plain.jsonl').write_bytes('\\n'.join(json.dumps(r, ensure_ascii=False) for r in records).encode('utf-8'))      # as another program may write it
assert E.read(folder / 'plain.jsonl') == E.read(folder / 'results.jsonl')

# The command line prints the names. A console that cannot show a letter gets it in escaped form; the command does not stop.
main(['score', str(folder / 'results.jsonl')])
assert finding in (folder / 'results.csv').read_bytes().decode('utf-8')
main(['run', '--tool', str(folder / 'card.yaml'), '--image', str(folder / 'bright.png'), '--llm', 'mock'])
print('round trip done')
'''


def test_text_files_are_utf8_whatever_the_systems_own_encoding(tmp_path):
    work = tmp_path / 'my cases'
    work.mkdir()
    script = tmp_path / 'round_trip.py'
    script.write_text(ROUND_TRIP % dict(loader=LOADER, card=CARD), encoding='utf-8')
    # a process whose own encoding is ASCII (Linux) or the code page of the machine (Windows), not UTF-8
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src') + os.pathsep + os.environ.get('PYTHONPATH', ''), LC_ALL='C', LANG='C', PYTHONUTF8='0',
               PYTHONCOERCECLOCALE='0', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1')
    env.pop('PYTHONIOENCODING', None)
    done = subprocess.run([sys.executable, str(script), str(work)], capture_output=True, env=env, timeout=900)
    said = done.stdout.decode('utf-8', 'replace') + done.stderr.decode('utf-8', 'replace')
    assert done.returncode == 0, said
    assert b'round trip done' in done.stdout and b'Reported: L' in done.stdout and b'4 cases: 4 reported without a doctor, 0 referred' in done.stdout, said


# ------------------------------------------------------------------ what is installed
def test_the_package_offers_these_names_and_is_this_version():
    import medgemma_tools
    assert sorted(medgemma_tools.__all__) == ['Agent', 'ClassifierTool', 'MedGemma', 'MedicalTool', 'MockLLM', 'OpenAIServer', 'SegmentationPredictor', 'SegmentationTool',
                                              'medical_tool', 'result_card', 'result_text', 'show', 'tool_from_card']
    assert all(callable(getattr(medgemma_tools, name)) for name in medgemma_tools.__all__)
    project = (ROOT / 'pyproject.toml').read_text(encoding='utf-8')
    assert 'version = "%s"' % medgemma_tools.__version__ in project and 'medgemma-tools = "medgemma_tools.cli:main"' in project      # the command, on every system


# ------------------------------------------------------------------ the steps in docs/install.md
def test_the_page_on_the_package_gives_the_steps_for_each_system():
    text = (ROOT / 'docs' / 'install.md').read_text(encoding='utf-8')
    blocks = {name: text.split('**%s**' % name)[1].split('```')[1] for name in ('macOS', 'Windows (PowerShell)', 'Google Colab')}
    assert 'source .venv/bin/activate' in blocks['macOS'] and 'pip install' in blocks['macOS']
    windows = blocks['Windows (PowerShell)']                                     # PowerShell's own way to start the environment; no Unix shell words
    assert '.venv\\Scripts\\Activate.ps1' in windows and 'pip install' in windows
    assert not re.search(r'\bsource\b|\bexport\b|\$\(|&&|\\$', windows, re.M)
    assert 'pip install' in blocks['Google Colab'] and not ONE_SYSTEM.search(text)
