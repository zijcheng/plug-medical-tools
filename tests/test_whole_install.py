"""The whole install, as on a person's laptop: the line of the README fetches the two scripts, they fetch everything else over the
internet, and the icon they make is clicked. Then the app is updated from its page and ended.

GitHub's page is played by a server on this machine that hands out this checkout. All the rest is real, but for MedGemma 2: in its
place lie empty files of its size, and a small program that listens like llama.cpp. MEDGEMMA_TOOLS_WHOLE=1 fetches it too (6.2 GB)
and has it read a practice picture, which takes those with 16 GB of memory six to seven minutes; the Macs there have only 7 GB.

On the machines of GitHub only (.github/workflows/tests.yml): they are new each time, and no laptop is changed.
"""
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import pytest

from medgemma_tools import install as I  # noqa: E741
from medgemma_tools.phone import Server
from test_app import ask, llama

pytestmark = pytest.mark.skipif(not os.environ.get('GITHUB_ACTIONS'), reason='it fetches some hundred MB and makes an icon: on the machines of GitHub only')
ROOT = Path(__file__).resolve().parent.parent
WHOLE = bool(os.environ.get('MEDGEMMA_TOOLS_WHOLE'))
WINDOWS = os.name == 'nt'


def git(*what):
    """as GitHub has the files: with the line ends of the repository, whatever this machine makes of them"""
    return subprocess.run(['git', '-c', 'core.autocrlf=false', '-c', 'user.name=test', '-c', 'user.email=test@localhost', *what], cwd=ROOT, capture_output=True, check=True).stdout


class Laptop:
    def __init__(self, folder):
        self.home, self.apps, self.data = folder / 'medgemma-tools', folder / 'apps', folder / 'data'
        self.commit = git('rev-parse', 'HEAD').decode().strip()
        laptop = self

        class Page(BaseHTTPRequestHandler):
            def do_GET(self):
                name = self.path.strip('/')
                kind = {'main.zip': 'zip', 'main.tar.gz': 'tar.gz'}.get(name)
                body = git('archive', '--format=' + kind, '--prefix=plug-medical-tools-main/', laptop.commit) if kind else git('show', 'HEAD:' + name)
                self.send_response(200)
                self.send_header('Content-Type', 'application/octet-stream' if kind else 'text/plain; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass
        self.server = Server(('127.0.0.1', 0), Page)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.address = 'http://127.0.0.1:%d/' % self.server.server_address[1]
        self.env = dict({k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}, MEDGEMMA_TOOLS_HOME=str(self.home), MEDGEMMA_TOOLS_APPS=str(self.apps), XDG_DATA_HOME=str(self.data),
                        MEDGEMMA_TOOLS_FILES=self.address + 'main.tar.gz')

    def line(self, options, shell='powershell'):
        """the line of the README, in the shell it is written for. Returns what it said"""
        if WINDOWS:                                                          # both PowerShells: the one of every Windows, and the newer one
            command = [shell, '-NoProfile', '-Command', '& ([scriptblock]::Create((irm %sinstall.ps1))) %s' % (self.address, options)]
        else:
            command = ['sh', '-c', 'curl -fsSL %sinstall.sh | sh -s -- %s' % (self.address, options)]
        env = dict(self.env, MEDGEMMA_TOOLS_FILES=self.address + ('main.zip' if WINDOWS else 'main.tar.gz'))
        done = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, encoding='utf-8', errors='replace')
        return done.stdout

    def click(self):
        """what a click on the icon does"""
        if WINDOWS:
            before, os.environ['MEDGEMMA_TOOLS_FILES'] = dict(os.environ), self.env['MEDGEMMA_TOOLS_FILES']
            try:
                os.startfile(str(self.icon()))
            finally:
                os.environ.clear()
                os.environ.update(before)
        elif sys.platform == 'darwin':
            subprocess.run(['open', str(self.icon())], env=self.env, check=True)
        else:
            start = re.search('^Exec=(.*)$', self.icon().read_text(encoding='utf-8'), re.M).group(1)
            with open(self.home / 'window.txt', 'ab') as window:
                subprocess.Popen(shlex.split(start), env=self.env, stdin=subprocess.DEVNULL, stdout=window, stderr=subprocess.STDOUT)

    def icon(self):
        if WINDOWS:
            desktop = subprocess.run(['powershell', '-NoProfile', '-Command', "[Environment]::GetFolderPath('Desktop')"], stdout=subprocess.PIPE, encoding='utf-8', check=True).stdout.strip()
            return Path(desktop) / (I.NAME + '.lnk')
        return self.apps / (I.NAME + '.app') if sys.platform == 'darwin' else self.data / 'applications' / 'plug-medical-tools.desktop'

    def page(self, wait=120, holds='Put the image here'):
        """(the address of the page, what is on it), once that is there"""
        until, last = time.monotonic() + wait, None
        while time.monotonic() < until:
            address = I.read(self.home / 'running.json').get('address')
            try:
                last = ask(address)[2] if address else last
                if address and holds in last:
                    return address, last
            except OSError:
                pass
            time.sleep(0.5)
        raise AssertionError('no page with %r after %d s. %s' % (holds, wait, self.said()))

    def said(self):
        """what the app and the installer wrote, for whoever reads why a test failed"""
        names = ('problem.txt', 'update.txt', 'update.log', 'app.log', 'window.txt', 'medgemma.log', 'settings.json', 'running.json', 'engine.json')
        return '\n'.join('--- %s\n%s' % (name, (self.home / name).read_text(encoding='utf-8', errors='replace')[-3000:]) for name in names if (self.home / name).is_file())

    def app(self, *options):
        program = I.python_of(self.home).with_name('medgemma-tools' + ('.exe' if WINDOWS else ''))
        return subprocess.run([str(program), 'app', *options], env=self.env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8', errors='replace').stdout


@pytest.fixture(scope='module')
def laptop(tmp_path_factory):
    laptop = Laptop(tmp_path_factory.mktemp('Zoë S'))                        # a user whose name has a space and a letter that not every program takes
    if not WHOLE:
        (laptop.home / 'models').mkdir(parents=True)
        for name, size, sha256 in I.MODEL.values():
            file = laptop.home / 'models' / name
            with open(file, 'wb') as f:
                f.truncate(size)
            file.with_name(name + '.checked').write_text('%s %d %d' % (sha256, size, file.stat().st_mtime_ns), encoding='utf-8')
    yield laptop
    if I.python_of(laptop.home).exists():
        laptop.app('--stop')
    laptop.server.shutdown()


def tell(capsys, *what):
    """into the log of the run, also where all is well. That log takes no more than the letters of the system's own code page"""
    with capsys.disabled():
        print(*(str(w).encode('ascii', 'replace').decode() for w in what), flush=True)


def test_the_line_of_the_readme_installs_everything(laptop, capsys):
    began = time.monotonic()
    said = laptop.line('--anyway --no-start')
    tell(capsys, '\n%s\n(%.0f s)' % (said, time.monotonic() - began))
    assert 'Ready after' in said and 'could not' not in said and 'Note:' not in said, said + laptop.said()
    settings = I.read(laptop.home / 'settings.json')
    assert settings['version'][0] == laptop.commit and Path(settings['tool']).parent.name == 'practice'
    assert all(Path(settings[name]).is_file() for name in ('engine', 'model', 'eyes', 'tool')) and laptop.icon().exists()
    assert sorted(p.stem for p in (laptop.home / 'practice' / 'examples').iterdir()) == ['clear spot', 'hard to tell', 'no spot']
    left = sorted(p.name for p in laptop.home.iterdir() if p.name.startswith(('new.', 'cache', 'source.new', 'eye')))
    assert not left, left


def test_the_same_line_again_is_quick_and_leaves_all_as_it_was(laptop, capsys):
    key, began = I.read(laptop.home / 'settings.json')['key'], time.monotonic()
    said = laptop.line('--no-start', 'pwsh')                                 # where it is installed, the memory is not asked about again
    tell(capsys, '\n(again: %.0f s)' % (time.monotonic() - began))
    assert 'Ready after' in said and 'Note:' not in said and I.read(laptop.home / 'settings.json')['key'] == key, said


def test_the_icon_starts_the_app_and_its_page_updates_and_ends_it(laptop, capsys, tmp_path):
    if not WHOLE:
        I.write(laptop.home / 'settings.json', dict(I.read(laptop.home / 'settings.json'), engine=llama(tmp_path, 'answers')))
    began = time.monotonic()
    laptop.click()
    address, page = laptop.page(holds='Version %s' % laptop.commit[:7])
    tell(capsys, '\n(from the click to the page: %.0f s)' % (time.monotonic() - began))
    assert all(name in page for name in ('clear spot', 'hard to tell', 'no spot', 'This is the practice classifier.'))
    first = I.read(laptop.home / 'engine.json')['app']
    laptop.click()                                                           # it is only shown again
    time.sleep(8)
    assert I.read(laptop.home / 'engine.json')['app'] == first and laptop.page()[0] == address
    assert ask(address + 'update', 'PUT', b'')[2] == 'This is the newest version.'
    if WHOLE:
        read_a_picture(laptop, address, capsys)

    laptop.commit = git('commit-tree', 'HEAD^{tree}', '-p', 'HEAD', '-m', 'a newer version').decode().strip()
    began = time.monotonic()
    assert 'A newer version is there' in ask(address + 'update', 'PUT', b'')[2]
    while I.read(laptop.home / 'settings.json').get('version', [''])[0] != laptop.commit:
        assert time.monotonic() - began < 300, laptop.said()
        time.sleep(0.5)
    if WHOLE:
        laptop.page(holds='Version %s' % laptop.commit[:7])
        assert 'has been ended' in laptop.app('--stop')
    while not WHOLE and 'MedGemma 2 has stopped.' not in laptop.said():      # it came with the real llama.cpp, which does not take an empty file for MedGemma 2
        assert time.monotonic() - began < 400, laptop.said()
        time.sleep(0.5)
    tell(capsys, '\n(updated from the page: %.0f s)' % (time.monotonic() - began))
    assert 'not running' in laptop.app('--stop') and not (laptop.home / 'update.txt').exists(), laptop.said()


def read_a_picture(laptop, address, capsys):
    """the clear spot, by the real MedGemma"""
    began = time.monotonic()
    while 'MedGemma 2 is starting' in ask(address)[2]:
        assert time.monotonic() - began < 900, laptop.said()
        time.sleep(2)
    tell(capsys, '\n(MedGemma 2 was there after %.0f s)' % (time.monotonic() - began))
    import http.client
    connection = http.client.HTTPConnection('127.0.0.1', int(re.search(r':(\d+)/', address).group(1)), timeout=60)
    connection.request('PUT', '/' + address.split('/', 3)[3] + 'example/0', body=b'')
    case = address.split('/', 3)[0] + '//' + address.split('/')[2] + connection.getresponse().getheader('Location')
    began = time.monotonic()
    while True:
        page = ask(case)[2]
        assert 'could not be read' not in page, page.split('</style>')[-1][:3000] + laptop.said()
        if '>Report<' in page:
            break
        assert time.monotonic() - began < 5400 and I.read(laptop.home / 'running.json'), laptop.said()
        time.sleep(10)
    text = re.sub(r'\s*\n\s*', '\n', re.sub('<[^>]+>', '\n', page.split('</style>')[-1]))
    tell(capsys, '\n(read in %.0f s)\n%s' % (time.monotonic() - began, text[:3000]))
    assert 'Reported: spot' in page or 'Referred to a doctor' in page
