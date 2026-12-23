"""The install on a laptop: what is fetched arrives whole or not at all, a second start goes on where the first one stopped, and a
laptop that cannot run the app is told so before anything large is fetched.

Nothing here goes to the internet: a server on this machine hands out the files, and breaks off when a test asks it to.
"""
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import pytest

from medgemma_tools import install as I  # noqa: E741
from medgemma_tools.phone import Server

ROOT = Path(__file__).resolve().parent.parent
DATA = bytes(range(256)) * 4096                                              # 1 MiB
SUM = hashlib.sha256(DATA).hexdigest()


@pytest.fixture(autouse=True)
def nothing_has_failed():
    I.STOP.clear()
    yield
    I.STOP.clear()


@pytest.fixture
def shop():
    """a server with DATA at every address but /none. .breaks: after how many bytes it hangs up, one number a request; .ranges: whether it can go on"""
    class Shop(BaseHTTPRequestHandler):
        def do_GET(self):
            server, start = self.server, 0
            asked = self.headers.get('Range')
            server.asked.append(asked)
            if self.path == '/none':
                return self.send_error(404)
            if asked and server.ranges:
                start = int(re.fullmatch(r'bytes=(\d+)-', asked).group(1))
            self.send_response(206 if start else 200)
            self.send_header('Content-Length', str(len(DATA) - start))
            self.end_headers()
            some = server.breaks.pop(0) if server.breaks else len(DATA)
            self.wfile.write(DATA[start:start + some])

        def log_message(self, *args):
            pass
    server = Server(('127.0.0.1', 0), Shop)
    server.asked, server.breaks, server.ranges, server.url = [], [], True, 'http://127.0.0.1:%d/file' % server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


# ------------------------------------------------------------------ what comes over the internet
def test_a_download_goes_on_where_the_connection_broke(shop, tmp_path):
    shop.breaks, came = [300_000, 0, 200_000], []
    I.fetch(shop.url, tmp_path / 'new' / 'file', len(DATA), SUM, came.append, pause=0)
    assert (tmp_path / 'new' / 'file').read_bytes() == DATA and os.listdir(tmp_path / 'new') == ['file']
    assert shop.asked == [None, 'bytes=300000-', 'bytes=300000-', 'bytes=500000-'] and sum(came) == len(DATA)      # nothing is fetched twice


def test_the_next_start_goes_on_from_the_part_that_is_there(shop, tmp_path):
    (tmp_path / 'file.part').write_bytes(DATA[:700_000])
    came = []
    I.fetch(shop.url, tmp_path / 'file', len(DATA), SUM, came.append)
    assert (tmp_path / 'file').read_bytes() == DATA and shop.asked == ['bytes=700000-'] and came[0] == 700_000 and sum(came) == len(DATA)


def test_a_server_that_cannot_go_on_starts_from_the_beginning(shop, tmp_path):
    shop.ranges, shop.breaks, came = False, [300_000], []
    I.fetch(shop.url, tmp_path / 'file', len(DATA), SUM, came.append, pause=0)
    assert (tmp_path / 'file').read_bytes() == DATA and sum(came) == len(DATA)


def test_a_file_that_is_not_the_published_one_is_thrown_away(shop, tmp_path):
    with pytest.raises(I.Stopped, match='checksum is another one'):
        I.fetch(shop.url, tmp_path / 'file', len(DATA), '0' * 64)
    assert os.listdir(tmp_path) == []


def test_an_address_that_is_gone_is_said_at_once_and_a_dead_line_after_a_few_tries(shop, tmp_path):
    with pytest.raises(I.Stopped, match='could not be fetched from 127.0.0.1.*The same line again goes on from here'):
        I.fetch(shop.url.replace('/file', '/none'), tmp_path / 'file', len(DATA), SUM, pause=60)
    assert len(shop.asked) == 1
    shop.breaks = [0] * 10
    with pytest.raises(I.Stopped, match='the connection ended early'):
        I.fetch(shop.url, tmp_path / 'file', len(DATA), SUM, tries=3, pause=0)
    assert len(shop.asked) == 1 + 4


def test_a_network_that_opens_https_is_named_and_not_asked_again(tmp_path, monkeypatch):
    tried = []

    def refuses(*args, **how):
        tried.append(args)
        raise I.urllib.error.URLError('[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate')
    monkeypatch.setattr(I.urllib.request, 'urlopen', refuses)
    why = 'Windows does not know the certificate' if os.name == 'nt' else 'This network opens https connections with a certificate of its own.*SSL_CERT_FILE='
    with pytest.raises(I.Stopped, match='from example.org. ' + why):
        I.fetch('https://example.org/file', tmp_path / 'file', 1, SUM, pause=60)
    assert len(tried) == 1


def test_what_is_to_be_typed_can_be_typed_on_that_system(monkeypatch):
    """PowerShell takes a path in quotes for a text unless & stands before it, and `irm ... | iex` takes no options"""
    home = Path('a folder')
    if os.name != 'nt':
        assert I.line_with('--anyway') == 'curl -fsSL https://raw.githubusercontent.com/zijcheng/plug-medical-tools/main/install.sh | sh -s -- --anyway'
        assert I.command_with(home, '--stop') == '"a folder/venv/bin/medgemma-tools" app --stop'
    with monkeypatch.context() as m:
        m.setattr(I.os, 'name', 'nt')
        typed = I.line_with('--anyway'), I.command_with(home, '--stop'), I.because('CERTIFICATE_VERIFY_FAILED')
    assert typed[0] == '& ([scriptblock]::Create((irm https://raw.githubusercontent.com/zijcheng/plug-medical-tools/main/install.ps1))) --anyway'
    assert typed[1].startswith('& "a folder') and typed[1].endswith('medgemma-tools.exe" app --stop') and 'once in the browser' in typed[2] and 'curl' not in typed[2]
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')                # and the README shows the same two lines
    assert typed[0].replace('--anyway', '--eye OWNER/NAME') in readme and I.SCRIPTS + '/install.sh | sh -s -- --eye OWNER/NAME' in readme


def test_what_a_virus_scanner_still_reads_is_renamed_a_moment_later(monkeypatch):
    class Read:
        times = 0

        def replace(self, new):
            self.times += 1
            if self.times < 3:
                raise PermissionError('in use')
            return new
    with monkeypatch.context() as m:
        m.setattr(I.os, 'name', 'posix')
        with pytest.raises(PermissionError):
            I.rename(Read(), 'new')                                          # elsewhere it means what it says
        m.setattr(I.os, 'name', 'nt')
        assert I.rename(Read(), 'new') == 'new'


def test_a_download_ends_when_another_part_has_failed(shop, tmp_path):
    I.STOP.set()
    with pytest.raises(I.Stopped, match='stopped'):
        I.fetch(shop.url, tmp_path / 'file', len(DATA), SUM)
    assert not (tmp_path / 'file').exists()


def test_a_checksum_is_worked_out_once(tmp_path, monkeypatch):
    path, worked = tmp_path / 'file', []
    path.write_bytes(DATA)
    real = I.checksum
    monkeypatch.setattr(I, 'checksum', lambda p: worked.append(p) or real(p))
    assert I.there(path, len(DATA), SUM) and I.there(path, len(DATA), SUM) and len(worked) == 1
    os.utime(path, ns=(1, 1))                                                # touched since: looked at again
    path.write_bytes(DATA[:-1] + b'x')
    assert not I.there(path, len(DATA), SUM) and len(worked) == 2
    assert not I.there(tmp_path / 'none', 1, SUM) and not I.there(path, 5, SUM) and len(worked) == 2


def cache_with(tmp_path, monkeypatch, data):
    monkeypatch.setenv('HF_HUB_CACHE', str(tmp_path / 'hub'))
    blob = tmp_path / 'hub' / ('models--' + I.REPOSITORY.replace('/', '--')) / 'snapshots' / 'abc' / 'model.gguf'
    blob.parent.mkdir(parents=True)
    blob.write_bytes(data)
    return blob


def test_a_model_that_is_on_the_laptop_is_not_fetched_again(tmp_path, monkeypatch):
    blob, to = cache_with(tmp_path, monkeypatch, DATA), tmp_path / 'models' / 'model.gguf'
    assert I.reuse('model.gguf', to, len(DATA), SUM) and to.read_bytes() == DATA
    assert os.path.samefile(blob, to)                                        # one file with two names: it takes no more room
    assert not I.reuse('other.gguf', to, len(DATA), SUM)


def test_another_file_of_the_same_name_is_not_taken_for_the_model(tmp_path, monkeypatch):
    blob, to = cache_with(tmp_path, monkeypatch, DATA[:-1] + b'x'), tmp_path / 'models' / 'model.gguf'
    assert not I.reuse('model.gguf', to, len(DATA), SUM) and not to.exists() and blob.exists()


# ------------------------------------------------------------------ archives, programs, settings
def test_an_archive_cannot_write_outside_of_its_folder(tmp_path):
    with tarfile.open(tmp_path / 'bad.tar.gz', 'w:gz') as t:
        one = tarfile.TarInfo('../outside')
        one.size = 1
        t.addfile(one, io.BytesIO(b'x'))
    with pytest.raises(tarfile.TarError):
        I.unpack(tmp_path / 'bad.tar.gz', tmp_path / 'in')
    with zipfile.ZipFile(tmp_path / 'bad.zip', 'w') as z:
        z.writestr('../outside', 'x')
        z.writestr('good', 'y')
    I.unpack(tmp_path / 'bad.zip', tmp_path / 'in')
    assert not (tmp_path / 'outside').exists() and (tmp_path / 'in' / 'good').read_text(encoding='utf-8') == 'y'


def test_the_last_words_of_a_program_that_fails_are_shown():
    assert I.run([sys.executable, '-c', 'print("fine")'], 'x').strip() == 'fine'
    with pytest.raises(I.Stopped, match='(?s)It did not work:\n  first\n  no room left'):
        I.run([sys.executable, '-c', 'print("first", flush=True); raise SystemExit("no room left")'], 'It did not work')


def test_settings_are_for_this_user_alone_and_a_broken_file_is_none(tmp_path):
    I.write(tmp_path / 's.json', {'key': 'ä'})
    assert I.read(tmp_path / 's.json') == {'key': 'ä'} and os.listdir(tmp_path) == ['s.json']
    if os.name != 'nt':
        assert (tmp_path / 's.json').stat().st_mode & 0o777 == 0o600
    (tmp_path / 's.json').write_text('{"key": ', encoding='utf-8')
    assert I.read(tmp_path / 's.json') == {} and I.read(tmp_path / 'none.json') == {}


def test_the_environment_of_another_python_stays_outside(tmp_path, monkeypatch):
    for name in ('PYTHONPATH', 'VIRTUAL_ENV', 'CONDA_PREFIX', 'UV_INDEX_URL', 'PIP_INDEX_URL', 'PSModulePath'):
        monkeypatch.setenv(name, 'elsewhere')
    env = I.clean(tmp_path, FUNDUS_DR='w')
    assert 'elsewhere' not in env.values() and env['FUNDUS_DR'] == 'w' and env['UV_CACHE_DIR'] == str(tmp_path / 'cache')


# ------------------------------------------------------------------ side by side
class Still:
    def line(self):
        return 'on its way'


def test_the_parts_run_side_by_side_and_give_what_they_made_in_their_order(capsys):
    met = threading.Barrier(3, timeout=60)                                   # each waits for the others: one after the other they would never end

    def part(name):
        met.wait()
        return name
    assert I.together([(n, lambda n=n: part(n)) for n in ('a', 'b', 'c')], Still(), every=0.05) == ['a', 'b', 'c']
    said = capsys.readouterr().out
    assert sorted(line.strip() for line in said.splitlines() if 'ready' in line) == ['ready: a', 'ready: b', 'ready: c']


def test_when_one_part_fails_the_others_end_and_the_reason_is_its_own():
    def fails():
        raise I.Stopped('no room')

    def goes_on():
        assert I.STOP.wait(60)                                               # it is told
        raise I.Stopped('stopped')
    with pytest.raises(I.Stopped, match='no room'):
        I.together([('a', fails), ('b', goes_on)], Still(), every=0.05)


def test_how_far_it_is_in_words():
    now = [0.0]
    p = I.Progress(6_000_000_000, clock=lambda: now[0])
    assert p.line() == 'MedGemma 2    0 %  0.0 of 6.0 GB'
    p.came(100_000_000)
    now[0] = 10.0
    assert p.line() == 'MedGemma 2    1 %  0.1 of 6.0 GB, 10 MB/s, about 10 minutes'      # 5.9 GB at 10 MB/s: 590 s
    p.came(5_900_000_000)
    assert p.line() == 'MedGemma 2  100 %  6.0 of 6.0 GB, being checked'
    assert [I.minutes(s) for s in (6, 75, 100, 3600, 9000)] == ['6 seconds', '75 seconds', '2 minutes', '60 minutes', '2.5 hours']


# ------------------------------------------------------------------ which laptops
def on(monkeypatch, system='Darwin', chip='arm64', mac='27.0', gb=16, free=100):
    monkeypatch.setattr(I, 'machine', lambda: (system, chip))
    monkeypatch.setattr(I.platform, 'mac_ver', lambda: (mac, ('', '', ''), ''))
    monkeypatch.setattr(I, 'memory', lambda: gb << 30)
    monkeypatch.setattr(I.shutil, 'disk_usage', lambda path: shutil._ntuple_diskusage(0, 0, int(free * 1e9)))
    monkeypatch.setattr(I, 'cached', lambda name: [])


@pytest.mark.parametrize('laptop, eye, why', [
    (dict(chip='x86_64'), False, 'a Mac with an Intel chip'),
    (dict(system='FreeBSD', chip='amd64'), False, 'This is FreeBSD amd64'),
    (dict(mac='13.6'), False, 'macOS 14 or newer; this Mac has 13.6'),
    (dict(mac='14.5'), True, 'macOS 15 or newer'),
    (dict(gb=8), False, '8 GB of memory(.|\\n)*--anyway'),
    (dict(system='Windows', chip='AMD64'), False, 'lacks the Visual C\\+\\+ runtime(.|\n)*vc_redist.x64.exe'),
    (dict(free=5), False, 'too little room on this disk: 5.0 GB are free, and the app still needs 8.4 GB'),
])
def test_a_laptop_that_cannot_run_it_is_told_before_anything_is_fetched(tmp_path, monkeypatch, laptop, eye, why):
    on(monkeypatch, **laptop)
    monkeypatch.setenv('SYSTEMROOT', str(tmp_path))                          # a Windows without anything in it
    with pytest.raises(I.Stopped, match=why):
        I.check_laptop(tmp_path / 'home', eye)


def test_what_is_there_already_needs_no_room(tmp_path, monkeypatch):
    on(monkeypatch, mac='14.5', free=5)
    models = tmp_path / 'models'
    models.mkdir()
    monkeypatch.setattr(I, 'MODEL', {'model': ('m.gguf', 6_000_000_000, SUM)})
    with open(models / 'm.gguf.part', 'wb') as f:
        f.truncate(4_000_000_000)                                            # 2 GB to come, and 2.1 GB for the rest: 4.1 of 5
    I.check_laptop(tmp_path)
    on(monkeypatch, gb=8)
    I.check_laptop(tmp_path, anyway=True)
    if os.name != 'nt':
        assert tmp_path.stat().st_mode & 0o777 == 0o700                      # the folder is this user's alone


# ------------------------------------------------------------------ the scripts that come first
def test_what_is_fetched_is_named_exactly():
    sh, ps1, py = ((ROOT / name).read_text(encoding='utf-8') for name in ('install.sh', 'install.ps1', 'src/medgemma_tools/install.py'))
    sums = re.findall(r'\b[0-9a-f]{64}\b', sh + ps1 + py)
    assert len(sums) == len(set(sums)) == 3 + 1 + 4 + 2 + 1                  # uv for each system, llama.cpp for each, MedGemma 2 in two files, pretrained lesion localizer
    versions = re.findall(r'uv/releases/download/([\d.]+)/', sh + ps1)
    assert len(versions) == 2 and len(set(versions)) == 1                    # one uv everywhere
    assert '--python %s ' % I.PYTHON in sh and '--python %s ' % I.PYTHON in ps1
    assert all(re.fullmatch('[0-9a-f]{40}', r) for r in [I.REVISION, I.LESIONS_REV]) and re.fullmatch(r'b\d+', I.BUILD)
    pins = [line for line in (ROOT / 'laptop.txt').read_text(encoding='utf-8').splitlines() if line and not line.startswith('#')]
    assert all(re.match(r'[a-z0-9-]+==[\w.]+( ; .*)?$', line) for line in pins) and {'torch', 'numpy', 'timm', 'pillow'} <= {p.split('==')[0] for p in pins}


SH = shutil.which('sh')


@pytest.mark.skipif(os.name == 'nt' or not SH, reason='install.sh is for Mac and Linux')
def test_a_script_that_arrives_in_part_does_nothing(tmp_path):
    lines = (ROOT / 'install.sh').read_text(encoding='utf-8').splitlines(keepends=True)
    assert lines[-1].startswith('main "$@"')
    for n in range(8, len(lines), 6):
        done = subprocess.run([SH], input=''.join(lines[:n] if n < len(lines) else lines[:-1]), capture_output=True, text=True, encoding='utf-8',
                              env=dict(os.environ, MEDGEMMA_TOOLS_HOME=str(tmp_path / 'home')), timeout=60)
        assert done.stdout == '' and not (tmp_path / 'home').exists()


def pretend(folder, **programs):
    """programs of these names that say or do something else"""
    folder.mkdir(exist_ok=True)
    for name, text in programs.items():
        (folder / name).write_text('#!/bin/sh\n' + text, encoding='utf-8')
        (folder / name).chmod(0o755)
    return str(folder) + os.pathsep + os.environ['PATH']


@pytest.mark.skipif(os.name == 'nt' or not SH, reason='install.sh is for Mac and Linux')
@pytest.mark.parametrize('system, chip, why', [('Darwin', 'x86_64', 'This Mac has an Intel chip'), ('Plan9', 'mips', 'This is Plan9 mips')])
def test_the_first_script_says_no_to_a_machine_it_is_not_for(tmp_path, system, chip, why):
    path = pretend(tmp_path / 'bin', uname='[ "$1" = -s ] && echo %s || echo %s\n' % (system, chip), sysctl='exit 1\n', curl='echo fetched > "%s"\n' % (tmp_path / 'fetched'))
    done = subprocess.run([SH, str(ROOT / 'install.sh')], capture_output=True, text=True, encoding='utf-8', env=dict(os.environ, PATH=path, MEDGEMMA_TOOLS_HOME=str(tmp_path / 'home')), timeout=60)
    assert done.returncode == 1 and why in done.stderr and not (tmp_path / 'home').exists() and not (tmp_path / 'fetched').exists()


@pytest.mark.skipif(os.name == 'nt' or not SH, reason='install.sh is for Mac and Linux')
def test_the_first_script_runs_no_uv_that_is_not_the_published_one(tmp_path):
    path = pretend(tmp_path / 'bin', uname='[ "$1" = -s ] && echo Linux || echo x86_64\n',
                   curl='while [ $# -gt 0 ]; do [ "$1" = -o ] && echo "something else" > "$2"; shift; done\n')
    other = tmp_path / 'home' / 'new.1'                                      # of another window, which is at work
    other.mkdir(parents=True)
    done = subprocess.run([SH, str(ROOT / 'install.sh')], capture_output=True, text=True, encoding='utf-8', env=dict(os.environ, PATH=path, MEDGEMMA_TOOLS_HOME=str(tmp_path / 'home')), timeout=60)
    assert done.returncode == 1 and 'checksum is another one' in done.stderr and os.listdir(tmp_path / 'home') == ['new.1']      # no uv, and nothing is left behind


def test_an_install_leaves_nothing_behind_and_does_not_touch_another_window(tmp_path, monkeypatch):
    mine, stopped, other = (tmp_path / ('new.%d' % n) for n in range(3))
    for folder in (mine / 'files' / 'main', stopped, other, tmp_path / 'models'):
        folder.mkdir(parents=True)
    os.utime(stopped, (time.time() - 7200,) * 2)
    os.utime(tmp_path / 'models', (time.time() - 7200,) * 2)
    monkeypatch.setattr(I, 'ROOT', (mine / 'files' / 'main').resolve())
    I.tidy(tmp_path)
    assert sorted(os.listdir(tmp_path)) == ['models', 'new.2']


def archive_of(path, commit):
    """an archive as GitHub makes it of a commit of 22 December 2026"""
    with tarfile.open(path, 'w:gz', format=tarfile.PAX_FORMAT, pax_headers={'comment': commit}) as t:
        one = tarfile.TarInfo('main/src/medgemma_tools/install.py')
        one.mtime = 1797930000                                               # 2026-12-22 09:00 UTC
        t.addfile(one)
    return path


@pytest.mark.skipif(os.name == 'nt' or not SH, reason='install.sh is for Mac and Linux')
def test_a_curl_that_may_not_write_here_is_named(tmp_path):
    (tmp_path / 'snap').mkdir()
    path = pretend(tmp_path / 'snap' / 'bin', uname='[ "$1" = -s ] && echo Linux || echo x86_64\n', curl='exit 23\n')
    done = subprocess.run([SH, str(ROOT / 'install.sh')], capture_output=True, text=True, encoding='utf-8', env=dict(os.environ, PATH=path, MEDGEMMA_TOOLS_HOME=str(tmp_path / 'home')), timeout=60)
    assert done.returncode == 1 and 'This curl came as a snap' in done.stderr and not (tmp_path / 'home').exists()


def test_the_files_know_which_commit_they_are_of(tmp_path, monkeypatch):
    """GitHub makes its archives as `git archive` does: the commit stands in them"""
    (tmp_path / 'new').mkdir()
    monkeypatch.setattr(I, 'ROOT', tmp_path / 'new')
    assert I.version() is None                                               # files that came another way
    archive_of(tmp_path / 'files.tar.gz', 'ab' * 20)
    assert I.version() == ['ab' * 20, '2026-12-22']
    monkeypatch.setattr(I, 'ROOT', tmp_path / 'new' / 'plug-medical-tools-main')     # as `update` unpacks it
    assert I.version() == ['ab' * 20, '2026-12-22']
    (tmp_path / 'files.tar.gz').unlink()
    with zipfile.ZipFile(tmp_path / 'files.zip', 'w') as z:
        z.writestr(zipfile.ZipInfo('x', (2026, 12, 22, 9, 0, 0)), '')
        z.comment = b'cd' * 20
    assert I.version() == ['cd' * 20, '2026-12-22']


def test_the_update_installs_what_is_newer_and_only_that(tmp_path, monkeypatch):
    started = []
    monkeypatch.setattr(I.subprocess, 'Popen', lambda command, **how: started.append((command, how['env']['MEDGEMMA_TOOLS_HOME'])))
    monkeypatch.setenv('MEDGEMMA_TOOLS_FILES', archive_of(tmp_path / 'there.tar.gz', 'ab' * 20).as_uri())
    home = tmp_path / 'home'
    home.mkdir()
    I.write(home / 'settings.json', dict(version=['ab' * 20, '2026-12-21']))     # the day in an archive for Windows can be another one
    assert I.update(home) is None and not started and os.listdir(home) == ['settings.json']
    I.write(home / 'settings.json', dict(version=['cd' * 20, '2026-12-01']))
    I.update(home)
    (command, where), = started
    script, how = Path(command[-2]), command[-1]
    assert script.is_file() and script.name == 'install.py' and script.is_relative_to(home) and how == '--from-page' and where == str(home)
    assert I.commit_of(script.parents[4] / 'files.tar.gz') == ['ab' * 20, '2026-12-22'] and script.parents[3].name == 'files'      # where `version` looks for it
    monkeypatch.setenv('MEDGEMMA_TOOLS_FILES', (tmp_path / 'none.tar.gz').as_uri())
    with pytest.raises(I.Stopped, match='could not be fetched'):
        I.update(home)


# ------------------------------------------------------------------ the whole, with stand-ins for its parts
@pytest.fixture
def laptop(tmp_path, monkeypatch):
    """(the folder, what happened): `install` with parts that only say that they were called"""
    home, did = tmp_path / 'home', []
    home.mkdir()
    (home / ('uv.exe' if os.name == 'nt' else 'uv')).write_bytes(b'')

    def part(name, gives):
        def do(*args, **how):
            did.append(name)
            return gives
        return do
    for name, gives in (('get_package', home / 'venv' / 'bin' / 'python'), ('make_practice', home / 'practice' / 'tool.yaml'), ('get_eye', home / 'eye' / 'tool.yaml'),
                        ('get_lesion_model', home / 'eye' / I.LESIONS_MODEL[0]),
                        ('get_engine', home / 'llama' / I.BUILD / 'llama-server'), ('get_model', dict(model='m', eyes='e')), ('make_icon', ('the icon', 'there')), ('check_laptop', None)):
        monkeypatch.setattr(I, name, part(name, gives))
    monkeypatch.setattr(I, 'default_home', lambda: home)
    monkeypatch.setattr(I, 'start', lambda home, app: did.append('start'))
    monkeypatch.setattr(I, 'trust', lambda: None)
    for build in (I.BUILD, 'b1'):
        (home / 'llama' / build).mkdir(parents=True)
    return home, did


def test_an_earlier_llama_goes_only_when_all_of_the_new_version_is_there(laptop, monkeypatch):
    home, did = laptop

    def fails(*args):
        raise I.Stopped('no network')
    with monkeypatch.context() as m:
        m.setattr(I, 'get_package', fails)
        with pytest.raises(I.Stopped, match='no network'):
            I.install(home)
    assert (home / 'llama' / 'b1').is_dir()                                  # the version that was there still starts
    I.STOP.clear()
    assert I.install(home) == ('the icon', 'there') and os.listdir(home / 'llama') == [I.BUILD] and I.read(home / 'settings.json')['tool'].endswith('tool.yaml')


def test_two_installs_do_not_work_in_one_folder(laptop, capsys):
    home, did = laptop
    I.write(home / 'settings.json', dict(tool='t'))
    with I.hold(home / 'install.lock'):
        assert I.main([]) == 1 and I.main(['--from-page']) == 1 and did == ['check_laptop'] * 2      # nothing was touched, and the app is not started in the middle of it
    assert 'Another window is installing the app already' in capsys.readouterr().err and not (home / 'update.txt').exists()


def test_no_app_starts_while_its_files_are_replaced(laptop, monkeypatch):
    home, did = laptop
    monkeypatch.setattr(I, 'get_model', lambda *a: dict(model='free' if I.hold(home / 'app.lock') else 'taken', eyes='e'))
    I.install(home)
    assert I.read(home / 'settings.json')['model'] == 'taken'
    I.hold(home / 'app.lock').close()                                        # and afterwards it is free


def test_an_app_that_is_still_starting_is_waited_for(tmp_path, monkeypatch):
    lock = I.hold(tmp_path / 'app.lock')                                     # it holds its lock, and has no page yet
    threading.Timer(0.5, lock.close).start()
    I.write(tmp_path / 'running.json', dict(address='http://127.0.0.1:9/key/'))      # of one that was killed
    I.take_over(tmp_path).close()
    assert not (tmp_path / 'running.json').exists()
    I.write(tmp_path / 'engine.json', dict(address='http://127.0.0.1:9', pid=os.getpid(), app=os.getpid()))
    I.take_over(tmp_path).close()
    assert not (tmp_path / 'engine.json').exists()                           # or `--stop` would end whatever has that number by now
    monkeypatch.setattr(I, 'end_process', lambda home: False)
    with I.hold(tmp_path / 'app.lock'), pytest.raises(I.Stopped, match='does not end'):
        I.take_over(tmp_path, wait=0)


def test_an_update_that_fails_starts_the_version_that_was_there_and_says_so(laptop, monkeypatch):
    home, did = laptop
    monkeypatch.setattr(I, 'get_package', lambda *a: (_ for _ in ()).throw(OSError('No space left on device')))
    I.write(home / 'settings.json', dict(tool=str(home / 'practice' / 'tool.yaml')))
    assert I.main(['--from-page']) == 1 and did[-1] == 'start'
    assert (home / 'update.txt').read_text(encoding='utf-8') == 'The update could not be finished. OSError: No space left on device'
    did.clear()
    I.STOP.clear()
    assert I.main([]) == 1 and 'start' not in did                            # in a terminal it is said there
    monkeypatch.setattr(I, 'get_package', lambda *a: home / 'python')
    I.STOP.clear()
    assert I.main([]) == 0 and not (home / 'update.txt').exists()            # what no page has shown is over with the next one that works


def test_without_its_icon_the_app_is_started_too(tmp_path, monkeypatch):
    """it may have been moved: `open` would only say that nothing is there"""
    if os.name == 'nt':
        pytest.skip('no icon is opened there')
    ran = []
    monkeypatch.setattr(I.subprocess, 'run', lambda command, **how: ran.append(command[1:]))
    monkeypatch.setattr(I.os, 'execv', lambda program, command: ran.append(command))
    I.start(tmp_path, tmp_path / 'gone.app')
    (tmp_path / 'there.app').mkdir()
    I.start(tmp_path, tmp_path / 'there.app')
    assert ran == [[str(I.python_of(tmp_path)), '-I', '-m', 'medgemma_tools.app'], ['-n', str(tmp_path / 'there.app')]]


def test_a_classifier_of_ones_own_outlives_an_update(laptop, capsys):
    home, did = laptop
    own = home.parent / 'mine' / 'tool.yaml'
    own.parent.mkdir()
    own.write_text('', encoding='utf-8')
    I.write(home / 'settings.json', dict(tool=str(own), key='k' * 24))
    I.install(home)
    assert I.read(home / 'settings.json')['tool'] == str(own) and I.read(home / 'settings.json')['key'] == 'k' * 24 and not (home / 'update.txt').exists()
    within = home / 'mine' / 'tool.yaml'                                     # in the folder of the app, but none of its own
    within.parent.mkdir()
    within.write_text('', encoding='utf-8')
    I.write(home / 'settings.json', dict(tool=str(within), environment=dict(MINE='there')))
    I.install(home)
    assert (I.read(home / 'settings.json')['tool'], I.read(home / 'settings.json')['environment']) == (str(within), dict(MINE='there'))
    I.write(home / 'settings.json', dict(tool=str(own), key='k' * 24))
    own.unlink()                                                             # on a disk that is not connected
    I.install(home)
    said = (home / 'update.txt').read_text(encoding='utf-8')
    assert I.read(home / 'settings.json')['tool'].endswith('practice%stool.yaml' % os.sep) and str(own) in said and 'app --tool' in said and said in capsys.readouterr().out


def test_half_an_eye_classifier_is_none(laptop):
    home, did = laptop
    (home / 'eye').mkdir()
    (home / 'eye' / 'weights_s3.pt').write_bytes(b'')
    I.install(home)
    assert 'make_practice' in did and 'get_eye' not in did
    (home / 'eye' / 'limits.json').write_text('{}', encoding='utf-8')
    I.install(home)
    assert 'get_eye' in did and I.read(home / 'settings.json')['environment'] == dict(FUNDUS_DR=str(home / 'eye'))


def test_the_app_is_there_without_its_icon(laptop, monkeypatch, capsys):
    home, did = laptop
    monkeypatch.setattr(I, 'make_icon', lambda *a: (_ for _ in ()).throw(I.Stopped('The icon could not be made')))
    assert I.install(home) == (None, None) and 'The app starts without it too' in capsys.readouterr().out and I.read(home / 'settings.json')['tool']


# ------------------------------------------------------------------ the classifier and the icon
def test_a_card_is_copied_only_where_something_is_new(tmp_path):
    source, folder = tmp_path / 'source', tmp_path / 'practice'
    (source / 'cases').mkdir(parents=True)
    (source / 'tool.yaml').write_text('a', encoding='utf-8')
    assert I.copy_card(source, folder) and not I.copy_card(source, folder) and os.listdir(folder) == ['tool.yaml']
    (folder / 'weights.pt').write_bytes(b'1')
    (source / 'tool.yaml').write_text('b', encoding='utf-8')
    assert I.copy_card(source, folder) and (folder / 'tool.yaml').read_text(encoding='utf-8') == 'b' and (folder / 'weights.pt').exists()


def test_the_weights_of_the_eye_classifier_come_from_a_folder(tmp_path, monkeypatch):
    home, weights, ran = tmp_path / 'home', tmp_path / 'weights', []
    shutil.copytree(ROOT / 'examples' / 'fundus', home / 'source' / 'examples' / 'fundus', ignore=shutil.ignore_patterns('*.npz', '*.json', '__pycache__'))
    weights.mkdir()
    (weights / 'weights_s3.pt').write_bytes(DATA)
    monkeypatch.setattr(I, 'run', lambda command, trouble, **how: ran.append((command, how['env'].get('FUNDUS_DR'))))
    with pytest.raises(I.Stopped, match='holds no limits.json'):
        I.get_eye(home, 'python', str(weights), None)
    (weights / 'limits.json').write_text('{}', encoding='utf-8')
    card = I.get_eye(home, 'python', str(weights), None)
    assert card == home / 'eye' / 'tool.yaml' and card.is_file() and (home / 'eye' / 'weights_s3.pt').read_bytes() == DATA
    assert ran == [(['python', *I.ALONE, home / 'eye' / 'limits.py'], str(home / 'eye'))]                       # the limits are made for this machine
    shutil.rmtree(weights)
    I.get_eye(home, 'python', None, None)                                    # an update: the weights are there
    assert (home / 'eye' / 'weights_s3.pt').read_bytes() == DATA


@pytest.fixture
def eye(tmp_path, monkeypatch):
    """(the folder of the app, its eye classifier with all three files, a folder for newer weights)"""
    home, newer = tmp_path / 'home', tmp_path / 'newer'
    shutil.copytree(ROOT / 'examples' / 'fundus', home / 'source' / 'examples' / 'fundus', ignore=shutil.ignore_patterns('*.npz', '*.json', '__pycache__'))
    monkeypatch.setattr(I, 'run', lambda *a, **how: None)
    for folder in (home / 'eye', newer):
        folder.mkdir()
    for name in I.WEIGHTS:
        (home / 'eye' / name).write_text('old ' + name, encoding='utf-8')
    return home, home / 'eye', newer


def test_new_weights_do_not_go_by_old_limits(eye):
    home, folder, newer = eye
    files = lambda: {name: (folder / name).read_text(encoding='utf-8').split()[0] for name in I.WEIGHTS if (folder / name).is_file()}      # noqa: E731
    (newer / 'weights_s3.pt').write_text('new weights', encoding='utf-8')
    with pytest.raises(I.Stopped, match='newer holds no limits.json'):
        I.get_eye(home, 'python', str(newer), None)
    assert files() == dict.fromkeys(I.WEIGHTS, 'old')                        # and the classifier that was there is whole
    (newer / 'limits.json').write_text('new limits', encoding='utf-8')
    I.get_eye(home, 'python', str(newer), None)
    assert files() == {'weights_s3.pt': 'new', 'limits.json': 'new'}         # what the old network knew would stop every start of the new one
    (folder / 'tool.known.npz').write_text('made here', encoding='utf-8')
    I.get_eye(home, 'python', str(newer), None)
    assert files()['tool.known.npz'] == 'made'                               # the same weights: it still holds
    assert (newer / 'weights_s3.pt').read_text(encoding='utf-8') == 'new weights' and not (home / 'eye.new').exists()


def test_weights_that_are_trained_on_where_they_are_do_not_change_the_app(eye):
    home, folder, newer = eye
    for name in I.WEIGHTS[:2]:
        (newer / name).write_text('new ' + name, encoding='utf-8')
    I.get_eye(home, 'python', str(newer), None)
    (folder / 'tool.known.npz').write_text('made here', encoding='utf-8')
    (newer / 'weights_s3.pt').write_text('trained on', encoding='utf-8')     # saved into the same file, as torch.save does
    assert (folder / 'weights_s3.pt').read_text(encoding='utf-8') == 'new weights_s3.pt'
    I.get_eye(home, 'python', str(newer), None)
    assert (folder / 'weights_s3.pt').read_text(encoding='utf-8') == 'trained on' and not (folder / 'tool.known.npz').exists()


def test_the_weights_may_come_from_where_they_are(eye):
    home, folder, _ = eye
    I.get_eye(home, 'python', str(folder), None)
    assert [(folder / name).read_text(encoding='utf-8') for name in I.WEIGHTS] == ['old ' + name for name in I.WEIGHTS]


def download(to, name, text):
    """as Hugging Face's program does it: a new file takes the name, and a note beside it says what it is"""
    notes = to / '.cache' / 'huggingface' / 'download'
    notes.mkdir(parents=True, exist_ok=True)
    (notes / (name + '.incomplete')).write_text(text, encoding='utf-8')
    os.replace(notes / (name + '.incomplete'), to / name)
    (notes / (name + '.metadata')).write_text('which version', encoding='utf-8')


def test_limits_without_their_weights_change_nothing(eye, monkeypatch):
    """a repository that holds limits.json, and no weights yet: its limits must not vouch for the weights that are there"""
    home, folder, _ = eye
    monkeypatch.setattr(I, 'run', lambda command, trouble, **how: download(home / 'eye.new', 'limits.json', 'limits of others') if command[0] == 'hf' else None)
    with pytest.raises(I.Stopped, match='OWNER/OTHER holds no weights_s3.pt'):
        I.get_eye(home, 'python', 'OWNER/OTHER', ['hf'])
    assert [(folder / name).read_text(encoding='utf-8') for name in I.WEIGHTS] == ['old ' + name for name in I.WEIGHTS]


def test_weights_from_hugging_face_are_gathered_beside_the_old_ones(eye, monkeypatch):
    home, folder, _ = eye
    asked = []

    def run(command, trouble, **how):
        if command[0] == 'hf':
            to = Path(command[command.index('--local-dir') + 1])
            asked.append((command[2], sorted(f for f in os.listdir(to) if f != '.cache')))
            for name in I.WEIGHTS[:len(asked)]:
                download(to, name, 'new ' + name)
            if len(asked) == 1:
                raise I.Stopped('no network')
    monkeypatch.setattr(I, 'run', run)
    with pytest.raises(I.Stopped, match='no network'):
        I.get_eye(home, 'python', 'OWNER/NAME', ['hf'])
    assert (folder / 'weights_s3.pt').read_text(encoding='utf-8').startswith('old')
    I.get_eye(home, 'python', 'OWNER/NAME', ['hf'])
    assert asked == [('OWNER/NAME', ['from.txt', 'weights_s3.pt'])] * 2      # it is shown the weights that are there: what has not changed is not fetched again
    assert (folder / 'weights_s3.pt').read_text(encoding='utf-8').startswith('new') and not (folder / 'tool.known.npz').exists()


def marks_in(folder):
    return {name: (folder / name).read_text(encoding='utf-8') for name in I.MARKER if (folder / name).is_file()}


def test_an_update_that_is_stopped_while_the_marks_are_compared_takes_nothing_away(eye, monkeypatch):
    home, folder, newer = eye
    for name in I.WEIGHTS[:2]:
        (newer / name).write_text('new ' + name, encoding='utf-8')
    (folder / 'lesions.pt').write_text('marks', encoding='utf-8')
    (newer / 'lesions.pt').write_text('other marks', encoding='utf-8')
    whole = I.checksum

    def stopped_at_the_marks(path):
        if path.name == 'lesions.pt':                                         # Ctrl-C while that file is read
            raise I.Stopped('stopped')
        return whole(path)
    monkeypatch.setattr(I, 'checksum', stopped_at_the_marks)
    with pytest.raises(I.Stopped, match='stopped'):
        I.get_eye(home, 'python', str(newer), None)
    # the classifier that was there is whole: its limits and the images it knows were not taken away before the new set is in
    assert {name: (folder / name).read_text(encoding='utf-8') for name in I.WEIGHTS} == {name: 'old ' + name for name in I.WEIGHTS} and marks_in(folder) == {'lesions.pt': 'marks'}
    monkeypatch.setattr(I, 'checksum', whole)
    I.get_eye(home, 'python', str(newer), None)                              # the same line again goes on from there
    assert (folder / 'weights_s3.pt').read_text(encoding='utf-8') == 'new weights_s3.pt' and not (folder / 'tool.known.npz').exists() and marks_in(folder) == {'lesions.pt': 'other marks'}


def test_the_tool_that_marks_lesions_comes_from_the_folder_of_the_weights_if_it_is_there(eye, capsys):
    home, folder, newer = eye
    for name in I.WEIGHTS[:2]:
        (newer / name).write_text('new ' + name, encoding='utf-8')
    I.get_eye(home, 'python', str(newer), None)
    assert marks_in(folder) == {} and '%s holds no lesions.pt' % newer in capsys.readouterr().out      # the page of the app will say that it reads without marks
    (newer / 'lesions.limits.json').write_text('limits of no weights', encoding='utf-8')
    I.get_eye(home, 'python', str(newer), None)
    assert marks_in(folder) == {} and 'holds no lesions.pt' in capsys.readouterr().out       # limits alone are of other weights
    (newer / 'lesions.pt').write_text('marks', encoding='utf-8')
    (newer / 'lesions.limits.json').write_text('their limits', encoding='utf-8')
    I.get_eye(home, 'python', str(newer), None)
    assert marks_in(folder) == {'lesions.pt': 'marks', 'lesions.limits.json': 'their limits'} and 'lesions.pt' not in capsys.readouterr().out
    assert (folder / 'weights_s3.pt').read_text(encoding='utf-8') == 'new weights_s3.pt' and (newer / 'lesions.pt').is_file()
    (newer / 'lesions.limits.json').unlink()
    I.get_eye(home, 'python', str(newer), None)
    assert marks_in(folder) == {'lesions.pt': 'marks', 'lesions.limits.json': 'their limits'}       # the same weights: their limits still hold
    (newer / 'lesions.pt').write_text('other marks', encoding='utf-8')
    I.get_eye(home, 'python', str(newer), None)
    assert marks_in(folder) == {'lesions.pt': 'other marks'}                 # the limits of the old ones would stop every start of the app
    (folder / 'lesions.limits.json').write_text('made here', encoding='utf-8')
    (newer / 'lesions.pt').unlink()
    I.get_eye(home, 'python', str(newer), None)
    I.get_eye(home, 'python', None, None)                                    # a place without marks, and an update, take none away
    assert marks_in(folder) == {'lesions.pt': 'other marks', 'lesions.limits.json': 'made here'} and not (home / 'eye.new').exists()


def test_the_tool_that_marks_lesions_comes_from_hugging_face_if_it_is_there(eye, monkeypatch):
    home, folder, _ = eye
    holds, asked = list(I.WEIGHTS[:2]), []

    def run(command, trouble, **how):
        if command[0] == 'hf':
            to = Path(command[command.index('--local-dir') + 1])
            asked.append((sorted(f for f in os.listdir(to) if f != '.cache'), [command[n + 1] for n, word in enumerate(command) if word == '--include']))
            for name in holds:
                download(to, name, 'new ' + name)
    monkeypatch.setattr(I, 'run', run)
    (folder / 'lesions.pt').write_text('old marks', encoding='utf-8')
    (folder / 'lesions.limits.json').write_text('their limits', encoding='utf-8')
    I.get_eye(home, 'python', 'OWNER/NAME', ['hf'])
    # it is asked for the marks too, and shown the ones that are there. It holds none: they stay, with their limits
    assert asked == [(['from.txt', 'lesions.pt', 'weights_s3.pt'], list(I.WEIGHTS + I.MARKER))]
    assert marks_in(folder) == {'lesions.pt': 'old marks', 'lesions.limits.json': 'their limits'}
    holds.append('lesions.limits.json')
    I.get_eye(home, 'python', 'OWNER/NAME', ['hf'])
    assert marks_in(folder) == {'lesions.pt': 'old marks', 'lesions.limits.json': 'their limits'}   # limits of marks it does not hold are of others
    holds.append('lesions.pt')
    I.get_eye(home, 'python', 'OWNER/NAME', ['hf'])
    assert marks_in(folder) == {'lesions.pt': 'new lesions.pt', 'lesions.limits.json': 'new lesions.limits.json'}
    holds.remove('lesions.limits.json')
    I.get_eye(home, 'python', 'OWNER/NAME', ['hf'])                          # what it fetches takes the name: here the same weights again
    assert marks_in(folder) == {'lesions.pt': 'new lesions.pt', 'lesions.limits.json': 'new lesions.limits.json'}


def test_the_cards_of_the_app_are_known_whatever_way_leads_to_them(tmp_path):
    home = tmp_path / 'on the larger disk'
    for name in ('eye', 'practice', 'mine'):
        (home / name).mkdir(parents=True)
        (home / name / 'tool.yaml').write_text('', encoding='utf-8')
    ways = [home]
    try:
        (tmp_path / 'link').symlink_to(home, target_is_directory=True)
        ways.append(tmp_path / 'link')
    except OSError:                                                          # Windows does not let everybody make one
        pass
    for one in ways:
        for other in ways:
            assert I.of_ours(one, other / 'eye' / 'tool.yaml') == dict(FUNDUS_DR=str(one / 'eye')) and I.of_ours(one, str(other / 'practice' / 'tool.yaml')) == {}
            assert I.of_ours(one, other / 'mine' / 'tool.yaml') is None and I.of_ours(one, '') is None


def test_a_folder_with_weights_is_named_from_where_the_line_is_typed(laptop, tmp_path, monkeypatch):
    """install.sh has gone into the folder of the app by then"""
    home, did = laptop
    asked = []
    monkeypatch.setattr(I, 'get_eye', lambda home, python, eye, hf: asked.append((eye, hf)) or home / 'eye' / 'tool.yaml')
    monkeypatch.setattr(I, 'sign_in', lambda home, uv: ['hf'])
    (tmp_path / 'documents' / 'weights').mkdir(parents=True)
    monkeypatch.setenv('MEDGEMMA_TOOLS_FROM', str(tmp_path / 'documents'))
    I.install(home, 'weights')
    assert I.read(home / 'settings.json')['eye_source'] == str(tmp_path / 'documents' / 'weights')
    I.install(home, 'OWNER/NAME')
    assert I.read(home / 'settings.json')['eye_source'] == 'OWNER/NAME'
    assert asked == [(str(tmp_path / 'documents' / 'weights'), None), ('OWNER/NAME', ['hf'])]
    with pytest.raises(I.Stopped, match='neither a folder nor a repository'):
        I.install(home, 'weightz')
    if os.name != 'nt':
        script = (ROOT / 'install.sh').read_text(encoding='utf-8')
        assert script.index('MEDGEMMA_TOOLS_FROM=$(pwd') < script.index('cd "$home"') and 'export MEDGEMMA_TOOLS_FROM' in script


def test_an_update_refreshes_the_remembered_eye_source_and_falls_back_when_offline(laptop, monkeypatch):
    home, did = laptop
    (home / 'eye').mkdir()
    for name in I.WEIGHTS[:2]:
        (home / 'eye' / name).write_bytes(b'w')
    I.write(home / 'settings.json', dict(tool=str(home / 'eye' / 'tool.yaml'), eye_source='OWNER/NAME'))
    asked = []

    def fake_eye(h, py, where, hf):
        asked.append((where, hf))
        return home / 'eye' / 'tool.yaml'
    monkeypatch.setattr(I, 'get_eye', fake_eye)
    monkeypatch.setattr(I, 'signed_in', lambda h, uv: ['hf'])
    I.install(home)
    assert asked == [('OWNER/NAME', ['hf'])] and I.read(home / 'settings.json')['eye_source'] == 'OWNER/NAME'
    assert not (home / 'update.txt').exists()

    # offline or error during refresh: keeps existing local weights cleanly and records a note
    asked.clear()

    def offline_eye(h, py, where, hf):
        asked.append((where, hf))
        if where:
            raise I.Stopped('no network')
        return home / 'eye' / 'tool.yaml'
    monkeypatch.setattr(I, 'get_eye', offline_eye)
    I.install(home)
    assert asked == [('OWNER/NAME', ['hf']), (None, None)]
    assert 'OWNER/NAME' in (home / 'update.txt').read_text(encoding='utf-8')

    # not signed in: skips remote fetch without failing
    asked.clear()
    monkeypatch.setattr(I, 'signed_in', lambda h, uv: None)
    I.install(home)
    assert asked == [(None, None)] and not (home / 'update.txt').exists()


def test_the_icon_is_drawn_for_every_system(tmp_path):
    from PIL import Image

    from medgemma_tools.icon import save
    for name in ('icon.icns', 'icon.ico', 'icon.png'):
        with Image.open(save(tmp_path / name)) as icon:
            icon = icon.convert('RGBA')
            assert icon.width == icon.height >= 256
            assert icon.getpixel((0, 0))[3] == 0 and icon.getpixel((icon.width // 2, icon.height // 2))[:3] == (255, 255, 255)      # clear corners, a white plug


@pytest.mark.skipif(sys.platform != 'darwin', reason='a Mac makes it with its own programs')
def test_the_app_of_a_mac(tmp_path, monkeypatch):
    home = tmp_path / 'my "home"'                                            # a name that would break a script that does not quote it
    home.mkdir()
    monkeypatch.setenv('MEDGEMMA_TOOLS_APPS', str(tmp_path / 'apps'))
    monkeypatch.setattr(I, 'clean', lambda home, **more: dict(os.environ, PYTHONPATH=str(ROOT / 'src')))
    real = I.run
    monkeypatch.setattr(I, 'run', lambda command, *how, **more: real([c for c in command if c != '-I'], *how, **more))
    app, where = I.make_icon(home, sys.executable)
    assert app == tmp_path / 'apps' / 'Plug Medical Tools.app' and where.startswith('Plug Medical Tools, in the folder')
    assert subprocess.run([I.of_mac('codesign'), '--verify', '--strict', str(app)], capture_output=True).returncode == 0
    assert not (app / 'Contents' / 'Resources' / 'Assets.car').exists() and (app / 'Contents' / 'Resources' / 'applet.icns').read_bytes() == (home / 'icon.icns').read_bytes()
    script = subprocess.run([I.of_mac('osadecompile'), str(app)], capture_output=True, text=True, encoding='utf-8').stdout
    assert '--owner $PPID' in script and 'my \\"home\\"' in script


def test_an_app_that_runs_is_asked_to_end_and_waited_for(tmp_path):
    assert not I.end_running(tmp_path)                                       # none was ever started
    ended = []

    class Page(BaseHTTPRequestHandler):
        def do_PUT(self):
            ended.append(self.path)
            self.send_response(200)
            self.end_headers()
            threading.Timer(0.5, (tmp_path / 'running.json').unlink).start()

        def log_message(self, *args):
            pass
    server = Server(('127.0.0.1', 0), Page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    I.write(tmp_path / 'running.json', dict(address='http://127.0.0.1:%d/key/' % server.server_address[1], owner=None))
    began = time.monotonic()
    assert I.end_running(tmp_path) and ended == ['/key/stop'] and time.monotonic() - began >= 0.4 and not (tmp_path / 'running.json').exists()
    server.shutdown()
    server.server_close()
    I.write(tmp_path / 'running.json', dict(address='http://127.0.0.1:%d/key/' % server.server_address[1], owner=None))
    assert not I.end_running(tmp_path)                                       # left behind by an app that crashed: nobody answers, and nobody is waited for
