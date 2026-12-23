"""The app on a laptop: fetched, put together and given an icon. install.sh (Mac, Linux) and install.ps1 (Windows) start it.

    curl -fsSL https://raw.githubusercontent.com/zijcheng/plug-medical-tools/main/install.sh | sh

Everything lies in one folder, ~/.medgemma-tools (Windows: medgemma-tools in %LOCALAPPDATA%). Outside of it there is the icon
and nothing else:

    uv, python/         uv, a program that fetches Python and its packages, and the Python it fetched
    source/, venv/      the files of this repository; this package with PyTorch and what else it needs
    llama/              llama.cpp, the program that runs MedGemma 2
    models/             MedGemma 2 with 4 bits a weight, 6.2 GB
    practice/, eye/     the classifier: its card, its weights, its limits
    settings.json       where all this is, for app.py, which starts it

The same line again goes on where it was stopped, or brings the newest version: what is there and right is not fetched again.
llama.cpp and MedGemma 2 are fetched in a fixed version and checked against the checksums below; the packages in the versions of
laptop.txt, by uv.

It runs before the package is installed, so it needs nothing but the standard library.
"""
import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
import zipfile
from contextlib import suppress
from http.client import HTTPException
from pathlib import Path

NAME = 'Plug Medical Tools'
ROOT = Path(__file__).resolve().parents[2]                       # this repository, as the first script unpacked it
TERMS = 'https://developers.google.com/health-ai-developer-foundations/terms'
PYTHON = '3.12'
FILES = 'https://github.com/zijcheng/plug-medical-tools/archive/refs/heads/main.tar.gz'          # the newest files of this repository, for an update
SCRIPTS = 'https://raw.githubusercontent.com/zijcheng/plug-medical-tools/main'

BUILD = 'b13368'                                                 # of llama.cpp: the one the app was tried with
ENGINES = {('Darwin', 'arm64'): ('macos-arm64.tar.gz', '615d610946ca893197d29d6fe4fced29db4a65aafc06c6883617902cdf8b066c'),
           ('Linux', 'x86_64'): ('ubuntu-vulkan-x64.tar.gz', 'cf3808175fe69d93f2b5283a9585638603cb61a7b4e6bb7e03fc2f8994ebddd5'),
           ('Linux', 'aarch64'): ('ubuntu-vulkan-arm64.tar.gz', 'fc115b1915440b027e787cbeb323afca71c79f461ac3e264f0df744b0c4f31be'),
           ('Windows', 'AMD64'): ('win-vulkan-x64.zip', '77549767d85ad0fa04d8c5823394baad7b24ee032e2f444b065c65d51e125a07')}
ENGINE = 'https://github.com/ggml-org/llama.cpp/releases/download/%s/llama-%s-bin-%s'

REPOSITORY, REVISION = 'ggml-org/medgemma-2-E4B-it-GGUF', '4f44cb925ca052cb7152d759c0edfcfea68a6116'
MODEL = {'model': ('medgemma-2-E4B-it-Q4_K_M.gguf', 5648984352, 'dd1faa93f7ad4c163101340870d38a33d16d1006701290d96fc515fe5341da6f'),
         'eyes': ('mmproj-medgemma-2-E4B-it-Q8_0.gguf', 559874688, '86798ce6d3173405129548f89a0f61f1ef136e30c5d1d54fccdfcece9b3e4f4a')}
LESIONS_REPO, LESIONS_REV = 'ClementP/fundus-lesions-segmentation-unet_seresnext50_32x4d', 'a2cfcb594e483d8baa17f24e1152009641cb9847'
LESIONS_MODEL = ('fundus_lesions_pretrained.safetensors', 'model.safetensors', 138428676, 'a7a7cb45b92328f7c9a8e581eec3944fd435d37fae8cbf340b1319c5f987c6d2')
REST = 2 << 30                                                   # bytes of everything else, with room to unpack it

ALONE = ('-I', '-X', 'utf8')                                     # Python without what else is on this laptop, and with every letter a folder's name may hold
HF = 'huggingface_hub==2.8.0'                                    # its program hf signs in and fetches; only for a classifier that is not public
WEIGHTS = ('weights_s3.pt', 'limits.json', 'tool.known.npz')     # what examples/fundus lacks. Without the last one it answers a picture of anything
MARKER = ('lesions.pt', 'lesions.limits.json')                   # of its tool that marks lesions (lesions.yaml): taken along where the place of the weights holds them
STOP = threading.Event()                                         # set when one part has failed or Ctrl-C was pressed: the others end too


class Stopped(Exception):
    """it cannot go on; the message says why, in words for the one who started it"""


class Busy(Stopped):
    """another install is at work in the same folder, and is left to it"""


# ------------------------------------------------------------------------------------- the folder, shared with app.py
def default_home():
    """the folder of the app"""
    if os.environ.get('MEDGEMMA_TOOLS_HOME'):
        return Path(os.environ['MEDGEMMA_TOOLS_HOME']).expanduser().absolute()
    if os.name == 'nt':
        return Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData' / 'Local') / 'medgemma-tools'
    return Path.home() / '.medgemma-tools'


def python_of(home):
    return home / 'venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def line_with(options):
    """the line of the README with options behind it, for this system"""
    if os.name == 'nt':
        return '& ([scriptblock]::Create((irm %s/install.ps1))) %s' % (SCRIPTS, options)
    return 'curl -fsSL %s/install.sh | sh -s -- %s' % (SCRIPTS, options)


def command_with(home, options):
    """`medgemma-tools app` with options, as it is typed on this system: the program is on nobody's path"""
    program = python_of(home).with_name('medgemma-tools' + ('.exe' if os.name == 'nt' else ''))
    return ('& "%s" app %s' if os.name == 'nt' else '"%s" app %s') % (program, options)


def read(path):
    """a file of settings as a dict; {} where there is none, or none that can be read"""
    try:
        with open(path, encoding='utf-8') as f:
            found = json.load(f)
        return found if isinstance(found, dict) else {}
    except (OSError, ValueError):
        return {}


def write(path, values):
    """whole or not at all, and for this user alone: the key of the page is in it"""
    part = Path(str(path) + '.part')
    with open(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w', encoding='utf-8') as f:
        json.dump(values, f, indent=1)
    os.replace(part, path)


def hold(path, wait=0.0):
    """A lock, as an open file. It is held until the file is closed or this process ends, however it ends; None if another one holds it,
    also after `wait` seconds. Two are used: app.lock while the app runs, install.lock while something is installed"""
    lock, until = open(path, 'a', encoding='utf-8'), time.monotonic() + wait      # nothing is ever written into it
    while True:
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return lock
        except OSError:
            if time.monotonic() >= until:
                lock.close()
                return None
            time.sleep(0.2)


def put(address, timeout=5):
    """a PUT without a body to a page of this machine, past any proxy; None where nothing answers"""
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(urllib.request.Request(address, data=b'', method='PUT'), timeout=timeout) as answer:
            return answer.read().decode('utf-8', 'replace')
    except (OSError, HTTPException, ValueError):
        return None


def alive(pid):
    """whether a process is there"""
    if os.name == 'nt':                                          # there the question below would end it; and there the icon has no process of its own
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def end_running(home, wait=20):
    """Ends the app that runs from this folder, and waits until it and its icon have ended. False if none ran. It is asked over its page:
    the number of a process may be another program's by now"""
    app, until = read(home / 'running.json'), time.monotonic() + wait
    if not app.get('address') or put(app['address'] + 'stop') is None:
        return False
    while ((home / 'running.json').exists() or app.get('owner') and alive(app['owner'])) and time.monotonic() < until:
        time.sleep(0.2)
    return True


def end_process(home, wait=15):
    """Ends an app whose page does not answer, by the number of its process: its lock is held, so the number is still its own.
    True if the lock is free afterwards"""
    for how in ('SIGTERM', 'SIGKILL'):
        with suppress(OSError, KeyError, TypeError, AttributeError):         # there is no SIGKILL on Windows, where the first one is as hard
            os.kill(read(home / 'engine.json')['app'], getattr(signal, how))
        lock = hold(home / 'app.lock', wait)
        if lock is not None:
            lock.close()
            return True
    return False


def of_ours(home, card):
    """What a card names, if it is one of the two the app comes with; None for any other. The folder may be reached through a link"""
    for name, variables in (('eye', dict(FUNDUS_DR=str(home / 'eye'))), ('practice', {})):
        if Path(card).resolve() == (home / name / 'tool.yaml').resolve():
            return variables
    return None


def has_weights(home):
    """whether the eye classifier is there. Its card alone is none: `get_eye` puts that down first"""
    return all((home / 'eye' / name).is_file() for name in WEIGHTS[:2])


def end_left_behind(home):
    """An app that was killed could not end its MedGemma 2, which would stay in the memory. It is ended where it still answers at its
    address: a number of a process alone may be another program's by now. For whoever holds app.lock"""
    left = read(home / 'engine.json')
    with suppress(OSError, KeyError, ValueError):
        with socket.create_connection(('127.0.0.1', int(left['address'].rpartition(':')[2])), timeout=2):
            pass
        os.kill(left['pid'], signal.SIGTERM)
    for name in ('engine.json', 'running.json'):
        (home / name).unlink(missing_ok=True)


def take_over(home, wait=60):
    """Ends the app that runs, or is still starting, and holds its lock, so that no click on the icon starts it while its files are
    replaced. Returns the lock"""
    until, ended = time.monotonic() + wait, False
    while True:
        ended = end_running(home) or ended
        lock = hold(home / 'app.lock', wait=1)
        if lock is not None:
            break
        if time.monotonic() > until and not end_process(home):
            raise Stopped('The app runs and does not end. Restart the laptop, then start the same line again.')
    end_left_behind(home)
    if ended:
        say('  The app was running and has been ended.')
        time.sleep(2 if os.name == 'nt' else 0)                  # there a file in use cannot be replaced, and the process needs a moment to end
    return lock


def say(text):
    """a line of its own, over the one that shows how far MedGemma 2 is"""
    print(('\r\x1b[K' if sys.stdout.isatty() else '') + text, flush=True)


# ------------------------------------------------------------------------------------- what comes over the internet
def trust():
    """https trusts the certificates of this system. The Python that uv brings looks for them where Debian has them, and not every Linux does"""
    for bundle in ('/etc/ssl/certs/ca-certificates.crt', '/etc/pki/tls/certs/ca-bundle.crt', '/etc/ssl/ca-bundle.pem') if platform.system() == 'Linux' else ():
        if 'SSL_CERT_FILE' not in os.environ and Path(bundle).is_file():
            os.environ['SSL_CERT_FILE'] = bundle


def because(problem):
    """why nothing came, and what helps"""
    if 'CERTIFICATE_VERIFY_FAILED' in str(problem) and os.name == 'nt':
        return 'Windows does not know the certificate of that address yet. Open https://huggingface.co and https://github.com once in the browser.'
    if 'CERTIFICATE_VERIFY_FAILED' in str(problem):
        return ('This network opens https connections with a certificate of its own, as that of a hospital may. Try another network, or ask its IT department for '
                'the file of that certificate, and name it in the same line:  curl ... | SSL_CERT_FILE=/the/file.pem sh ')
    return 'Is the internet there? (%s)' % (str(problem) or type(problem).__name__)


class Progress:
    """how much of MedGemma 2 has come, as one line that is written over itself"""

    def __init__(self, total, clock=time.monotonic):
        self.total, self.have, self.clock, self.lock, self.seen = total, 0, clock, threading.Lock(), collections.deque(maxlen=20)

    def came(self, n):
        with self.lock:
            self.have += n

    def line(self):
        """called about once a second: the speed is that of the last twenty calls"""
        self.seen.append((self.clock(), self.have))
        seconds, came = self.seen[-1][0] - self.seen[0][0], self.seen[-1][1] - self.seen[0][1]
        speed, left = came / seconds if seconds > 0 else 0, self.total - self.have
        text = 'MedGemma 2  %3d %%  %.1f of %.1f GB' % (100 * self.have // self.total, self.have / 1e9, self.total / 1e9)
        if left <= 0:
            return text + ', being checked'
        return text + (', %.0f MB/s, about %s' % (speed / 1e6, minutes(left / speed)) if speed > 5e4 else ', waiting for the network' if len(self.seen) > 5 else '')


def minutes(seconds):
    return '%d seconds' % seconds if seconds < 90 else '%d minutes' % round(seconds / 60) if seconds < 5400 else '%.1f hours' % (seconds / 3600)


def checksum(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            if STOP.is_set():
                raise Stopped('stopped')
            h.update(block)
    return h.hexdigest()


def fetch(url, to, size, sha256, came=lambda n: None, tries=8, pause=2.0):
    """url -> the file `to`. It goes on where an earlier try stopped, for as long as something still comes, and the file has its
    name only when it is whole and has the right checksum."""
    part, failed = to.with_name(to.name + '.part'), 0
    to.parent.mkdir(parents=True, exist_ok=True)
    came(part.stat().st_size if part.exists() else 0)
    while True:
        have = part.stat().st_size if part.exists() else 0
        if have >= size:
            break
        try:
            request = urllib.request.Request(url, headers={'Range': 'bytes=%d-' % have} if have else {})
            with urllib.request.urlopen(request, timeout=30) as answer:
                if have and answer.status != 206:                # a server that does not know how to go on: from the beginning
                    came(-have)
                    have = 0
                with part.open('ab' if have else 'wb') as f:
                    while have < size:
                        block = answer.read(min(1 << 20, size - have))
                        if STOP.is_set():
                            raise Stopped('stopped')
                        if not block:
                            raise OSError('the connection ended early')
                        f.write(block)
                        came(len(block))
                        have, failed = have + len(block), 0
        except (OSError, HTTPException) as problem:              # an HTTPError is an OSError
            code, failed = getattr(problem, 'code', None), failed + 1
            if failed > tries or code in (401, 403, 404, 410) or 'CERTIFICATE_VERIFY_FAILED' in str(problem):
                raise Stopped('%s could not be fetched from %s. %s The same line again goes on from here.' % (to.name, url.split('/')[2], because(problem))) from None
            if code == 416:                                      # what is there cannot be the beginning of this file
                came(-have)
                part.unlink()
            STOP.wait(min(pause * 2 ** (failed - 1), 30))
            if STOP.is_set():
                raise Stopped('stopped') from None
    if part.stat().st_size != size or checksum(part) != sha256:
        part.unlink()
        raise Stopped('%s did not arrive as it was published: its checksum is another one, so it was thrown away. Try again.' % to.name)
    rename(part, to)


def rename(old, new, tries=50):
    """On Windows a virus scanner may still be reading what has just been written, and it cannot be renamed for a moment"""
    for n in range(tries):
        try:
            return old.replace(new)
        except PermissionError:
            if os.name != 'nt' or n == tries - 1:
                raise
            time.sleep(0.2)


def there(path, size, sha256):
    """whether a file is there and right. A checksum of 6 GB takes seconds: it is worked out once, and noted beside the file"""
    note = path.with_name(path.name + '.checked')
    if not path.is_file() or path.stat().st_size != size:
        return False
    now = '%s %d %d' % (sha256, size, path.stat().st_mtime_ns)
    if note.is_file() and note.read_text(encoding='utf-8') == now:
        return True
    if checksum(path) != sha256:
        return False
    note.write_text(now, encoding='utf-8')
    return True


def hugging_face_cache():
    """where other programs of this user keep what they fetched from Hugging Face"""
    home = Path(os.environ.get('HF_HOME') or Path.home() / '.cache' / 'huggingface')
    return Path(os.environ.get('HF_HUB_CACHE') or home / 'hub')


def cached(name):
    """the copies of a file of MedGemma 2 that lie there"""
    return sorted(hugging_face_cache().glob('models--%s/snapshots/*/%s' % (REPOSITORY.replace('/', '--'), name)))


def reuse(name, to, size, sha256):
    """MedGemma 2 may be on this laptop already, fetched by llama.cpp itself. Then the file gets a second name here and takes no more room"""
    for found in cached(name):
        try:
            found = found.resolve(strict=True)
            if found.stat().st_size != size:
                continue
            to.parent.mkdir(parents=True, exist_ok=True)
            to.unlink(missing_ok=True)
            os.link(found, to)
        except OSError:                                          # on another disk, or a broken link
            continue
        if there(to, size, sha256):
            return True
        to.unlink()
    return False


def get_model(home, progress):
    """MedGemma 2 -> models/. Returns where its two files are"""
    paths = {}
    for what, (name, size, sha256) in MODEL.items():
        paths[what] = to = home / 'models' / name
        if there(to, size, sha256) or reuse(name, to, size, sha256):
            progress.came(size)
            continue
        fetch('https://huggingface.co/%s/resolve/%s/%s' % (REPOSITORY, REVISION, name), to, size, sha256, progress.came)
        there(to, size, sha256)                                  # noted: not worked out again at the next update
    return paths


def get_lesion_model(home):
    """Public MIT-licensed pretrained binary fundus lesion localizer -> eye/fundus_lesions_pretrained.safetensors"""
    local_name, remote_name, size, sha256 = LESIONS_MODEL
    to = home / 'eye' / local_name
    if there(to, size, sha256):
        return to
    fetch('https://huggingface.co/%s/resolve/%s/%s' % (LESIONS_REPO, LESIONS_REV, remote_name), to, size, sha256)
    there(to, size, sha256)
    return to


def unpack(archive, folder):
    """an archive into a new folder; what would land outside of it is refused"""
    if archive.name.endswith('.zip'):
        with zipfile.ZipFile(archive) as z:                      # zipfile takes .. and drives out of the names itself
            z.extractall(folder)
    else:
        with tarfile.open(archive) as t:
            t.extractall(folder, filter='data')


def machine():
    """('Darwin', 'arm64') ...: the system and its chip, as ENGINES names them"""
    return platform.system(), platform.machine()


def get_engine(home):
    """llama.cpp -> llama/<build>/. Returns the path of llama-server, which has been started once to see that it runs here"""
    kind, sha256 = ENGINES[machine()]
    folder, name = home / 'llama' / BUILD, 'llama-server' + ('.exe' if os.name == 'nt' else '')
    found = next(iter(sorted(folder.rglob(name))), None)
    if found is None:
        archive, new = home / 'llama' / ('llama-%s-%s' % (BUILD, kind)), home / 'llama' / (BUILD + '.new')
        url = ENGINE % (BUILD, BUILD, kind)
        fetch(url, archive, length(url), sha256)
        shutil.rmtree(new, ignore_errors=True)
        unpack(archive, new)
        rename(new, folder)                                      # beside an earlier build, which stays until everything is there
        archive.unlink()
        found = next(iter(sorted(folder.rglob(name))), None)
        if found is None:
            raise Stopped('The archive of llama.cpp holds no %s.' % name)
    run([found, '--version'], 'llama.cpp does not run on this system' + (' (does it lack libgomp? sudo apt install libgomp1)' if platform.system() == 'Linux' else ''))
    return found


def length(url):
    """the size of a file as its server gives it"""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=30) as answer:
            return int(answer.headers['Content-Length'])
    except (OSError, HTTPException, TypeError, ValueError) as problem:
        raise Stopped('%s does not answer. %s' % (url.split('/')[2], because(problem))) from None


# ------------------------------------------------------------------------------------- other programs
def clean(home, **more):
    """The environment for uv and Python: everything into the folder, and nothing of another Python of this user. Nor PSModulePath: from
    PowerShell 7 it leads the older PowerShell, which makes the shortcut, to modules it cannot read"""
    env = {k: v for k, v in os.environ.items() if k.upper() not in ('VIRTUAL_ENV', 'CONDA_PREFIX', 'PYTHONPATH', 'PYTHONHOME', 'PSMODULEPATH') and not k.startswith(('UV_', 'PIP_'))}
    return dict(env, UV_NO_CONFIG='1', UV_SYSTEM_CERTS='1', UV_CACHE_DIR=str(home / 'cache'), UV_PYTHON_INSTALL_DIR=str(home / 'python'), UV_PYTHON_INSTALL_BIN='0', UV_PYTHON_INSTALL_REGISTRY='0',
                UV_TOOL_DIR=str(home / 'cache' / 'tools'), UV_MANAGED_PYTHON='1', **more)


def run(command, trouble, **how):
    """What another program says. Nobody is shown it, unless it fails: then `trouble` and its last lines are the message"""
    process = subprocess.Popen([str(c) for c in command], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8', errors='replace', **how)
    while True:
        try:
            said = process.communicate(timeout=0.5)[0]
            break
        except subprocess.TimeoutExpired:
            if STOP.is_set():
                process.terminate()
    if process.returncode:
        raise Stopped('stopped' if STOP.is_set() else '%s:\n  %s' % (trouble, '\n  '.join(said.strip().splitlines()[-12:]) or 'it ended with %d and said nothing' % process.returncode))
    return said


def get_package(home, uv, eye):
    """this repository -> source/, and the package with what it needs -> venv/. Returns the path of its Python"""
    source, new = home / 'source', home / 'source.new'
    shutil.rmtree(new, ignore_errors=True)
    new.mkdir()
    for name in ('src', 'examples'):                             # not everything: a developer's copy holds much more
        shutil.copytree(ROOT / name, new / name, ignore=shutil.ignore_patterns('__pycache__', '*.egg-info', 'cases', '*.npz', '*.limits.json'))
    for name in ('pyproject.toml', 'README.md', 'LICENSE', 'laptop.txt'):
        shutil.copy(ROOT / name, new / name)
    shutil.rmtree(source, ignore_errors=True)
    rename(new, source)
    python, how = python_of(home), dict(cwd=str(home), env=clean(home))
    if not python.exists():
        shutil.rmtree(home / 'venv', ignore_errors=True)
        run([uv, 'venv', '--quiet', '--python', PYTHON, 'venv'], 'The Python environment could not be made', **how)
    run([uv, 'pip', 'install', '--quiet', '--python', python, '--compile-bytecode', '--constraint', 'source/laptop.txt', '--build-constraint', 'source/laptop.txt', '--reinstall-package', 'medgemma-tools']
        + (['--torch-backend', 'cpu'] if platform.system() == 'Linux' else [])       # or it brings 3 GB for NVIDIA cards
        + ['./source[%s]' % ('fundus' if eye else 'torch')], 'The Python packages could not be installed', **how)
    return python


# ------------------------------------------------------------------------------------- the classifier
def same(a, b):
    return b.is_file() and a.read_bytes() == b.read_bytes()


def copy_card(source, folder):
    """The card and its code. Returns whether anything is new"""
    folder.mkdir(exist_ok=True)
    changed = [f for f in sorted(source.iterdir()) if f.is_file() and not same(f, folder / f.name)]
    for f in changed:
        shutil.copy(f, folder / f.name)
    return bool(changed)


def make_practice(home, python, again=True):
    """The practice classifier, examples/card: it finds a brighter square in grey noise. It is so small that it is trained here, in
    seconds, with its limits and the pictures it knows; `again` with every version, whose code may make it in another way.
    Everything after it is as with a real one. Returns its card."""
    folder = home / 'practice'
    card, table = folder / 'tool.yaml', folder / 'cases' / 'validation.csv'
    if copy_card(home / 'source' / 'examples' / 'card', folder) or again or not (folder / 'examples').is_dir():
        shutil.rmtree(folder / 'examples', ignore_errors=True)   # they are made last: a stop in between is seen by this
        trouble, how = 'The practice classifier could not be made', dict(env=clean(home, MEDGEMMA_TOOLS_DEVICE='cpu'))
        run([python, *ALONE, folder / 'make_cases.py'], trouble, **how)
        for step in ('calibrate', 'known'):
            run([python, *ALONE, '-m', 'medgemma_tools.cli', step, card, '--cases', table], trouble, **how)
        run([python, *ALONE, '-m', 'medgemma_tools.app', '--pick-examples', card], trouble, **how)
    return card


def signed_in(home, uv):
    """The hf command if this user is already signed in to Hugging Face; None otherwise (never prompts)"""
    hf, how = [str(uv), 'tool', 'run', '--quiet', '--python', PYTHON, '--from', HF, 'hf'], dict(env=clean(home))
    try:
        if subprocess.run(hf + ['auth', 'whoami'], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **how).returncode == 0:
            return hf
    except OSError:
        pass
    return None


def sign_in(home, uv):
    """To Hugging Face, unless this user is signed in: it shows a code and opens the browser. The sign-in is kept where that program keeps it"""
    found = signed_in(home, uv)
    if found is not None:
        return found
    hf, how = [str(uv), 'tool', 'run', '--quiet', '--python', PYTHON, '--from', HF, 'hf'], dict(env=clean(home))
    print('The weights of this classifier are not public. Sign in to Hugging Face with an account that may read them.', flush=True)
    try:
        keys = open('CONIN$' if os.name == 'nt' else '/dev/tty', encoding='utf-8')      # the first script comes in where the keys would
    except OSError:
        raise Stopped('There is no window here to sign in to Hugging Face. Start the line in a terminal.') from None
    with keys:
        if subprocess.run(hf + ['auth', 'login'], stdin=keys, **how).returncode:
            raise Stopped('The sign-in to Hugging Face did not work. The same line again asks once more.')
    return hf


def get_eye(home, python, where, hf):
    """The classifier of examples/fundus for whoever may have its weights. where: a folder that holds them, a repository on Hugging Face
    (OWNER/NAME), or None: they were fetched before. Returns its card. The weights of the tool that marks lesions (MARKER) come from the
    same place, if it holds them; a place without them takes none away."""
    folder, new, note = home / 'eye', home / 'eye.new', home / 'eye.new' / 'from.txt'
    copy_card(home / 'source' / 'examples' / 'fundus', folder)
    if where:                                                    # gathered first: old limits must not vouch for new weights
        if hf is None or not note.is_file() or note.read_text(encoding='utf-8') != where:       # else a download that was stopped goes on
            shutil.rmtree(new, ignore_errors=True)
        new.mkdir(exist_ok=True)
        note.write_text(where, encoding='utf-8')
        if hf is not None:
            with suppress(OSError):                              # it is shown the weights that are there, and fetches the 1 GB only if its own are others: then a new file takes this name
                os.link(folder / WEIGHTS[0], new / WEIGHTS[0])
            with suppress(OSError):                              # and those of the tool that marks lesions
                os.link(folder / MARKER[0], new / MARKER[0])
            run(hf + ['download', where, '--local-dir', new] + [word for name in WEIGHTS + MARKER for word in ('--include', name)], 'The weights could not be fetched', env=clean(home))
            if not (new / '.cache' / 'huggingface' / 'download' / (WEIGHTS[0] + '.metadata')).is_file():
                (new / WEIGHTS[0]).unlink(missing_ok=True)       # it has no such file there: these are the old weights still, and the limits beside them are of others
            if not (new / '.cache' / 'huggingface' / 'download' / (MARKER[0] + '.metadata')).is_file():
                (new / MARKER[0]).unlink(missing_ok=True)        # the same for the marks: these are the ones that were there
        for name in WEIGHTS + MARKER if hf is None else ():
            if (Path(where) / name).is_file():
                shutil.copyfile(Path(where) / name, new / name)  # no second name for the same file: they may be trained on where they are
        if not (new / MARKER[0]).is_file():                      # limits of marks without their weights are of others
            (new / MARKER[1]).unlink(missing_ok=True)
    lacking = [name for name in WEIGHTS[:2] if not ((new if where else folder) / name).is_file()]
    if lacking:
        raise Stopped('%s holds no %s.' % (where or folder, ' and no '.join(lacking)))
    if where:
        weights, marks = folder / WEIGHTS[0], folder / MARKER[0]
        # Both are compared before anything is taken away: reading a file can be stopped (Ctrl-C), and between taking away what
        # belongs to the old weights and bringing in the new set nothing may stand that can
        others = not weights.is_file() or checksum(weights) != checksum(new / WEIGHTS[0])
        other_marks = (new / MARKER[0]).is_file() and not (marks.is_file() and checksum(marks) == checksum(new / MARKER[0]))
        if others:
            for name in WEIGHTS[1:]:                             # what was made for other weights
                (folder / name).unlink(missing_ok=True)
        if other_marks:
            (folder / MARKER[1]).unlink(missing_ok=True)         # of the marks that were there: beside the new ones it would stop every start
        for name in WEIGHTS + MARKER:
            if (new / name).is_file():
                rename(new / name, folder / name)
        shutil.rmtree(new, ignore_errors=True)
    run([python, *ALONE, folder / 'limits.py'], 'The limits of the classifier could not be set', env=clean(home, FUNDUS_DR=str(folder)))
    if not (folder / WEIGHTS[2]).is_file():
        say('  Note: %s holds no %s, so the classifier answers a picture of anything. examples/fundus/README.md says how to make it.' % (where or folder, WEIGHTS[2]))
    if not (folder / MARKER[0]).is_file():
        say('  Note: %s holds no %s, so the images are read without marks of where lesions are. examples/fundus/README.md says what it is.' % (where or folder, MARKER[0]))
    return folder / 'tool.yaml'


# ------------------------------------------------------------------------------------- the icon
APPLET = '''-- Made by install.py. It starts the app, stands for it in the Dock, and the app ends with it (--owner).
-- Every click starts one, which only shows the page if another one runs already. app.<number of this icon>.pid names those it started:
-- it ends when none of them is left.
property folder_ : %(home)s
property start_ : "venv/bin/python -I -m medgemma_tools.app --owner $PPID"

on run
	do shell script "cd " & quoted form of folder_ & " && { rm -f problem.txt; " & start_ & " > app.log 2>&1 & echo $! > app.$PPID.pid; }"
end run

on reopen
	do shell script "cd " & quoted form of folder_ & " && { " & start_ & " >> app.log 2>&1 & echo $! >> app.$PPID.pid; }"
end reopen

on idle
	set running_ to do shell script "cd " & quoted form of folder_ & " && for one in $(cat app.$PPID.pid); do kill -0 $one 2> /dev/null && echo $one; done; true"
	set problem to do shell script "cd " & quoted form of folder_ & " && { cat problem.txt 2> /dev/null; rm -f problem.txt; }; true"
	if problem is not "" then
		activate
		display dialog problem buttons {"OK"} default button 1 with title %(name)s with icon caution
	end if
	if running_ is "" then quit
	return 3
end idle

on quit
	try
		do shell script "rm -f " & quoted form of folder_ & "/app.$PPID.pid"
	end try
	continue quit
end quit
'''
DESKTOP = '''[Desktop Entry]
Type=Application
Name=%(name)s
Comment=MedGemma 2 with your classifier, on this laptop
Exec="%(python)s" -I -m medgemma_tools.app --window
Icon=%(icon)s
Terminal=true
Categories=Science;MedicalSoftware;
'''
SHORTCUT = '''$shell = New-Object -ComObject WScript.Shell
foreach ($place in 'Desktop', 'Programs') {
    $link = $shell.CreateShortcut((Join-Path ([Environment]::GetFolderPath($place)) ($env:MGT_NAME + '.lnk')))
    $link.TargetPath = $env:MGT_PYTHON
    $link.Arguments = '-I -m medgemma_tools.app --window'
    $link.WorkingDirectory = $env:MGT_HOME
    $link.IconLocation = $env:MGT_ICON
    $link.Save()
}'''


def of_mac(program):
    """a program that every Mac has, and not another one of its name that came with something else"""
    return shutil.which(program, path=os.defpath) or program


def quoted(text):
    """a text of AppleScript"""
    return '"%s"' % str(text).replace('\\', '\\\\').replace('"', '\\"')


def app_of_mac():
    """what is clicked on a Mac; None on other systems"""
    places = Path(os.environ.get('MEDGEMMA_TOOLS_APPS') or Path.home() / 'Applications')
    return places / (NAME + '.app') if platform.system() == 'Darwin' else None


def make_icon(home, python):
    """What is clicked to start the app. It is made on this laptop, not fetched, so the system has no reason to ask whether it can be trusted.
    Returns (what to open, where it is in words)"""
    system, trouble = platform.system(), 'The icon could not be made'
    icon = home / ('icon' + {'Darwin': '.icns', 'Windows': '.ico'}.get(system, '.png'))
    run([python, *ALONE, '-m', 'medgemma_tools.icon', icon], trouble, env=clean(home))
    if system == 'Darwin':
        app, new, script = app_of_mac(), home / 'icon.app', home / 'icon.applescript'
        app.parent.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(new, ignore_errors=True)
        script.write_text(APPLET % dict(home=quoted(home), name=quoted(NAME)), encoding='utf-8')
        run([of_mac('osacompile'), '-s', '-o', new, script], trouble)
        plist, inside = new / 'Contents' / 'Info.plist', new / 'Contents' / 'Resources'
        shutil.copy(icon, inside / 'applet.icns')
        (inside / 'Assets.car').unlink(missing_ok=True)          # the system's own picture for such an app, which would be shown instead
        subprocess.run([of_mac('plutil'), '-remove', 'CFBundleIconName', str(plist)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for key, value in (('CFBundleIdentifier', 'io.github.zijcheng.plug-medical-tools'), ('CFBundleName', NAME)):
            run([of_mac('plutil'), '-replace', key, '-string', value, plist], trouble)
        run([of_mac('codesign'), '--force', '--sign', '-', new], trouble)
        shutil.rmtree(app, ignore_errors=True)
        shutil.move(str(new), str(app))
        return app, '%s, in the folder %s' % (NAME, '~/Applications' if app.parent == Path.home() / 'Applications' else app.parent)
    if system == 'Windows':
        run(['powershell', '-NoProfile', '-NonInteractive', '-Command', SHORTCUT], trouble, env=clean(home, MGT_NAME=NAME, MGT_PYTHON=str(python), MGT_HOME=str(home), MGT_ICON=str(icon)))
        return None, '%s, on the desktop and in the start menu' % NAME
    places = Path(os.environ.get('XDG_DATA_HOME') or Path.home() / '.local' / 'share') / 'applications'
    places.mkdir(parents=True, exist_ok=True)
    (places / 'plug-medical-tools.desktop').write_text(DESKTOP % dict(name=NAME, python=python, icon=icon), encoding='utf-8')
    return None, '%s, among your applications' % NAME


# ------------------------------------------------------------------------------------- the whole
def memory():
    """bytes of memory of this laptop, or None"""
    try:
        if os.name != 'nt':
            return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(name, ctypes.c_ulonglong) for name in ('total', 'free', 'a', 'b', 'c', 'd', 'e')]
        status = Status(length=ctypes.sizeof(Status))
        return status.total if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None
    except (OSError, ValueError, AttributeError):
        return None


def check_laptop(home, eye=False, anyway=False):
    """Stopped where this laptop cannot run the app, before anything large is fetched"""
    kind, has = machine(), memory()
    if kind not in ENGINES:
        raise Stopped('This app needs a Mac with an Apple chip (M1 or newer), or a PC with Windows or Linux. This is %s.' % ('a Mac with an Intel chip' if kind[0] == 'Darwin' else ' '.join(kind)))
    if kind[0] == 'Darwin' and int(platform.mac_ver()[0].split('.')[0] or 0) < (15 if eye else 14):
        raise Stopped('This app needs macOS %d or newer; this Mac has %s.' % (15 if eye else 14, platform.mac_ver()[0]))
    if has is not None and has < 11 << 30 and not anyway:
        raise Stopped('This laptop has %.0f GB of memory. MedGemma 2 fills 7 GB alone, so the app needs 16. To try it all the same:\n  %s' % (has / (1 << 30), line_with('--anyway')))
    if kind[0] == 'Windows':
        library = Path(os.environ.get('SYSTEMROOT') or 'C:\\Windows') / 'System32'
        if not all((library / name).is_file() for name in ('msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll')):
            raise Stopped('This Windows lacks the Visual C++ runtime, which MedGemma 2 and PyTorch need. It is free and comes from Microsoft:\n  https://aka.ms/vs/17/release/vc_redist.x64.exe\n'
                          'Install it, then start the same line again.')
    home.mkdir(parents=True, exist_ok=True)
    if os.name != 'nt':
        home.chmod(0o700)
    free, need = shutil.disk_usage(home).free, 0 if python_of(home).exists() else REST
    for name, size, _ in MODEL.values():
        here = [f.stat().st_size for f in (home / 'models' / name, home / 'models' / (name + '.part')) if f.is_file()]
        need += 0 if cached(name) else size - max(here, default=0)
    if free < need:
        raise Stopped('There is too little room on this disk: %.1f GB are free, and the app still needs %.1f GB.' % (free / 1e9, need / 1e9))


def together(jobs, progress, every=1.0):
    """Runs the jobs [(what it is, function)] side by side and returns what each gave, in their order. It writes which are ready and, as long
    as the last job runs, how far that one is. When one fails, the others end too."""
    shown, wait = sys.stdout.isatty(), concurrent.futures.wait
    over = '\r\x1b[K' if shown else ''                           # over the line that is there; in a file, line after line
    with concurrent.futures.ThreadPoolExecutor(len(jobs)) as pool:
        running, last = {pool.submit(job): what for what, job in jobs}, 0.0
        order = list(running)
        try:
            while running:
                for job in wait(running, timeout=every, return_when=concurrent.futures.FIRST_COMPLETED)[0]:
                    job.result()                                 # raises what it raised
                    print('%s  ready: %s' % (over, running.pop(job)), flush=True)
                if order[-1] in running and (shown or time.monotonic() - last > 30):
                    print('%s  %s' % (over, progress.line()), end='' if shown else '\n', flush=True)
                    last = time.monotonic()
        except BaseException:
            STOP.set()
            print(end='\n' if shown else '', flush=True)
            raise
        return [job.result() for job in order]


def commit_of(archive):
    """[the commit the files of an archive are of, its day]: GitHub writes both into it. None for an archive from elsewhere"""
    try:
        if archive.name.endswith('.zip'):
            with zipfile.ZipFile(archive) as z:
                found, day = z.comment.decode('ascii', 'replace'), '%d-%02d-%02d' % z.infolist()[0].date_time[:3]
        else:
            with tarfile.open(archive) as t:
                day = time.strftime('%Y-%m-%d', time.gmtime(t.next().mtime))
                found = t.pax_headers.get('comment', '')
        return [found, day] if re.fullmatch('[0-9a-f]{40}', found) else None
    except (OSError, IndexError, AttributeError, tarfile.TarError, zipfile.BadZipFile):
        return None


def version():
    """`commit_of` the archive these files came in; None if they came another way"""
    return next(filter(None, (commit_of(folder / name) for folder in (ROOT.parent, ROOT.parent.parent) for name in ('files.tar.gz', 'files.zip'))), None)


def newest(home):
    """The newest files of the repository -> a folder of their own, as the first script makes one: files.tar.gz, and what is in it"""
    trust()
    new = Path(tempfile.mkdtemp(prefix='new.', dir=home))
    try:
        with urllib.request.urlopen(os.environ.get('MEDGEMMA_TOOLS_FILES') or FILES, timeout=30) as answer, open(new / 'files.tar.gz', 'wb') as f:
            shutil.copyfileobj(answer, f)
        unpack(new / 'files.tar.gz', new / 'files')
    except (OSError, HTTPException, EOFError, tarfile.TarError) as problem:
        shutil.rmtree(new, ignore_errors=True)
        raise Stopped('The newest version could not be fetched. %s' % because(problem)) from None
    return new


def tidy(home):
    """The files this install came in are needed no longer, nor are those of one that was stopped. Those of another window, which may
    be at work, are only seconds old"""
    for folder in home.glob('new.*'):
        with suppress(OSError):
            if folder.resolve() in ROOT.parents or time.time() - folder.stat().st_mtime > 3600:
                shutil.rmtree(folder, ignore_errors=True)
    for path in home.glob('app.*.pid'):                          # of an icon that was killed
        with suppress(OSError, ValueError):
            if not alive(int(path.name.split('.')[1])):
                path.unlink()


def update(home):
    """What the line of the README does, from the page of the app: the newest version is installed by a process of its own, which ends this
    app and starts it again, also if something goes wrong. Returns that process; None if this is the newest version."""
    new = newest(home)
    now, have, script = commit_of(new / 'files.tar.gz'), read(home / 'settings.json').get('version'), next(iter(sorted(new.rglob('install.py'))), None)
    if now and have and now[0] == have[0]:                       # the commit; its day is another one in an archive of the other kind
        shutil.rmtree(new, ignore_errors=True)
        return None
    if script is None:
        shutil.rmtree(new, ignore_errors=True)
        raise Stopped('The newest version holds no install.py.')
    command = [str(home / ('uv.exe' if os.name == 'nt' else 'uv')), 'run', '--quiet', '--no-project', '--managed-python', '--python', PYTHON, str(script), '--from-page']
    env = clean(home, MEDGEMMA_TOOLS_HOME=str(home))
    if os.name == 'nt':
        return subprocess.Popen(command, env=env, creationflags=subprocess.CREATE_NEW_CONSOLE)
    with open(home / 'update.log', 'wb') as log:
        return subprocess.Popen(command, env=env, start_new_session=True, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)


def install(home, eye=None, anyway=False):
    """Everything -> home. eye: where the weights of examples/fundus are. Returns (what to open, where the icon is)"""
    before, now = read(home / 'settings.json'), version()
    if eye:
        folder = Path(os.environ.get('MEDGEMMA_TOOLS_FROM') or '.').absolute() / Path(eye).expanduser()
        if not folder.is_dir() and not re.fullmatch(r'[\w.-]+/[\w.-]+', eye):
            raise Stopped('--eye %s is neither a folder nor a repository on Hugging Face (OWNER/NAME).' % eye)
        eye = str(folder) if folder.is_dir() else eye
    has_eye = bool(eye) or has_weights(home)
    check_laptop(home, has_eye, anyway or bool(before))          # where it is installed it has been running
    uv = home / ('uv.exe' if os.name == 'nt' else 'uv')
    if not uv.is_file():
        raise Stopped('Start install.sh or install.ps1: it fetches uv first, which is not in %s.' % home)
    one = hold(home / 'install.lock', wait=1)
    if one is None:
        raise Busy('Another window is installing the app already, or its page is updating it. Let that finish; this window can be closed.')
    with one:
        say('%s goes into %s: about 7 GB, nearly all of it MedGemma 2.\n'
            'MedGemma 2 is Google\'s, under terms of its own: %s\nInstalling it means that you accept them. Ctrl-C stops; the same line goes on from there.\n' % (NAME, home, TERMS))
        saved = before.get('eye_source') if has_eye else None
        refresh, hf, eye_source = None, None, eye or saved
        if eye:
            hf = sign_in(home, uv) if not Path(eye).is_dir() else None
        elif saved:
            if Path(saved).is_dir():
                refresh = saved
            elif re.fullmatch(r'[\w.-]+/[\w.-]+', saved):
                hf = signed_in(home, uv)
                refresh = saved if hf is not None else None
        with take_over(home):
            return put_together(home, uv, before, now, eye, has_eye, hf, refresh=refresh, eye_source=eye_source)


def put_together(home, uv, before, now, eye, has_eye, hf, refresh=None, eye_source=None):
    """what `install` does once it has the folder to itself"""
    kind = 'the eye classifier' if has_eye else 'a practice classifier'

    def classifier():
        python = get_package(home, uv, has_eye)
        if has_eye:
            if eye is None and refresh:
                try:
                    card = get_eye(home, python, refresh, hf)
                except Stopped as why:
                    if STOP.is_set():
                        raise
                    note = 'Could not refresh the eye classifier and segmentator weights from %s (%s); kept the ones already installed.' % (refresh, why)
                    say('  Note: ' + note)
                    (home / 'update.txt').write_text(note, encoding='utf-8')
                    card = get_eye(home, python, None, None)
            else:
                card = get_eye(home, python, eye, hf)
            try:
                get_lesion_model(home)
            except Stopped as why:
                if STOP.is_set():
                    raise
                say('  Note: could not fetch the pretrained lesion localizer (%s); the eye classifier still runs without it.' % why)
        else:
            card = make_practice(home, python, again=not now or now != before.get('version'))
        own = Path(before.get('tool') or card)
        if eye or of_ours(home, own) is not None:
            return python, card
        if own.is_file():                                        # a classifier of their own, named with `app --tool`: it is kept
            return python, own
        note = 'Your classifier %s is not there now, so %s takes its place. When it is back:  %s' % (own, kind, command_with(home, '--tool "%s"' % own))
        say('  Note: ' + note)
        (home / 'update.txt').write_text(note, encoding='utf-8')     # the page says it too
        return python, card
    (home / 'update.txt').unlink(missing_ok=True)                # of an update that failed, if no page has shown it
    progress = Progress(sum(size for _, size, _ in MODEL.values()))
    engine, (python, tool), model = together([('llama.cpp, which runs MedGemma 2', lambda: get_engine(home)), ('the program, with ' + kind, classifier),
                                              ('MedGemma 2', lambda: get_model(home, progress))], progress)
    named = of_ours(home, tool)
    settings = dict(engine=str(engine), **{k: str(v) for k, v in model.items()}, tool=str(tool), key=before.get('key') or secrets.token_urlsafe(18),
                    environment=(before.get('environment') or {}) if named is None else named, version=now)
    if eye_source:
        settings['eye_source'] = eye_source
    write(home / 'settings.json', settings)
    try:
        app, where = make_icon(home, python)
        say('  ready: the icon')
    except Stopped as why:                                       # everything else is there, and it runs without one
        app, where = None, None
        say('  Note: %s\n  The app starts without it too:  %s' % (why, command_with(home, '')))
    old = [path for path in (home / 'llama').iterdir() if path.name != BUILD]        # only now is there a newer one that runs
    for path in old + [home / left for left in ('cache', 'icon.applescript', 'update.log')]:
        shutil.rmtree(path, ignore_errors=True) if path.is_dir() else path.unlink(missing_ok=True)
    return app, where


def start(home, app):
    """what a click on the icon does"""
    command = [str(python_of(home)), '-I', '-m', 'medgemma_tools.app']
    if app is not None and app.exists():                         # it may have been moved
        subprocess.run([of_mac('open'), '-n', str(app)], check=False)        # -n: also while the old one still shows a message
    elif os.name == 'nt':
        subprocess.Popen(command + ['--window'], cwd=str(home), creationflags=subprocess.CREATE_NEW_CONSOLE)
    else:
        os.execv(command[0], command)                            # in this window, until it is closed


def main(argv=None):
    ap = argparse.ArgumentParser(prog='install', description='Puts the app, MedGemma 2 and a classifier on this laptop.')
    ap.add_argument('--eye', metavar='WHERE', help='with the eye classifier of examples/fundus, whose weights are not public: the repository on Hugging Face that holds them '
                                                   '(OWNER/NAME; you are asked to sign in), or a folder')
    ap.add_argument('--anyway', action='store_true', help='also on a laptop with little memory')
    ap.add_argument('--no-start', action='store_true', help='do not start the app at the end')
    ap.add_argument('--from-page', action='store_true', help=argparse.SUPPRESS)      # `update` started it: nobody sees what it prints
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(errors='backslashreplace')
    home, began = default_home(), time.monotonic()
    trust()
    try:
        try:
            app, where = install(home, a.eye, a.anyway)
        finally:
            tidy(home)
    except KeyboardInterrupt:
        print('\nStopped. The same line again goes on from here.', file=sys.stderr)
        return 130
    except Exception as problem:
        if not isinstance(problem, (Stopped, OSError)):
            traceback.print_exc()
        why = str(problem) if isinstance(problem, Stopped) else '%s: %s' % (type(problem).__name__, problem)
        print('\nIt could not be finished. %s' % why, file=sys.stderr)
        if a.from_page and not isinstance(problem, Busy) and (home / 'settings.json').is_file():     # the version that was there starts again, and says it
            (home / 'update.txt').write_text('The update could not be finished. %s' % why, encoding='utf-8')
            end_running(home)
            start(home, app_of_mac())
        return 1
    print('\nReady after %s.%s' % (minutes(time.monotonic() - began), ' Click the icon to start it: %s.' % where if where else ''))
    if not a.no_start:
        print('It starts now, and the page opens in your browser.', flush=True)
        start(home, app)
    return 0


if __name__ == '__main__':
    sys.exit(main())
