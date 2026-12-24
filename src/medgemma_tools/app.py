"""The app on a laptop, as install.py put it together: one click starts MedGemma 2 and the page, and opens the browser.

    medgemma-tools app                          what the icon does. An app that runs already is only shown again
    medgemma-tools app --tool my/tool.yaml      with a classifier of your own, from now on
    medgemma-tools app --stop                   ends the one that runs

The page is the one of phone.py, for this laptop alone. Behind it are the classifier, in this process, and MedGemma 2, in a program
beside it (llama.cpp). Both answer 127.0.0.1 only, and nothing is sent anywhere. MedGemma 2 leaves the memory after ten minutes
without an image and comes back with the next one. All of it ends together: with the icon in the Dock of a Mac, elsewhere with the
window the icon opened. The page can end it too.

A classifier can bring pictures to try: the images in a folder `examples` beside its card are offered on the page, under the names
of their files.

It can also bring a tool that marks WHERE lesions are (segment.py): a card `lesions.yaml` beside its own. Under the app's
MedRAX-style triage-first workflow, the classifier runs first; MedGemma 2 then inspects the image and classifier output and
decides itself whether to invoke the marking tool to outline suspicious regions before reviewing the image (no hardcoded
localization threshold). The page shows the marked image with the report when localized. Where the weights that card names are not
there, the app runs without it and says so.
"""
import argparse
import html
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from contextlib import contextmanager, suppress
from pathlib import Path

from .install import (NAME, Stopped, alive, command_with, default_home, end_left_behind, end_process, end_running, has_weights, hold, of_mac, of_ours, read,
                      take_over, update, write)

PORT = 47800                                                     # of the page, where it is free: a bookmark holds from one start to the next
IDLE = 600                                                       # seconds without an image after which MedGemma 2 leaves the memory
MODEL = 'medgemma-2-E4B-it'
BUSY = 'The app is being installed or updated at this moment.'
NO_LIMITS = 'This classifier has no limits yet, so every image goes to a doctor. Validation cases set them, with: medgemma-tools calibrate'
MARKS = 'lesions.yaml'                                           # beside the card of a classifier: the card of a tool that marks where lesions are
NO_MARKS = 'The tool that marks lesions is not installed (its weights are not there), so the image is read without marks.'
# How llama.cpp runs MedGemma 2: as in the README, which says why
OPTIONS = ('--image-min-tokens 1120 --image-max-tokens 1120 --reasoning on --reasoning-budget 512 -np 1 -c 12288 -cram 0 --cors-origins localhost').split()


def home_of():
    """the folder this app was installed in: that of the Python that runs it, else the usual one"""
    here = Path(sys.prefix).parent
    return here if (here / 'settings.json').is_file() else default_home()


class Engine:
    """MedGemma 2 in llama.cpp, a program beside this one that answers this laptop alone"""

    def __init__(self, program, model, eyes, log, idle=IDLE):
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            self.address = 'http://127.0.0.1:%d' % probe.getsockname()[1]
        self.log = log                                           # errors alone, -lv 1: a warning can hold what MedGemma wrote about an image
        with open(log, 'wb') as out:
            self.process = subprocess.Popen([program, '-m', model, '--mmproj', eyes, *OPTIONS, '--host', '127.0.0.1', '--port', self.address.rpartition(':')[2],
                                             '--sleep-idle-seconds', str(idle), '--no-ui', '--offline', '-lv', '1'], stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)

    def wait(self):
        """True when it can answer, False if it has ended instead"""
        from .llm import ask
        while self.process.poll() is None:
            try:
                ask(self.address + '/health', timeout=5).close()
                return True
            except OSError:                                      # nobody listens yet, or 503: the model is being loaded
                time.sleep(0.3)
        return False

    def last_words(self):
        with open(self.log, encoding='utf-8', errors='replace') as f:
            return '\n'.join(f.read()[-2000:].strip().splitlines()[-4:])

    def close(self):
        self.process.terminate()
        try:
            self.process.wait(10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def keepers():
    """the programs that keep this laptop awake for as long as they run. Each ends with this app, also if that is killed"""
    if platform.system() == 'Darwin':
        return [[of_mac('caffeinate'), '-i', '-w', str(os.getpid())]]
    ours = ['tail', '--pid=%d' % os.getpid(), '-f', '/dev/null']     # GNOME goes by the first, the other desktops and systemd by the second
    ways = [['gnome-session-inhibit', '--inhibit', 'idle:suspend', '--reason', 'An image is being read'], ['systemd-inhibit', '--what=idle:sleep', '--who=' + NAME, '--why=An image is being read']]
    return [way + ours for way in ways if shutil.which(way[0])] if platform.system() == 'Linux' else []


@contextmanager
def awake():
    """The laptop does not fall asleep while an image is read: that takes minutes in which nobody touches it"""
    windows = platform.system() == 'Windows'
    if windows:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    at_work = [subprocess.Popen(keeper, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True) for keeper in keepers()]
    try:
        yield
    finally:
        for keeper in at_work:
            with suppress(ProcessLookupError, PermissionError):  # it has ended by itself: this desktop does not know it
                os.killpg(keeper.pid, signal.SIGTERM)            # with the `tail` behind it
            keeper.wait()
        if windows:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def show(home, wait=1, browser=True):
    """opens the page of the app that runs in the browser. False if none answers"""
    from .llm import ask
    until = time.monotonic() + wait
    while time.monotonic() < until:
        address = read(home / 'running.json').get('address')
        try:
            if address:
                ask(address, timeout=5).close()
                if browser:
                    open_browser(address)
                return True
        except OSError:                                          # left by an app that did not end as it should
            pass
        time.sleep(0.3)
    return False


def open_browser(address):
    if platform.system() == 'Darwin':
        subprocess.run([of_mac('open'), address], check=False)
    elif os.name == 'nt' or os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'):       # without a desktop it would be a browser in this terminal
        webbrowser.open(address)


def examples_of(card):
    """[(name, the bytes of an image)]: the pictures beside a card that the page offers"""
    from .pages import FILES
    return [(f.stem, f.read_bytes()) for f in sorted((Path(card).parent / 'examples').glob('*')) if f.suffix.lower() in FILES and not f.name.startswith('.')][:6]


def marker_of(card):
    """(the tool that marks lesions, or None; whether its card is there). A classifier brings it as the card `lesions.yaml` beside its
    own. Without the weights that card names there is no tool: they come apart from the classifier's."""
    from .cards import load_card, tool_from_card, within
    path = Path(card).parent / MARKS
    if not path.is_file():
        return None, False
    marks = load_card(path)
    if not marks.get('kinds'):
        raise ValueError('%s is no card of a tool that marks lesions (it names no `kinds`). A card of that name beside a classifier\'s is taken for '
                         'one: give another card another name.' % path)
    if marks.get('checkpoint') and not Path(within(marks, marks['checkpoint'])).is_file():
        return None, True
    return tool_from_card(marks), True


def tools_of(card):
    """(the tools of the app in the order an agent takes them, whether the card of a marking tool is there): the classifier of
    `card`, and before it the tool that marks lesions, if the card brings one with its weights. What the app could not start with is
    refused here, before a card is kept and at every start: a card that itself marks lesions in the place of a classifier's (nothing
    would decide), a lesions.yaml beside it that is no card of a marking tool, a pair an agent refuses (two tools of one name), and
    a tool that reads another field of a case than its image (the page of the app gives it nothing else)."""
    from .agent import Agent
    from .cards import tool_from_card
    tool = tool_from_card(card, show_limits=False)               # MedGemma decides without them; the guard checks its decision against them
    if getattr(tool, 'first', False):
        raise ValueError("%s marks lesions, and the app needs the card of a classifier: its findings and limits decide what goes out. A card named %s "
                         "beside the classifier's is taken in by itself." % (tool.name, MARKS))
    marker, brought = marker_of(card)
    tools = [tool] if marker is None else [marker, tool]
    other = [t.name for t in tools if getattr(t, 'input', 'image') != 'image']
    if other:
        raise ValueError('a case of the app is an image; these tools read another field of the case: %s' % ', '.join(other))
    Agent(None, tools, require_validated=True, second_try=True, report=True)             # no model is asked here: what an agent refuses is said now
    return tools, brought


def pick_examples(card, among=100):
    """For the practice classifier: of its first test cases, the clearest one with a spot, the clearest without, and one it cannot
    decide -> the folder `examples` beside its card. Of those with the same probability, the one with the most contrast: the
    classifier is sure of a spot long before MedGemma sees it"""
    from PIL import Image
    from .cards import tool_from_card
    from .cli import read_cases
    from .tool import UNLIKE
    tool, folder, best = tool_from_card(card), Path(card).parent, {}
    wanted = {'present': ('clear ' + tool.findings[0], lambda p: -p), 'refer': ('hard to tell', lambda p: abs(p - 0.5)), 'absent': ('no ' + tool.findings[0], lambda p: p)}
    for n, case in zip(range(among), read_cases(folder / 'cases' / 'test.csv')):
        answer, verdicts = tool.run(case)
        verdict, p, image = verdicts[tool.findings[0]], answer['findings'][0]['probability'], folder / 'cases' / 'images' / ('test_%d.png' % n)
        with Image.open(image) as picture:
            low, high = picture.convert('L').resize((8, 8), Image.BOX).getextrema()      # of the mean of each part: a spot counts, noise does not
        rank = wanted[verdict][1](p), low - high
        if UNLIKE not in answer and (verdict not in best or rank < best[verdict][0]):
            best[verdict] = rank, image
    lacking = sorted(set(wanted) - set(best))
    if lacking:
        raise SystemExit('Among %d test cases none is: %s' % (among, ', '.join(lacking)))
    shutil.rmtree(folder / 'examples', ignore_errors=True)
    (folder / 'examples').mkdir()
    for verdict, (_, image) in best.items():
        shutil.copy(image, folder / 'examples' / (wanted[verdict][0] + '.png'))


def foot_of(home, tool, settings, marker=None, lacking=False):
    """the lines at the end of the page: what the cards say of themselves (the classifier's, and that of a tool that marks lesions;
    lacking: such a card is there, its weights are not), an update that went wrong, and which version this is"""
    e, version, failed = html.escape, settings.get('version'), home / 'update.txt'
    lines = [one.card['notes'] for one in (tool, marker) if one is not None and one.card.get('notes')]
    if not tool.limits:
        lines.append(NO_LIMITS)
    if lacking:
        lines.append(NO_MARKS)
    if failed.is_file():
        lines.append(failed.read_text(encoding='utf-8'))
        failed.unlink()
    button = '<button type="button" class="mgt-press" data-go="/%s/%%s">%%s</button>' % e(settings['key'])
    return [e(line) for line in lines] + ['%s %s &middot; %s' % (e('Version %s of %s.' % (version[0][:7], version[1]) if version else 'This version has no number.'),
                                                                 button % ('update', 'Update'), button % ('stop', 'Quit'))]


def serve(home, owner=None, browser=True, engine=Engine):
    """Starts MedGemma 2 and the page, and runs until it is stopped: by `--stop`, Ctrl-C, or the end of `owner`, the process of the icon.
    Stopped if MedGemma 2 ends by itself."""
    end_left_behind(home)                                        # first: `end_process` goes by the file that this removes
    from .agent import Agent
    from .llm import OpenAIServer
    from .phone import Server, interrupted, server
    settings = read(home / 'settings.json')
    lacking = [name for name in ('engine', 'model', 'eyes', 'tool', 'key') if name not in settings] or [
        settings[name] for name in ('engine', 'model', 'eyes', 'tool') if not Path(settings[name]).is_file()]
    if lacking:
        raise Stopped('The app is not complete, %s is missing. Install it again: https://github.com/zijcheng/plug-medical-tools' % lacking[0])
    os.environ.update(settings.get('environment') or {})
    for name in ('SIGTERM', 'SIGHUP'):                           # stopped from outside, or its window closed: as after Ctrl-C
        if hasattr(signal, name) and threading.current_thread() is threading.main_thread():
            signal.signal(getattr(signal, name), interrupted)
    medgemma = engine(settings['engine'], settings['model'], settings['eyes'], home / 'medgemma.log')       # first: it loads while the classifier does
    stop, ended, updating, one = threading.Event(), [], [], threading.Lock()
    httpd = None
    try:
        write(home / 'engine.json', dict(address=medgemma.address, pid=medgemma.process.pid, app=os.getpid()))
        tools, brought = tools_of(settings['tool'])
        tool, marker = tools[-1], tools[0] if len(tools) > 1 else None          # the marker first: MedGemma asks it first, and is shown its marks
        agent = Agent(OpenAIServer(medgemma.address + '/v1', MODEL), tools, require_validated=True, second_try=True, report=True, triage_first=True)
        read_one = agent.run

        def run(*case, **how):
            with awake():
                return read_one(*case, **how)
        agent.run = run
        try:
            Server(('127.0.0.1', PORT), None).server_close()
            port = PORT
        except OSError:                                          # another program has it
            port = 0
        httpd, cases, address = server(agent, '127.0.0.1', port, settings['key'], examples=examples_of(settings['tool']),
                                       foot=foot_of(home, tool, settings, marker, brought and marker is None))
        cases.way, cases.starting = 'It is read on this laptop and goes nowhere else. Leave the laptop open and plugged in meanwhile. The report is kept for an hour: print it to keep it.', 'MedGemma 2 is starting, which can take a minute. '

        def end():
            threading.Thread(target=httpd.shutdown).start()
            return 'The app has ended. This page can be closed.', None

        def renew():
            if cases.unread():                                   # the app ends for an update, and the image would be gone with it
                return 'An image is being read. Press Update again when its report is there.', None
            with one:                                            # a second press waits for what the first one brings
                if not updating or updating[-1].poll() is not None:
                    try:
                        process = update(home)
                    except Stopped as why:
                        return str(why), None
                    if process is None:
                        return 'This is the newest version.', None
                    updating.append(process)
            return 'A newer version is there. It is being installed, which takes about half a minute. This page then shows it.', None, True
        cases.also.update(stop=end, update=renew)

        def read_them():
            if medgemma.wait():
                cases.starting = None
                cases.read_all(stop)

        def watch():
            while not stop.wait(1):
                if medgemma.process.poll() is not None:
                    ended.append('MedGemma 2 has stopped. Is there enough memory? Close other programs and start again. It said last:\n%s' % medgemma.last_words())
                    break
                if owner and not alive(owner):
                    break
            httpd.shutdown()
        threading.Thread(target=read_them, daemon=True).start()
        threading.Thread(target=watch, daemon=True).start()
        write(home / 'running.json', dict(address=address, owner=owner))
        print('%s runs, with %s. Its page in the browser:\n  %s\nTo end it, press Quit on the page, or Ctrl-C here, or close this window.'
              % (NAME, tool.name if marker is None else '%s and %s' % (marker.name, tool.name), address), *[] if tool.limits else [NO_LIMITS],
              *[NO_MARKS] if brought and marker is None else [], sep='\n', flush=True)
        if browser:
            open_browser(address)
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        if httpd is not None:
            httpd.server_close()
        medgemma.close()
        (home / 'engine.json').unlink(missing_ok=True)
        (home / 'running.json').unlink(missing_ok=True)          # the last thing: whoever waits for the end sees it by this
    if ended:
        raise Stopped(ended[0])


def main(argv=None):
    ap = argparse.ArgumentParser(prog='medgemma-tools app', description='MedGemma 2 and your classifier on this laptop, in the browser.')
    ap.add_argument('--tool', metavar='CARD', help='the card of a classifier of your own; it is kept for the next starts')
    ap.add_argument('--stop', action='store_true', help='end the app that runs')
    ap.add_argument('--no-browser', action='store_true', help='do not open the browser')
    ap.add_argument('--owner', type=int, help=argparse.SUPPRESS)                 # the process of the icon: the app ends with it
    ap.add_argument('--window', action='store_true', help=argparse.SUPPRESS)     # an icon opened a window for it, which closes with it
    ap.add_argument('--pick-examples', metavar='CARD', help=argparse.SUPPRESS)   # for install.py
    a = ap.parse_args(argv)
    home = home_of()
    if a.pick_examples:
        return pick_examples(a.pick_examples)
    if not (home / 'settings.json').is_file():
        raise SystemExit('The app is not installed on this laptop. One line does it: https://github.com/zijcheng/plug-medical-tools')

    def busy():
        """whether the app is being installed or updated"""
        lock = hold(home / 'install.lock')
        if lock is not None:
            lock.close()
        return lock is None
    if (a.stop or a.tool) and busy():
        raise SystemExit(BUSY + ' Try again when it is ready.')
    if a.stop:
        ended = end_running(home)
        lock = hold(home / 'app.lock', wait=5 if ended else 0)
        if lock is None:                                         # its page did not answer: it hangs, or is still starting
            ended = end_process(home)
        end_left_behind(home)                                    # also where the app was killed before, and its MedGemma stayed
        if lock is not None:
            lock.close()
        print('The app has been ended.' if ended else 'The app is not running.' if lock else 'The app does not end. Restart the laptop.')
        return

    def fail(why):
        """the reason where it can be read: the icon of a Mac shows the file, and a window waits before it closes"""
        with suppress(OSError):                                  # on a full disk the window still says it
            (home / 'problem.txt').write_text(why, encoding='utf-8')
        if a.window:
            print('\n' + why, flush=True)
            with suppress(EOFError, KeyboardInterrupt):
                input('Press Enter to close this window.')
            raise SystemExit(1)
        raise SystemExit(why)
    lock = None
    if a.tool:
        card, settings = Path(a.tool).expanduser().absolute(), read(home / 'settings.json')
        if not card.is_file():
            raise SystemExit('There is no card at %s' % card)
        kept = (settings.get('environment') or {}) if settings.get('tool') == str(card) else {}
        try:
            environment = of_ours(home, card)
            if environment is None:                              # the icon does not know what is set in this terminal
                texts = [one.read_text(encoding='utf-8') for one in (card, card.parent / MARKS) if one.is_file()]
                environment = {**kept, **{name: os.environ[name] for text in texts for name in re.findall(r'\$\{(\w+)\}', text) if name in os.environ}}
            os.environ.update(environment)
            tools_of(card)                                       # before it is kept: one that cannot be used would stop every later start
        except Exception as failed:
            raise SystemExit('%s cannot be used, and nothing has been changed. %s: %s' % (card, type(failed).__name__, failed))
        try:
            lock = take_over(home)                               # also from an app that is still loading the classifier before
        except Stopped as why:
            raise SystemExit(str(why))
        write(home / 'settings.json', dict(settings, tool=str(card), environment=environment))
    (home / 'problem.txt').unlink(missing_ok=True)
    lock, until = lock or hold(home / 'app.lock'), time.monotonic() + 60
    while lock is None:                                          # another one runs, is starting or is ending, or its files are being replaced
        if busy():
            fail(BUSY + ' It opens by itself when it is ready.')
        if show(home, browser=not a.no_browser):
            return
        lock = hold(home / 'app.lock')
        if lock is None and time.monotonic() > until:
            fail('The app is running, but its page does not answer. This line ends it, then click again:\n%s' % command_with(home, '--stop'))
    try:
        with lock:
            serve(home, a.owner, browser=not a.no_browser)
    except Exception as failed:
        card, back = read(home / 'settings.json').get('tool') or '', home / ('eye' if has_weights(home) else 'practice') / 'tool.yaml'
        fail((str(failed) if isinstance(failed, Stopped) else '%s could not start. %s: %s' % (NAME, type(failed).__name__, failed))
             + ('\n\nIt was started with your classifier %s. To go back to the one it came with:\n%s' % (card, command_with(home, '--tool "%s"' % back))
                if of_ours(home, card) is None and back.is_file() else ''))


if __name__ == '__main__':
    sys.exit(main())
