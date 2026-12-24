"""A page for a phone: put an image there, the agent reads it on this machine, the page shows the result card and,
under it, everything the model wrote: its reasoning, its calls, what the tools answered.

    medgemma-tools phone --tool card.yaml                 MedGemma 2 on this machine (--llm mock: no model, for trying it)
    medgemma-tools phone --tool card.yaml --online        the same page at an address on the internet
    serve(Agent(MedGemma(), [tool]))                      from Python (online=True)

It prints an address. The phone that opens it is only the screen and the camera, the pipeline is the one of
`medgemma-tools run`, unchanged: the model calls the tools and decides, the guard has the last word.

The address is one of
    the network of this machine       without https: use a network you trust. This is what you get unless you ask for more
    the internet, online=True         over https, by a tunnel of Cloudflare (tunnel.py). This machine then answers the
                                      tunnel alone, and the address is gone when the page stops
    the internet, public_url=...      the same with a tunnel or a host of your own: an address that stays

Where the image goes. From the phone to this machine; online, through Cloudflare or your own host on the way, which can
see it; with --llm server, on to the server you named. The page says so before an image is chosen. Here it is held in
memory, never written to a file, and dropped when it has been read; a small copy for the result card and the
conversation as text stay until the case is forgotten: an hour after it was read, online an hour after its image came.
Where a tool marked lesions (segment.py), the picture with its marks stays as long, for the result card.

Who can use it. Whoever has the address, of those who can reach it: the key in it is the only lock, and online it is a
longer one. A result is at an address of its own, which only the phone that sent the image is told.

One case is read at a time, in the order the images came. It needs nothing but the standard library; with the package
qrcode (the extra `phone`) a terminal also shows the address as a code for the phone's camera.
"""
import os
import queue
import re
import secrets
import signal
import socket
import sys
import threading
import time
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from socketserver import TCPServer
from urllib.parse import urlsplit

from .agent import eight_bits
from .display import as_data, conversation, conversation_card, result_card, small_copy, stage
from .llm import THIS_MACHINE
from .pages import HEADERS, MAX_BYTES, PICK, PRESS, TOO_LARGE, check_key, notice, offered, open_image, page
from .tunnel import Tunnel

LETTERS = 'abcdefghjkmnpqrstuvwxyz23456789'                  # for a key that is typed: none of 0 o 1 l i

# What the page says of the image's way before one is chosen
NEAR = 'It is read on the machine this page comes from.'
FAR = 'It goes over the internet, through %s, which can see it, to the machine that reads it, and is forgotten there within %d minutes.'
ON_TO = ' The language model that looks at it runs at %s.'
MAY_YOU = ' Send only an image you may send this way, without a name on it.'


def way_of(agent, through=None, keep=3600):
    """The way of an image, in words for the one who sends it. through: who stands between the phone and this machine
    (online), or None. A language model on another machine is shown the image too, unless the agent keeps it from the model."""
    host = urlsplit(getattr(agent.llm, 'url', None) or '').hostname
    elsewhere = agent.see_image and host is not None and host not in THIS_MACHINE
    return (FAR % (through, round(keep / 60)) if through else NEAR) + (ON_TO % host if elsewhere else '') + (MAY_YOU if through or elsewhere else '')


class Cases:
    """The cases of the page and the one that is being read. It knows nothing of HTTP: `put_image` takes an upload and
    queues it, `read_next` hands the next one to the agent, `page` draws a case.

    agent       an Agent with its model and tools
    key         the first part of every address of the page
    through     online: who stands between the phone and this machine, as the page names them; the key is then a long one
    keep        seconds a case is kept once it has been read; online from the moment its image came, read or not, as the page
                promises there. max_cases: how many at once (the oldest go first)
    examples    [(name, the bytes of an image)]: pictures the page offers to whoever has none at hand
    foot        lines of HTML for the end of the page an image is put on; a <button data-go="..."> in them presses one of `also`
    clock       the time of day: time.monotonic stands still while a Mac sleeps, and a case would outlive its hour by the night"""

    def __init__(self, agent, key, through=None, keep=3600, max_cases=100, clock=time.time, examples=(), foot=()):
        other = [t.name for t in agent.tools if getattr(t, 'input', 'image') != 'image']
        if other:
            raise ValueError('a case of this page is an image; these tools read another field of the case: %s' % ', '.join(other))
        self.agent, self.key, self.keep, self.max_cases, self.clock = agent, check_key(key, 16 if through else 8), keep, max_cases, clock
        self.since = 'began' if through else 'read'                              # from when the time of a case counts: near by, a slow machine can take longer than `keep` to read one
        self.cases, self.waiting, self.lock, self.opening, self.way = {}, queue.Queue(), threading.Lock(), threading.Lock(), way_of(agent, through, keep)
        self.what, self.called = ', '.join(sorted({t.modality for t in agent.tools})), getattr(agent.llm, 'called', 'The model')
        self.foot, self.starting = list(foot), None                              # starting: said on the page of a case for as long as the model is not there yet
        # {name: function}: the further buttons, PUT /<key>/<name>. It returns (what to say, the page to go to or None), and True behind
        # them if an update has begun that replaces this server: the page then waits for the next one
        self.also = {}
        self.examples = [(name, as_data(open_image(data)), 'example/%d' % n) for n, (name, data) in enumerate(examples)]
        for (_, data), (_, _, button) in zip(examples, self.examples):
            self.also[button] = lambda data=data: ('The image is here.', '/%s/case/%s' % (self.key, self.put_image(data)))

    def forget(self):
        """cases older than `keep` go, and the oldest of more than `max_cases`"""
        now = self.clock()
        for case_id in [k for k, c in self.cases.items() if c[self.since] is not None and now - c[self.since] > self.keep]:
            del self.cases[case_id]
        for case_id in list(self.cases)[:max(0, len(self.cases) - self.max_cases)]:
            del self.cases[case_id]

    def tidy(self):
        """`forget`, for the beat of the web server: nobody has to ask for a page before an image goes"""
        with self.lock:
            self.forget()

    def put_image(self, data):
        """An upload -> the id of its case, which now waits to be read. ValueError if the bytes are no image, or one the model cannot be shown."""
        with self.opening:                                                       # one after the other: unfolded, a photograph of 6 MB takes 180
            image = open_image(data)
            if self.agent.see_image:
                eight_bits(image)
            thumb = small_copy(image)
        with self.lock:                                                          # and it waits as it came
            case = dict(id=secrets.token_hex(10), began=self.clock(), started=None, read=None, image=data, thumb=thumb, result=None, said=None, error=None)
            self.cases[case['id']] = case
            self.forget()
        self.waiting.put(case['id'])
        return case['id']

    def read_next(self, wait=None):
        """The next waiting case through the agent. wait: seconds to wait for one (None: until there is one).
        Returns False if none came. A case the agent fails on says so on its page; the next one is read all the same."""
        try:
            case_id = self.waiting.get(timeout=wait)
        except queue.Empty:
            return False
        with self.lock:
            case = self.cases.get(case_id)                                       # forgotten while it waited: nothing to read
            image = case and case['image']
            if case is not None:
                case['started'] = self.clock()
        if case is not None:
            def so_far(messages, raw):
                said = conversation(dict(messages=messages, raw=raw))
                with self.lock:
                    case['said'] = said                                          # its page shows it while the model is still at work
            try:
                result = self.agent.run(open_image(image), case_id=case_id, on_turn=so_far)      # without the lock: pages are drawn while the model is at work
                said = conversation(result)                                      # what was said, as text: the picture is not in it
                result = {k: v for k, v in result.items() if k not in ('messages', 'raw')}       # the conversation itself holds the image
                error = None
            except Exception as failed:
                result, said, error = None, None, '%s: %s' % (type(failed).__name__, failed)
            with self.lock:
                case['result'], case['error'], case['image'] = result, error, None       # the picture has done its work
                case['said'], case['read'] = said, self.clock()
        return True

    def unread(self):
        """how many images wait or are being read"""
        with self.lock:
            return sum(1 for c in self.cases.values() if c['image'] is not None)

    def read_all(self, stop):
        """reads the cases as they come, until stop (a threading.Event) is set"""
        while not stop.is_set():
            self.read_next(wait=0.5)

    def page(self, case_id=None):
        """(a page as HTML, found or not). Without a case: where an image is put. With one: that it waits, and what the model
        has written so far; or its result card, and under it what the model wrote."""
        home = '/%s/' % self.key
        with self.lock:
            self.forget()
            if case_id is None:
                return page('Put the image here', notice('Put the image here', 'One %s. %s' % (self.what, self.way), more=PICK % 'Choose the image'
                                                         + offered([(name, thumb, home + button) for name, thumb, button in self.examples]), foot=self.foot)
                            + (PRESS if self.also else '')), True
            case = self.cases.get(case_id)
            another = '<a class="mgt-next" href="%s">Read another image</a>' % home
            if case is None:
                return page('No such case', notice('No such case', 'A case is kept for %d minutes.' % round(self.keep / 60)) + another), False
            label = 'Case %s' % case['id']
            if case['result'] is not None:
                return page(label, result_card(case['result'], image=case['thumb']) + conversation_card(case['said'], called=self.called) + another), True
            if case['error'] is not None:
                return page(label, notice('The image could not be read', case['error'], label, case['thumb']) + another), True
            before = sum(1 for c in self.cases.values() if c['image'] is not None and c['began'] <= case['began']) - 1
            text = self.starting if self.starting else '%d image%s before this one. ' % (before, '' if before == 1 else 's') if before > 0 else (
                stage(case['said'] or [], self.called, marking=bool(getattr(self.agent, 'first', None))) + ' ' if self.agent.report and case['started'] is not None else (
                    'The model is at work on this image. '))
            if case['started'] is not None:                                      # a turn can take a minute: a page that does not move looks stuck
                text += '%d s so far. ' % (self.clock() - case['started'])
            return page(label, notice('Reading the image', text + 'This page shows the result when it is there.', label, case['thumb'])
                        + (conversation_card(case['said'], called=self.called) if case['said'] else ''), refresh=3), True


# ------------------------------------------------------------------------------------- the web
def handler(cases):
    """the class that answers the requests: GET /<key>/ and PUT of an image there, GET /<key>/case/<id>"""
    home = '/%s' % cases.key

    class Handler(BaseHTTPRequestHandler):
        timeout = 60                                                             # a connection that sends nothing is closed
        server_version, sys_version = 'medgemma-tools', ''                       # not which Python answers

        def log_message(self, *args):                                            # no line per request: the addresses hold the key and the cases
            pass

        def answer(self, status, text, kind='text/plain', **more):
            body = text.encode('utf-8')
            self.send_response(status)
            for name, value in dict(HEADERS, **{'Content-Type': kind + '; charset=utf-8', 'Content-Length': str(len(body))}, **more).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def where(self):
            path = self.path.split('?')[0]
            return path if path != home else home + '/'                          # with or without the last stroke

        def do_GET(self):
            path = self.where()
            if path == home + '/':
                text, found = cases.page()
            elif path.startswith(home + '/case/'):
                text, found = cases.page(path[len(home + '/case/'):])
            else:
                return self.answer(404, 'Not found.')
            self.answer(200 if found else 404, text, 'text/html')

        def do_PUT(self):
            button = cases.also.get(self.where()[len(home) + 1:]) if self.where().startswith(home + '/') else None
            if button is not None:                                               # it brings no image
                text, there, *replaced = button()
                return self.answer(201 if there else 202 if any(replaced) else 200, text, **({'Location': there} if there else {}))
            if self.where() != home + '/':
                return self.answer(404, 'Not found.')
            size = self.headers.get('Content-Length', '')
            if not size.isdigit():
                return self.answer(411, 'The image came without its size.')
            if int(size) > MAX_BYTES:
                return self.answer(413, TOO_LARGE)
            try:
                case_id = cases.put_image(self.rfile.read(int(size)))
            except ValueError as error:
                return self.answer(400, str(error))
            self.answer(201, 'The image is here.', Location='%s/case/%s' % (home, case_id))

    return Handler


def lan_address():
    """the address of this machine in its network, as a phone beside it would reach it"""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(('192.0.2.1', 9))                                          # nothing is sent: the system only says which of its addresses it would use
        return probe.getsockname()[0]
    except OSError:
        return '127.0.0.1'
    finally:
        probe.close()


def camera_code(address):
    """The address as a QR code in the letters of a terminal, black on white whatever its colours are; '' without the package qrcode"""
    try:
        from qrcode import QRCode, constants
    except ImportError:
        return ''
    code = QRCode(border=4, error_correction=constants.ERROR_CORRECT_L)          # the smallest code (on a screen nothing gets scratched), the margin of the standard
    code.add_data(address)
    rows = code.get_matrix()                                                     # True: a dark square
    rows.append([False] * len(rows[0]))                                          # their number is odd, and a line of letters holds two of them
    letters = {(False, False): ' ', (True, False): '▀', (False, True): '▄', (True, True): '█'}
    return '\n'.join('\x1b[30;107m%s\x1b[0m' % ''.join(letters[two] for two in zip(*pair)) for pair in zip(rows[::2], rows[1::2]))


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != 'nt'                                        # on Windows it means: take the port from the program that has it

    def server_bind(self):
        """HTTPServer also asks the network for the name of its address. Nobody needs that here, and a Mac whose network does not answer waits 35 seconds"""
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def check(host=None, port=None, key=None, online=False, public_url=None):
    """Says what is wrong with the arguments of `serve` before anything is loaded: ValueError, or the system's own OSError where the port is taken"""
    if online and public_url:
        raise ValueError('online opens an address, public_url names one that is there already: one of the two')
    if public_url and not public_url.startswith('https://'):
        raise ValueError('public_url: an address over https (without it, whoever is on the way can read the image and the key), got %r' % public_url)
    if public_url and re.search('[/?#].', public_url[len('https://'):]):
        raise ValueError('public_url: an address without a path, such as https://eyes.example.org, because the page writes its own behind it, got %r' % public_url)
    if key:
        check_key(key, 16 if online or public_url else 8)
    host, port = place(host, port, online, public_url)
    # A tunnel leads to 127.0.0.1. A page that listens everywhere can start where another program has the port on that address alone,
    # and the internet would then be led to the other program
    for one in [host] + ['127.0.0.1'] * (host == '0.0.0.0' and bool(online or public_url)):
        Server((one, port), BaseHTTPRequestHandler).server_close()


def place(host, port, online, public_url):
    """where the page listens if it is not told: near by in every network of this machine, behind a tunnel on this machine alone, there at any free port"""
    return host if host is not None else '127.0.0.1' if online or public_url else '0.0.0.0', port if port is not None else 0 if online else 8000


def server(agent, host=None, port=8000, key=None, through=None, **options):
    """(the HTTP server, its Cases, the address to open in this machine's own network). Nothing runs yet: `serve` does that.

    host      where to listen; default: every network this machine is in, and online (through) this machine alone
    key       the lock in the address: 8 characters or more, online 16; default: a new one, near by short enough to type"""
    host, port = place(host, port, through, None)
    cases = Cases(agent, key or ''.join(secrets.choice(LETTERS) for _ in range(24 if through else 10)), through, **options)
    httpd = Server((host, port), handler(cases))
    httpd.service_actions = cases.tidy                                           # serve_forever calls it twice a second, whether a request comes or not
    shown = lan_address() if host in ('0.0.0.0', '') else host
    return httpd, cases, 'http://%s:%d/%s/' % (shown, httpd.server_address[1], cases.key)


def serve(agent, host=None, port=None, key=None, online=False, public_url=None, **options):
    """Serve the page until stopped (Ctrl-C).

    host         where to listen; default: 0.0.0.0, every network this machine is in; online 127.0.0.1, this machine alone
    port         default: 8000; online any that is free, because only the tunnel has to know it
    key          the lock in the address; default: a new one at every start
    online       True: an address on the internet, by a tunnel of Cloudflare (tunnel.py). It closes when the page stops
    public_url   the address the internet reaches this page at, where you have a tunnel or a host of your own; it has no path
    options      keep, max_cases: see Cases"""
    check(host, port, key, online, public_url)
    through = 'Cloudflare' if online else urlsplit(public_url).hostname if public_url else None
    httpd, cases, address = server(agent, *place(host, port, online, public_url), key, through, **options)
    here, stop = httpd.server_address, threading.Event()
    here = 'http://%s:%d' % ('127.0.0.1' if here[0] == '0.0.0.0' else here[0], here[1])
    in_charge = online and threading.current_thread() is threading.main_thread()
    before = signal.signal(signal.SIGTERM, interrupted) if in_charge else None   # stopped from outside, the page closes its tunnel as after Ctrl-C
    try:
        if online:
            print('Opening an address on the internet ...', flush=True)
        with Tunnel(here) if online else nullcontext() as tunnel:
            if through:
                address = '%s/%s/' % ((tunnel.address if online else public_url).rstrip('/'), cases.key)
                where, warning, way = 'anywhere', ': keep it to yourself', 'come through %s, ' % through
            else:
                where, warning, way = 'on this machine' if host in THIS_MACHINE else 'on a phone in the same network as this machine', '', ''
            print('Tools: %s' % ', '.join(t.name for t in agent.tools))
            print('Open this %s. Whoever has the address can use the tools%s.\n  %s' % (where, warning, address))
            if public_url:
                print('Your tunnel or host has to lead from there to this page at %s' % here)
            # to a terminal, not into a file; and not for an address that no phone can reach
            code = camera_code(address) if sys.stdout.isatty() and (through or host not in THIS_MACHINE) else ''
            if code:
                print(code)
            print('Images %sare read here and held in memory only. Stop with Ctrl-C%s.' % (way, ': the address is gone then' if online else ''), flush=True)
            threading.Thread(target=cases.read_all, args=(stop,), daemon=True).start()
            if online:
                threading.Thread(target=end_with, args=(tunnel, httpd, stop), daemon=True).start()
            try:
                httpd.serve_forever()
            finally:
                stop.set()                                                       # before the tunnel closes: then its end is no news
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        if in_charge:
            signal.signal(signal.SIGTERM, before)


def interrupted(*signal_and_frame):
    raise KeyboardInterrupt


def end_with(tunnel, httpd, stop):
    """without its tunnel the page can be reached by nobody: it ends too, and says why"""
    tunnel.wait_until_ended()
    if not stop.is_set():
        print('The tunnel has closed, and with it the address. Start again for a new one. cloudflared said last:\n  %s' % '\n  '.join(tunnel.said))
        httpd.shutdown()
