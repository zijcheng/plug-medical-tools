"""A page for a phone: put an image there, the agent reads it on this machine, the page shows the result card and,
under it, everything the model wrote: its reasoning, its calls, what the tools answered.

    medgemma-tools phone --tool card.yaml                 MedGemma 2 on this machine (--llm mock: no model, for trying it)
    serve(Agent(MedGemma(), [tool]))                      the same from Python

It prints an address. Open it on a phone in the same network as this machine: the phone is only the screen and the
camera, the pipeline is the one of `medgemma-tools run`, unchanged: the model calls the tools and decides, the guard
has the last word.

Where the image goes. From the phone to this machine and no further (with --llm server: on to the server you named).
It is held in memory, never written to a file, and dropped when it has been read; a small copy for the result card
and the conversation as text stay until the case is forgotten, an hour after it began. Within the network it travels as it is, without https: use
a network you trust.

Who can use it. Whoever has the address, of those who can reach this machine: the key in it is the only lock. A result
is at an address of its own, which only the phone that sent the image is told.

One case is read at a time, in the order the images came. It needs nothing but the standard library.
"""
import queue
import secrets
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .display import conversation, conversation_card, result_card
from .pages import HEADERS, MAX_BYTES, PICK, check_key, notice, open_image, page, small_copy

LETTERS = 'abcdefghjkmnpqrstuvwxyz23456789'                  # for a key that is typed: none of 0 o 1 l i


class Cases:
    """The cases of the page and the one that is being read. It knows nothing of HTTP: `put_image` takes an upload and
    queues it, `read_next` hands the next one to the agent, `page` draws a case.

    agent       an Agent with its model and tools
    key         the first part of every address of the page
    keep        seconds a case is kept from its beginning; max_cases: how many at once (the oldest go first)"""

    def __init__(self, agent, key, keep=3600, max_cases=100, clock=time.monotonic):
        other = [t.name for t in agent.tools if getattr(t, 'input', 'image') != 'image']
        if other:
            raise ValueError('a case of this page is an image; these tools read another field of the case: %s' % ', '.join(other))
        self.agent, self.key, self.keep, self.max_cases, self.clock = agent, check_key(key, 8), keep, max_cases, clock
        self.cases, self.waiting, self.lock = {}, queue.Queue(), threading.Lock()
        self.what = ', '.join(sorted({t.modality for t in agent.tools}))

    def forget(self):
        """cases older than `keep` go, and the oldest of more than `max_cases`"""
        now = self.clock()
        for case_id in [k for k, c in self.cases.items() if now - c['began'] > self.keep]:
            del self.cases[case_id]
        for case_id in list(self.cases)[:max(0, len(self.cases) - self.max_cases)]:
            del self.cases[case_id]

    def put_image(self, data):
        """An upload -> the id of its case, which now waits to be read. ValueError if the bytes are no image."""
        image = open_image(data)
        with self.lock:
            case = dict(id=secrets.token_hex(10), began=self.clock(), image=image, thumb=small_copy(image, 112), result=None, said=None, error=None)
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
            try:
                result = self.agent.run(image, case_id=case_id)                  # without the lock: pages are drawn while the model is at work
                said = conversation(result)                                      # what was said, as text: the picture is not in it
                result = {k: v for k, v in result.items() if k not in ('messages', 'raw')}       # the conversation itself holds the image
                error = None
            except Exception as failed:
                result, said, error = None, None, '%s: %s' % (type(failed).__name__, failed)
            with self.lock:
                case['result'], case['error'], case['image'] = result, error, None       # the picture has done its work
                case['said'] = said
        return True

    def read_all(self, stop):
        """reads the cases as they come, until stop (a threading.Event) is set"""
        while not stop.is_set():
            self.read_next(wait=0.5)

    def page(self, case_id=None):
        """(a page as HTML, found or not). Without a case: where an image is put. With one: that it waits, or its result card
        and under it what the model wrote."""
        home = '/%s/' % self.key
        with self.lock:
            self.forget()
            if case_id is None:
                return page('Put the image here', notice('Put the image here', 'One %s. It is read on the machine this page comes from.' % self.what,
                                                         more=PICK % 'Choose the image')), True
            case = self.cases.get(case_id)
            another = '<a class="mgt-next" href="%s">Read another image</a>' % home
            if case is None:
                return page('No such case', notice('No such case', 'A case is kept for %d minutes.' % round(self.keep / 60)) + another), False
            label = 'Case %s' % case['id']
            if case['result'] is not None:
                return page(label, result_card(case['result'], image=case['thumb']) + conversation_card(case['said']) + another), True
            if case['error'] is not None:
                return page(label, notice('The image could not be read', case['error'], label, case['thumb']) + another), True
            before = sum(1 for c in self.cases.values() if c['image'] is not None and c['began'] <= case['began']) - 1
            text = 'The model is at work on this image. ' if before <= 0 else '%d image%s before this one. ' % (before, '' if before == 1 else 's')
            return page(label, notice('Reading the image', text + 'This page shows the result when it is there.', label, case['thumb']), refresh=3), True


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
            if self.where() != home + '/':
                return self.answer(404, 'Not found.')
            size = self.headers.get('Content-Length', '')
            if not size.isdigit():
                return self.answer(411, 'The image came without its size.')
            if int(size) > MAX_BYTES:
                return self.answer(413, 'The image is larger than %d MB.' % (MAX_BYTES >> 20))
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


def server(agent, host='0.0.0.0', port=8000, key=None, **options):
    """(the HTTP server, its Cases, the address to open). Nothing runs yet: `serve` does that.
    key: the lock in the address, 8 characters or more; default: a new one, short enough to type."""
    cases = Cases(agent, key or ''.join(secrets.choice(LETTERS) for _ in range(10)), **options)
    httpd = ThreadingHTTPServer((host, port), handler(cases))
    httpd.daemon_threads = True
    shown = lan_address() if host in ('0.0.0.0', '') else host
    return httpd, cases, 'http://%s:%d/%s/' % (shown, httpd.server_address[1], cases.key)


def serve(agent, host='0.0.0.0', port=8000, key=None, **options):
    """Serve the page until stopped (Ctrl-C).

    host      where to listen: 0.0.0.0 (default) is every network this machine is in; 127.0.0.1 this machine alone
    key       the lock in the address; default: a new one at every start
    options   keep, max_cases: see Cases"""
    httpd, cases, address = server(agent, host, port, key, **options)
    stop = threading.Event()
    reader = threading.Thread(target=cases.read_all, args=(stop,), daemon=True)
    reader.start()
    print('Tools: %s' % ', '.join(t.name for t in agent.tools))
    near = 'on this machine' if host in ('127.0.0.1', 'localhost', '::1') else 'on a phone in the same network as this machine'
    print('Open this %s. Whoever has the address can use the tools.\n  %s' % (near, address))
    print('Images are read here and held in memory only. Stop with Ctrl-C.')
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        httpd.server_close()
