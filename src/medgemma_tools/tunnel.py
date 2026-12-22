"""An address on the internet for a page of this machine: a quick tunnel of Cloudflare, opened by its program cloudflared.

    with Tunnel('http://127.0.0.1:8000') as tunnel:
        tunnel.address                           # https://a-few-random-words.trycloudflare.com

cloudflared has to be on this machine (INSTALL says how); an account is not needed. It calls out to Cloudflare: no port
of this machine is opened to the internet and no router is set up. The address is a new one at every start, and it is
gone when the tunnel closes. Quick tunnels are for trying things out: Cloudflare promises nothing about how long one
stays up, and its terms apply (https://www.cloudflare.com/website-terms/).

What Cloudflare sees. The browser speaks https with Cloudflare, and Cloudflare with this machine through the tunnel. In
between, on Cloudflare's machines, a page and an image are in the clear, as with every service that stands before a page.

It needs nothing but the standard library.
"""
import collections
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

INSTALL = ('cloudflared, the program that opens the tunnel, is not on this machine. macOS: brew install cloudflared. Windows: winget install '
           'Cloudflare.cloudflared. Linux: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/')
ADDRESS = re.compile(r'https://[a-z0-9]+(?:-[a-z0-9]+)+\.trycloudflare\.com')          # the words of an address are joined by -; api.trycloudflare.com is none
CONNECTED = 'Registered tunnel connection'                                              # cloudflared names the address a little before it can be reached


class NoTunnel(RuntimeError):
    """there is no tunnel; the message says why, in words for whoever started the page"""


def need_cloudflared(program='cloudflared'):
    if shutil.which(program) is None:
        raise NoTunnel(INSTALL)


class Tunnel:
    """The tunnel, open between `with` and its end.

    target    the page on this machine: http://127.0.0.1:<port>
    wait      seconds it may take to stand
    program   the command that opens it, as a list"""

    def __init__(self, target, wait=60, program=('cloudflared',)):
        self.target, self.wait, self.program = target, wait, list(program)
        self.address = self.process = self.folder = None
        self.connected = self.ended = False
        self.said, self.news = collections.deque(maxlen=8), threading.Condition()

    def __enter__(self):
        need_cloudflared(self.program[0])
        self.folder = tempfile.TemporaryDirectory()
        settings = Path(self.folder.name) / 'config.yml'                         # its own settings: beside those of another tunnel in the home folder it opens no quick one
        settings.write_text('no-autoupdate: true\n', encoding='utf-8')
        self.process = subprocess.Popen(self.program + ['tunnel', '--config', str(settings), '--no-autoupdate', '--url', self.target],
                                        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8', errors='replace')
        threading.Thread(target=self.listen, daemon=True).start()
        try:
            with self.news:
                self.news.wait_for(lambda: self.ended or (self.address and self.connected), self.wait)
                if self.ended or not (self.address and self.connected):
                    raise NoTunnel('The tunnel could not be opened. cloudflared said last:\n  %s' % ('\n  '.join(self.said) or '(nothing)'))
        except BaseException:                                                    # also Ctrl-C while it opens: nothing stays open behind
            self.close()
            raise
        return self

    def listen(self):
        """reads what cloudflared says for as long as it runs (unread, it would come to a halt)"""
        for line in self.process.stdout:
            with self.news:
                self.said.append(line.strip())
                found = ADDRESS.search(line)
                self.address = self.address or (found and found.group())
                self.connected = self.connected or CONNECTED in line
                self.news.notify_all()
        with self.news:
            self.ended = True
            self.news.notify_all()

    def wait_until_ended(self):
        """comes back when cloudflared has stopped, by itself or by `close`"""
        with self.news:
            self.news.wait_for(lambda: self.ended)

    def close(self):
        """the address is gone when this returns"""
        self.process.terminate()
        try:
            self.process.wait(5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.wait_until_ended()
        self.process.stdout.close()
        self.folder.cleanup()

    def __exit__(self, *failed):
        self.close()
