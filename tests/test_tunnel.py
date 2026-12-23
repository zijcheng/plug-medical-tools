"""The tunnel to the internet, with a stand-in for the program that opens it: no test goes online.

The stand-in is a Python program that says what cloudflared 2026.7 says, in its order, and then waits to be stopped."""
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import soon
from medgemma_tools import tunnel as T

ROOT = Path(__file__).resolve().parent.parent
ADDRESS = 'https://made-up-words-here.trycloudflare.com'

BEGIN = """import json, os, sys, time
def say(text): print('2026-12-21T09:00:00Z INF ' + text, file=sys.stderr, flush=True)
with open(__file__ + '.json', 'w', encoding='utf-8') as f:
    json.dump({'pid': os.getpid(), 'arguments': sys.argv[1:], 'settings': open(sys.argv[sys.argv.index('--config') + 1], encoding='utf-8').read()}, f)
say('Thank you for trying Cloudflare Tunnel. (https://www.cloudflare.com/website-terms/)')
say('Requesting new quick Tunnel on trycloudflare.com...')
"""
NAMED = "say('|  %s                                               |')\n" % ADDRESS
REGISTERED = "say('Registered tunnel connection connIndex=0 event=0 location=xyz01 protocol=quic')\n"
STAY = 'time.sleep(120)\n'


def stand_in(folder, *what):
    """the stand-in as a program, and what it noted of its start"""
    path = folder / 'cloudflared.py'
    path.write_text(BEGIN + ''.join(what), encoding='utf-8')
    return [sys.executable, str(path)], lambda: json.loads(Path(str(path) + '.json').read_text(encoding='utf-8'))


def runs(process):
    return process.poll() is None


def test_an_address_and_its_end(tmp_path):
    program, noted = stand_in(tmp_path, NAMED, REGISTERED, STAY)
    with T.Tunnel('http://127.0.0.1:8123', program=program) as tunnel:
        assert tunnel.address == ADDRESS and runs(tunnel.process)
        start = noted()['arguments']
        assert start[0] == 'tunnel' and start[-2:] == ['--url', 'http://127.0.0.1:8123'] and '--no-autoupdate' in start
        settings = Path(start[start.index('--config') + 1])
        assert settings.is_file() and Path.home() / '.cloudflared' not in settings.parents       # its own: beside a config of another tunnel no quick one opens
        assert noted()['settings'] == 'no-autoupdate: true\n'
    assert not runs(tunnel.process) and not settings.exists()                                       # closed: the program is gone, and what was written for it


def test_the_address_is_given_only_when_it_can_be_reached(tmp_path):
    program, _ = stand_in(tmp_path, NAMED, 'time.sleep(0.6)\n', "open(__file__ + '.late', 'w', encoding='utf-8').close()\n", REGISTERED, STAY)
    with T.Tunnel('http://127.0.0.1:8123', program=program):
        assert Path(program[1] + '.late').exists()


def test_a_tunnel_that_does_not_come_about_says_why_and_leaves_nothing_open(tmp_path):
    failure = 'failed to request quick Tunnel: Post "https://api.trycloudflare.com/tunnel": dial tcp: lookup api.trycloudflare.com: no such host'
    program, _ = stand_in(tmp_path, 'say(%r)\n' % failure, REGISTERED, 'sys.exit(1)\n')
    tunnel = T.Tunnel('http://127.0.0.1:8123', program=program)
    with pytest.raises(RuntimeError, match='(?s)could not be opened.*no such host') as said:
        tunnel.__enter__()
    assert tunnel.address is None and 'api.trycloudflare.com' in str(said.value)                    # Cloudflare's own service is not the page's address

    program, _ = stand_in(tmp_path, NAMED, STAY)                                                    # it names an address and never connects
    tunnel = T.Tunnel('http://127.0.0.1:8123', wait=0.5, program=program)
    with pytest.raises(RuntimeError, match='could not be opened'):
        tunnel.__enter__()
    assert not runs(tunnel.process)

    program, _ = stand_in(tmp_path, NAMED, STAY)                                                    # Ctrl-C while it opens
    tunnel = T.Tunnel('http://127.0.0.1:8123', program=program)
    tunnel.news.wait_for = lambda *unused: (_ for _ in ()).throw(KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt):
        try:
            tunnel.__enter__()
        finally:
            assert not runs(tunnel.process)


def test_without_the_program_it_says_how_to_get_it():
    with pytest.raises(RuntimeError, match='brew install cloudflared'):
        T.Tunnel('http://127.0.0.1:8123', program=['no-such-program-anywhere']).__enter__()


def test_its_end_is_noticed(tmp_path):
    program, _ = stand_in(tmp_path, NAMED, REGISTERED, 'time.sleep(0.3)\n', "say('Lost connection with the edge')\n")
    with T.Tunnel('http://127.0.0.1:8123', program=program) as tunnel:
        tunnel.wait_until_ended()
        assert tunnel.said[-1].endswith('Lost connection with the edge')


CARD = 'name: classify_lesion\ndescription: Reads one photograph.\nlabels: [lesion]\nloader: %s:load\n'


@pytest.mark.skipif(os.name == 'nt', reason='Windows has no signal a program could answer before it is ended')
def test_a_page_stopped_from_outside_leaves_no_tunnel_open(tmp_path):
    """The whole command in a process of its own, ended with `kill`. A tunnel left behind would lead the internet to whatever listens on the port next."""
    program, noted = stand_in(tmp_path, NAMED, REGISTERED, STAY)
    command = tmp_path / 'cloudflared'                                                              # found on the PATH, as the real one is
    command.write_text('#!/bin/sh\nexec "%s" "%s" "$@"\n' % tuple(program), encoding='utf-8')
    command.chmod(0o755)
    module = 'network_' + tmp_path.name.replace('-', '_')
    (tmp_path / (module + '.py')).write_text('def load():\n    return lambda image: [0.5]\n', encoding='utf-8')
    (tmp_path / 'card.yaml').write_text(CARD % module, encoding='utf-8')
    # the PATH is that folder alone: were the stand-in broken, a real cloudflared further on in it would open a real tunnel
    env = dict(os.environ, PATH=str(tmp_path), PYTHONPATH=str(ROOT / 'src'), PYTHONIOENCODING='utf-8')
    page = subprocess.Popen([sys.executable, '-m', 'medgemma_tools.cli', 'phone', '--tool', str(tmp_path / 'card.yaml'), '--llm', 'mock', '--require-validated',
                             '--online', '--port', '0'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, encoding='utf-8', env=env)
    try:
        said = []
        for line in page.stdout:
            said.append(line)
            if 'Stop with Ctrl-C' in line:
                break
        pid = noted()['pid']
        assert ADDRESS in ''.join(said) and exists(pid)
        page.send_signal(signal.SIGTERM)
        assert page.wait(60) == 0
    finally:
        if page.poll() is None:                                                                     # the test has failed: its page does not stay behind
            page.terminate()
            page.wait(60)
        page.stdout.close()
    assert soon(lambda: not exists(pid))                                                            # long before it would end by itself


def exists(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True
