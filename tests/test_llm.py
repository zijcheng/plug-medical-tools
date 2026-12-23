"""The model's side: its call syntax read and written, the stand-in model, the server."""
import http.server
import inspect
import json
import socket
import threading
import urllib.request

import pytest

from medgemma_tools import llm as L
from medgemma_tools.phone import Server


# ------------------------------------------------------------------ reading a turn
def test_the_call_of_the_documentation_and_every_kind_of_value():
    out = L.parse_output('<|channel>thought\nlook first<channel|><|tool_call>call:get_current_weather{location:<|"|>Tokyo, JP<|"|>}<tool_call|><|tool_response>')
    assert out['tool_calls'] == [{'name': 'get_current_weather', 'arguments': {'location': 'Tokyo, JP'}}] and out['content'] == ''
    out = L.parse_output('Done.<|tool_call>call:submit_decision{action:<|"|>report<|"|>,findings_present:[<|"|>a, {b}<|"|>,<|"|>c<|"|>],n:{x:1.5,y:true},reason:<|"|>p = 0.9: "sure"<|"|>}<tool_call|>')
    assert out['tool_calls'][0]['arguments'] == {'action': 'report', 'findings_present': ['a, {b}', 'c'], 'n': {'x': 1.5, 'y': True}, 'reason': 'p = 0.9: "sure"'}
    assert out['content'] == 'Done.'
    assert L.parse_output('<|tool_call>call:f{}<tool_call|>')['tool_calls'] == [{'name': 'f', 'arguments': {}}]
    assert L.parse_output('I refer this case.<turn|>') == {'content': 'I refer this case.', 'tool_calls': [], 'reasoning': '', 'raw': 'I refer this case.<turn|>'}


@pytest.mark.parametrize('broken', ['{a:[1,2}', '{a:}', '{a}', '{a:<|"|>x}', '{a:1}}'])
def test_a_call_that_cannot_be_read_is_not_guessed(broken):
    assert L.parse_output('<|tool_call>call:f%s<tool_call|>' % broken)['tool_calls'] == [{'name': 'f', 'arguments': None}]      # and no endless loop


def test_reasoning_is_kept_apart_and_holds_no_call():
    out = L.parse_output('<|channel>thought\nlook first\n<channel|><|tool_call>call:f{x:1}<tool_call|><|tool_response>')
    assert (out['reasoning'], out['content'], out['tool_calls']) == ('look first', '', [{'name': 'f', 'arguments': {'x': 1}}])
    # a call that only stands inside the reasoning, or in reasoning cut off at the limit of tokens, is no call
    out = L.parse_output('<|channel>thought\nI could write <|tool_call>call:f{x:1}<tool_call|> now. Wait,')
    assert (out['reasoning'], out['content'], out['tool_calls']) == ('I could write <|tool_call>call:f{x:1}<tool_call|> now. Wait,', '', [])


def test_two_calls_in_one_turn_keep_their_order():
    out = L.parse_output('<|tool_call>call:a{case_id:<|"|>7<|"|>}<tool_call|><|tool_call>call:b{case_id:<|"|>7<|"|>}<tool_call|>')
    assert [c['name'] for c in out['tool_calls']] == ['a', 'b']


# ------------------------------------------------------------------ writing a call
@pytest.mark.parametrize('arguments', [
    {'case_id': 'case-16'},
    {'action': 'final_diagnosis', 'findings_present': ['diabetic retinopathy, moderate or worse'], 'findings_absent': [], 'reason': 'p = 0.9, interval [0.8, 0.95]: "sure"'},
    {'n': {'x': 1.5, 'y': True, 'z': None, 'w': False}, 'list': [1, 2, [3, 'four']], 'a key': 'with a space'},
    {},
])
def test_a_written_call_is_read_back_as_it_was(arguments):
    assert L.parse_output(L.format_call('some_tool', arguments))['tool_calls'] == [{'name': 'some_tool', 'arguments': arguments}]


def test_a_call_as_written():
    assert L.format_call('classify', {'case_id': '7'}) == '<|tool_call>call:classify{case_id:<|"|>7<|"|>}<tool_call|>'
    # the arguments in alphabetical order, whatever order they were given in: so does the model's own chat template (tests/test_real_model.py)
    assert L.format_call('f', {'b': [1, 'x'], 'a': True}) == '<|tool_call>call:f{a:true,b:[1,<|"|>x<|"|>]}<tool_call|>'


# ------------------------------------------------------------------ settings
def test_seed_of_a_case():
    # CRC-32 of the case's name (the published check value of CRC-32 for '123456789' is 0xCBF43926), plus the number of the run
    assert L.seed_of('123456789') == 0xCBF43926 and L.seed_of('123456789', 3) == 0xCBF43926 + 3 and L.seed_of('case-16') != L.seed_of('case-60')


def test_the_settings_the_runs_were_made_with_are_the_defaults():
    defaults = {k: v.default for k, v in inspect.signature(L.MedGemma.__init__).parameters.items() if v.default is not inspect.Parameter.empty}
    assert defaults == dict(model='google/medgemma-2-E4B-it', image_tokens=1120, max_new_tokens=1024, sample=False, run=0, thinking=False,
                            device=None, dtype=None, local_files_only=False, weights=True)       # device and number format: what the machine has
    assert L.SAMPLING == dict(do_sample=True, temperature=1.0, top_p=0.95, top_k=64)         # the model card's, for sample=True


# ------------------------------------------------------------------ the stand-in model
def conversation(*tool_answers, case='7', tools=('classify',)):
    schemas = [{'type': 'function', 'function': {'name': n}} for n in tools + ('submit_decision',)]
    messages = [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': 'Case %s: one photograph. Examine it and hand in your decision.' % case}]}]
    messages += [{'role': 'tool', 'name': name, 'content': json.dumps(answer)} for name, answer in tool_answers]
    return messages, schemas


def test_the_mock_calls_every_tool_then_decides_as_the_tools_say():
    first = L.MockLLM()(*conversation(case='USA: 16', tools=('eye', 'chest')))
    assert first['tool_calls'] == [{'name': 'eye', 'arguments': {'case_id': 'USA: 16'}}, {'name': 'chest', 'arguments': {'case_id': 'USA: 16'}}]
    assert first['reasoning'] == 'I examine the case with eye and chest first.' and first['raw'].startswith('<|channel>thought\n')
    again = L.MockLLM()(*conversation(('eye', {'findings': []}), ('chest', {'error': 'no such case'}), tools=('eye', 'chest')))
    assert again['tool_calls'] == [{'name': 'chest', 'arguments': {'case_id': '7'}}]            # an error is no answer
    finding = lambda name, p, **more: dict(finding=name, probability=p, **more)  # noqa: E731
    decide = lambda *findings: L.MockLLM()(*conversation(('classify', {'findings': list(findings)})))['tool_calls'][0]['arguments']  # noqa: E731
    # with verdicts: as they say, whatever the probability
    d = decide(finding('A', 0.4, verdict_of_the_validated_rule='present'), finding('B', 0.6, verdict_of_the_rule='absent'))
    assert (d['action'], d['findings_present'], d['findings_absent']) == ('final_diagnosis', ['A'], ['B'])
    assert decide(finding('A', 0.9, verdict_of_the_validated_rule='present'), finding('B', 0.3, verdict_of_the_validated_rule='not certain enough: a doctor reads'))['action'] == 'doctor_reads'
    # a case unlike all the tool knows: that is the reason, not a probability that lies within the limits
    d = L.MockLLM()(*conversation(('classify', {'this_case': 'unlike every image this tool knows', 'findings': [finding('A', 0.99)]})))['tool_calls'][0]['arguments']
    assert (d['action'], d['reason']) == ('doctor_reads', 'The case is unlike every image this tool knows.')
    # without verdicts: present from 0.5
    d = decide(finding('A', 0.5), finding('B', 0.499))
    assert (d['action'], d['findings_present'], d['findings_absent']) == ('final_diagnosis', ['A'], ['B'])


def test_the_mock_can_be_given_another_mind():
    reckless = L.MockLLM(decide=lambda answers: dict(action='final_diagnosis', findings_present=[], findings_absent=['A'], reason='fine'))
    assert reckless(*conversation(('classify', {'findings': []})))['tool_calls'][0]['arguments']['findings_absent'] == ['A']


def test_the_scripted_model_says_its_lines_then_nothing():
    llm = L.ScriptedLLM([{'content': 'a', 'tool_calls': []}])
    assert llm([], [])['content'] == 'a' and llm([], []) == {'content': 'hm', 'tool_calls': []}


# ------------------------------------------------------------------ a server with the OpenAI interface
def test_the_server_is_asked_and_read_as_the_interface_says():
    from PIL import Image
    seen = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            seen['path'], seen['body'] = self.path, json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            message = {'role': 'assistant', 'content': None, 'reasoning_content': 'look first', 'tool_calls': [
                {'id': 'x', 'type': 'function', 'function': {'name': 'classify', 'arguments': '{"case_id": "7"}'}},
                {'id': 'y', 'type': 'function', 'function': {'name': 'classify', 'arguments': '{"case_id": '}}]}
            body = json.dumps({'choices': [{'message': message}]}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = Server(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        messages = [{'role': 'user', 'content': [{'type': 'image', 'image': Image.new('RGB', (2, 2))}, {'type': 'text', 'text': 'Case 7'}]},
                    {'role': 'assistant', 'content': '', 'reasoning': '', 'tool_calls': [{'id': 'c0', 'type': 'function', 'function': {'name': 'classify', 'arguments': {'case_id': '7'}}}]},
                    {'role': 'tool', 'tool_call_id': 'c0', 'name': 'classify', 'content': '{}'},
                    {'role': 'assistant', 'content': 'hm', 'reasoning': 'thinking', 'tool_calls': []}]
        out = L.OpenAIServer('http://127.0.0.1:%d/v1/' % server.server_address[1], 'some-model')(messages, [{'type': 'function'}])
    finally:
        server.shutdown()
        server.server_close()
    assert out['tool_calls'] == [{'name': 'classify', 'arguments': {'case_id': '7'}}, {'name': 'classify', 'arguments': None}]      # unreadable: not guessed
    assert out['content'] == '' and out['reasoning'] == 'look first'
    body = seen['body']
    assert seen['path'] == '/v1/chat/completions' and body['model'] == 'some-model' and body['temperature'] == 0 and body['tools'] == [{'type': 'function'}]
    assert body['messages'][0]['content'][0]['image_url']['url'].startswith('data:image/png;base64,') and body['messages'][0]['content'][1] == {'type': 'text', 'text': 'Case 7'}
    assert body['messages'][1]['tool_calls'][0]['function']['arguments'] == '{"case_id": "7"}' and not {'reasoning', 'reasoning_content'} & set(body['messages'][1])
    assert 'tool_calls' not in body['messages'][3] and body['messages'][3]['reasoning'] == body['messages'][3]['reasoning_content'] == 'thinking'      # for vLLM, for llama.cpp


def test_a_server_that_sends_the_arguments_of_a_call_in_another_form_is_read_too(monkeypatch):
    """The interface says a string of JSON. Servers other than llama.cpp and vLLM also send the object itself, null, or no arguments at all"""
    sent = [{'name': 'a', 'arguments': '{"case_id": "7"}'},                      # a string of JSON: read
            {'name': 'b', 'arguments': {'case_id': '8'}},                        # the object itself: taken as it is
            {'name': 'c', 'arguments': None},                                    # null
            {'name': 'd'},                                                       # no arguments at all
            {'name': 'e', 'arguments': ['9']}, {'name': 'f', 'arguments': 9},    # neither a string nor an object
            {'name': 'g', 'arguments': '{"case_id": '}]                          # a string that broke off
    message = {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'c%d' % i, 'type': 'function', 'function': function} for i, function in enumerate(sent)]}

    class Answer:
        def __enter__(self):
            return self

        def __exit__(self, *error):
            pass

        def read(self, *n):
            return json.dumps({'choices': [{'message': message}]}).encode()
    monkeypatch.setattr(L, 'ask', lambda request, timeout: Answer())
    out = L.OpenAIServer('http://localhost:8080/v1', 'm')([{'role': 'user', 'content': 'x'}], [])
    # None: not guessed, and nothing raises. The agent tells the model that the call names no case it could read, and to call again
    assert out['tool_calls'] == [{'name': 'a', 'arguments': {'case_id': '7'}}, {'name': 'b', 'arguments': {'case_id': '8'}}, {'name': 'c', 'arguments': None},
                                 {'name': 'd', 'arguments': None}, {'name': 'e', 'arguments': None}, {'name': 'f', 'arguments': None}, {'name': 'g', 'arguments': None}]


def test_a_server_that_refuses_and_one_that_is_not_there():
    from argparse import Namespace

    from medgemma_tools.cli import make_llm

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.answer(404, b'no such page')

        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            self.answer(400, b'{"error": {"message": "the request exceeds the available context size"}}')

        def answer(self, status, body):
            self.send_response(status)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = Server(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    how = Namespace(llm='server', url='http://127.0.0.1:%d/v1' % server.server_address[1], model='m')
    try:
        llm = make_llm(how)                                                      # a server without a list of its models is there all the same
        with pytest.raises(RuntimeError, match='answered 400: .*exceeds the available context size'):
            llm([{'role': 'user', 'content': 'x'}], [])
    finally:
        server.shutdown()
        server.server_close()
    with pytest.raises(SystemExit, match='No language model answers at http://127.0.0.1.*Start its server first'):
        make_llm(how)                                                            # nothing listens there any more: said at the start, not on the page of the first case
    with pytest.raises(RuntimeError, match='no language model answers at http://127.0.0.1.*Start its server again'):
        llm([{'role': 'user', 'content': 'x'}], [])                              # it ended while cases were read


def test_a_slow_laptop_is_waited_for():
    assert L.OpenAIServer('http://127.0.0.1:8080/v1', 'm').patience == 3600 and L.OpenAIServer('https://gpu.example.org/v1', 'm').patience == 600
    with socket.create_server(('127.0.0.1', 0)) as busy:                     # it takes the question and does not answer
        threading.Timer(3, busy.close).start()                               # for a version that would wait on
        llm = L.OpenAIServer('http://127.0.0.1:%d/v1' % busy.getsockname()[1], 'm')
        llm.patience = 0.2
        with pytest.raises(RuntimeError, match='the language model at http://127.0.0.1.* has not answered within 0 minutes'):
            llm([{'role': 'user', 'content': 'x'}], [])


def test_the_image_for_a_model_on_this_machine_is_handed_to_no_proxy(monkeypatch):
    from PIL import Image
    asked = {'model': [], 'proxy': []}

    def listening(name):
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                asked[name].append((self.path, b'data:image/png' in self.rfile.read(int(self.headers['Content-Length']))))
                body = json.dumps({'choices': [{'message': {'content': name}}]}).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass
        server = Server(('127.0.0.1', 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server
    model, proxy = listening('model'), listening('proxy')
    for name in ('no_proxy', 'NO_PROXY', 'HTTP_PROXY'):                          # a hospital's machine: a proxy for everything, no exception for the machine itself
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('http_proxy', 'http://127.0.0.1:%d' % proxy.server_address[1])
    monkeypatch.setattr(urllib.request, '_opener', None)                         # urllib reads the proxies once and keeps them
    messages = [{'role': 'user', 'content': [{'type': 'image', 'image': Image.new('RGB', (2, 2))}]}]
    try:
        assert L.OpenAIServer('http://127.0.0.1:%d/v1' % model.server_address[1], 'm')(messages, [])['content'] == 'model' and not asked['proxy']
        assert L.OpenAIServer('http://gpu.example.org/v1', 'm')(messages, [])['content'] == 'proxy'          # to another machine it is the way
    finally:
        for server in (model, proxy):
            server.shutdown()
            server.server_close()
    assert asked == {'model': [('/v1/chat/completions', True)], 'proxy': [('http://gpu.example.org/v1/chat/completions', True)]}
