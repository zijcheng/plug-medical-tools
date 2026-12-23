"""The language models behind the agent. Each is a function
    llm(messages, tools) -> {'content': text, 'tool_calls': [{'name', 'arguments'}], 'reasoning': text, 'raw': text}

    MedGemma(model)           MedGemma 2 in this process, through transformers: on an NVIDIA card, a Mac's GPU or the CPU
    OpenAIServer(url, model)  any server with the OpenAI chat interface (vLLM, llama.cpp, Ollama)
    MockLLM()                 no model at all: calls every tool and decides as the tools say. For trying the pipeline on a CPU.
    ScriptedLLM(answers)      says what it is told to: for tests
Those that can also write a turn in words alone, without a call, have a method for it
    llm.say(messages)         what a report needs (report.py); a plain function is asked with an empty list of tools
and those that have a name a reader knows it by have it in `called`.

Messages are in the OpenAI form, except that the arguments of a call are objects and an image is
{'type': 'image', 'image': PIL image}. Patients' images stay on the machine the model runs on: MedGemma loads the
model into this process, and OpenAIServer should only be given an address of your own.
"""
import base64
import io
import json
import re
import urllib.error
import urllib.request
import zlib
from urllib.parse import urlsplit

from .report import LIST_NOW
from .tool import UNLIKE

QUOTE = '<|"|>'
SAID = 500                      # tokens a turn in words alone may take: a loop ends here, and what it says fits


# ------------------------------------------------------------------------------------- the call syntax of Gemma 4 / MedGemma 2
def parse_value(s, i):
    """one value of the call syntax at place i of s -> (value, place after it): <|"|>text<|"|>, [..], {key:..}, number, true, false, null"""
    if s.startswith(QUOTE, i):
        end = s.index(QUOTE, i + len(QUOTE))
        return s[i + len(QUOTE):end], end + len(QUOTE)
    if s[i] == '[':
        out, i = [], i + 1
        while s[i] != ']':
            value, i = parse_value(s, i)
            out.append(value)
            i += s[i] == ','
        return out, i + 1
    if s[i] == '{':
        out, i = {}, i + 1
        while s[i] != '}':
            if s.startswith(QUOTE, i):
                key, i = parse_value(s, i)
                i += 1
            else:
                colon = s.index(':', i)
                key, i = s[i:colon].strip(), colon + 1
            out[key], i = parse_value(s, i)
            i += s[i] == ','
        return out, i + 1
    word = re.compile(r'[^,\]}]*').match(s, i)
    text = word.group().strip()
    if not text:                                     # nothing where a value must stand: unreadable (and no progress: the loops above would not end)
        raise ValueError('no value at %d' % i)
    try:
        return json.loads(text), word.end()
    except ValueError:
        return text, word.end()


def parse_output(text):
    """The text of one turn of the model (special tokens kept) -> its content, its calls in order, and the reasoning it
    wrote before them (<|channel>thought ... <channel|>; MedGemma 2 writes one before every call, also with thinking
    switched off). A call that cannot be read has arguments None: the agent answers it with an error instead of
    guessing. What stands inside the reasoning is no call: a turn cut off in the middle of a thought has decided nothing."""
    reasoning = '\n'.join(part.strip() for part in re.findall(r'<\|channel>(?:thought)?(.*?)(?:<channel\|>|$)', text, re.S)).strip()
    said = re.sub(r'<\|channel>.*?(<channel\|>|$)', '', text, flags=re.S)
    calls = []
    for m in re.finditer(r'<\|tool_call>call:([\w.-]+)(\{.*?\})<tool_call\|>', said, re.S):
        try:
            arguments, end = parse_value(m.group(2), 0)
            arguments = arguments if end == len(m.group(2)) else None
        except (ValueError, IndexError):
            arguments = None
        calls.append({'name': m.group(1), 'arguments': arguments})
    content = re.sub(r'<\|tool_call>.*?(<tool_call\|>|$)', '', said, flags=re.S)
    return {'content': re.sub(r'<\|?[\w"]+\|?>', '', content).strip(), 'tool_calls': calls, 'reasoning': reasoning, 'raw': text}


def format_value(value):
    if isinstance(value, str):
        return QUOTE + value + QUOTE
    if isinstance(value, dict):                      # keys in alphabetical order, as the model's chat template writes them
        return '{' + ','.join('%s:%s' % (k if re.fullmatch(r'\w+', k) else QUOTE + k + QUOTE, format_value(v)) for k, v in sorted(value.items())) + '}'
    if isinstance(value, (list, tuple)):
        return '[' + ','.join(format_value(v) for v in value) + ']'
    return json.dumps(value)


def format_call(name, arguments):
    """a call written as the model's chat template writes it; parse_output reads it back"""
    return '<|tool_call>call:%s%s<tool_call|>' % (name, format_value(arguments))


# ------------------------------------------------------------------------------------- MedGemma 2
# The settings of the model cards of Gemma 4 and MedGemma 2. NOT the default here: see MedGemma below.
SAMPLING = dict(do_sample=True, temperature=1.0, top_p=0.95, top_k=64)


def seed_of(case_id, run=0):
    """the seed of a case's draws: the same case and run draw the same words again (on the same kind of GPU), another case or run draws others"""
    return zlib.crc32(str(case_id).encode()) + run


class MedGemma:
    """MedGemma 2 in this process.

    image_tokens      how many tokens an image becomes (70, 140, 280, 560 or 1120). 1120 is what MedGemma 2's own
                      processor uses for a single image; Gemma 4's uses 280. The number has to be handed to the
                      processor at every call, which this class does.
    sample            False (default): the most likely word each time. True: words drawn with the model card's settings
                      (SAMPLING), seeded per case; malformed decisions then get more frequent.
    max_new_tokens    per turn. MedGemma 2 writes a few hundred tokens of reasoning before every call; now and then the
                      reasoning runs in a circle up to this limit, the turn then holds no call and the case is referred.
    thinking          the chat template's switch for extended reasoning
    device            'cuda', 'mps' or 'cpu'; default: the best this machine has (devices.pick_device)
    dtype             the number format of the weights; default: what is safe on the device (devices.pick_dtype)
    local_files_only  True: nothing is fetched from the Hub (the model must have been downloaded before)
    weights           False: the processor only (for tests of the prompt)"""
    called = 'MedGemma'

    def __init__(self, model='google/medgemma-2-E4B-it', image_tokens=1120, max_new_tokens=1024, sample=False, run=0, thinking=False,
                 device=None, dtype=None, local_files_only=False, weights=True):
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor
        from .devices import pick_device, pick_dtype
        self.torch, self.name, self.max_new_tokens, self.thinking = torch, model, max_new_tokens, thinking
        self.image_tokens, self.sample, self.run = image_tokens, sample, run
        self.processor = AutoProcessor.from_pretrained(model, local_files_only=local_files_only)
        self.model = self.device = self.dtype = None
        if weights:
            self.device = pick_device(device)
            self.dtype = dtype if dtype is not None else pick_dtype(self.device)
            how = dict(dtype=self.dtype, use_kernels=False, local_files_only=local_files_only)     # use_kernels=False: no compiled code is fetched
            if self.device.type == 'cuda' and self.device.index is None:
                how['device_map'] = 'auto'                       # NVIDIA: spread over the cards there are
            self.model = AutoModelForMultimodalLM.from_pretrained(model, **how)
            if 'device_map' not in how:                          # one named card, a Mac's GPU, the CPU: loaded, then moved there
                self.model = self.model.to(self.device)
            self.model.eval()

    def describe(self):
        return dict(model=self.name, image_tokens=self.image_tokens, max_new_tokens=self.max_new_tokens, thinking=self.thinking,
                    sample=[self.run] if self.sample else False)

    def start_case(self, case_id):
        self.torch.manual_seed(seed_of(case_id, self.run))

    def prepare(self, messages, tools):
        return self.processor.apply_chat_template(messages, tools=tools, tokenize=True, return_dict=True, return_tensors='pt', add_generation_prompt=True,
                                                  enable_thinking=self.thinking, processor_kwargs={'images_kwargs': {'max_soft_tokens': self.image_tokens}})

    def __call__(self, messages, tools, max_new_tokens=None):
        inputs = self.prepare(messages, tools).to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens or self.max_new_tokens, **(SAMPLING if self.sample else dict(do_sample=False)))
        return parse_output(self.processor.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=False))

    def say(self, messages):
        return self(messages, None, SAID)


# ------------------------------------------------------------------------------------- a server
THIS_MACHINE = ('127.0.0.1', 'localhost', '::1')


def ask(request, timeout):
    """urlopen, but a server on this machine is asked directly: Python would hand a request with the image in it to the web proxy
    of the system, which is another machine and cannot reach this one's server anyway"""
    here = urlsplit(getattr(request, 'full_url', request)).hostname in THIS_MACHINE
    return (urllib.request.build_opener(urllib.request.ProxyHandler({})).open if here else urllib.request.urlopen)(request, timeout=timeout)


class OpenAIServer:
    """A server with the OpenAI chat interface: llama.cpp's llama-server (the README has the command), or vLLM started with
    --enable-auto-tool-choice --tool-call-parser gemma4. url: up to and including /v1. Run with llama.cpp 1.2.0 and MedGemma 2;
    not yet with vLLM.

    thinking    the chat template's switch for extended reasoning: True, False, or None: as the server was started. It stands at the
                beginning of the prompt. `say` switches it off, for a turn in words is to be the words that were asked for; only
                after a tool has answered in the conversation it is left as it stands (`say` has the reason)"""

    AFTER_A_TOOL = 'a turn in words after a tool has answered runs as a call does, with the reasoning before it'      # part of Agent.version()

    def __init__(self, url, model, max_new_tokens=1024, thinking=None):
        self.address, self.model, self.max_new_tokens, self.thinking = url.rstrip('/'), model, max_new_tokens, thinking
        self.url = self.address + '/chat/completions'
        self.called = 'MedGemma' if 'medgemma' in model.lower() else 'The model'
        self.patience = 3600 if urlsplit(self.address).hostname in THIS_MACHINE else 600         # seconds for one answer: a laptop without a graphics card can need half an hour

    def describe(self):
        return dict(server=self.model, max_new_tokens=self.max_new_tokens, **({} if self.thinking is None else dict(thinking=self.thinking)))

    def there(self):
        """OSError if nothing answers at the address; whatever answers will do"""
        try:
            ask(self.address + '/models', timeout=10).close()
        except urllib.error.HTTPError:
            pass

    @staticmethod
    def convert(message):
        m = dict(message)
        if isinstance(m.get('content'), list):
            m['content'] = [{'type': 'image_url', 'image_url': {'url': OpenAIServer.encode(c['image'])}} if c['type'] == 'image' else c for c in m['content']]
        if m.get('reasoning'):
            m['reasoning_content'] = m['reasoning']              # vLLM reads the first name, llama.cpp the second, and neither says so when it reads none
        else:
            m.pop('reasoning', None)
        if m.get('tool_calls'):
            m['tool_calls'] = [dict(c, function=dict(c['function'], arguments=json.dumps(c['function']['arguments']))) for c in m['tool_calls']]
        elif 'tool_calls' in m:
            del m['tool_calls']
        return m

    @staticmethod
    def encode(image):
        buffer = io.BytesIO()
        image.save(buffer, 'PNG')
        return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()

    def say(self, messages):
        if any(m.get('role') == 'tool' for m in messages):
            # A tool has answered in this conversation, or refused a call: the one that marks lesions, before the model looks at its marks. Kept from
            # reasoning there, MedGemma 2 E4B planned inside its answer in every such turn ('The user wants me to ...') and ended five
            # of six looks before the list of lesions. With the reasoning it has before a call, its words came as they were asked for
            # in five photographs of five, and sooner (llama.cpp on 8 CPU cores, photographs of IDRiD, 2026-12-23). Where no tool
            # had answered, its words came clean without reasoning (the same six photographs, twice)
            return self(messages, None)
        # both: llama.cpp 1.2.0 with MedGemma 2 reasoned on with the first alone. The second is a name of llama.cpp; vLLM does without
        return self(messages, None, max_tokens=SAID, chat_template_kwargs=dict(enable_thinking=False), reasoning_budget_tokens=0)

    def __call__(self, messages, tools, **more):
        body = dict(model=self.model, messages=[self.convert(m) for m in messages], temperature=0, max_tokens=self.max_new_tokens,
                    **(dict(tools=tools) if tools else {}), **({} if self.thinking is None else dict(chat_template_kwargs=dict(enable_thinking=self.thinking))))
        body.update(more)
        request = urllib.request.Request(self.url, json.dumps(body).encode(), {'Content-Type': 'application/json'})
        try:
            with ask(request, timeout=self.patience) as answer:
                message = json.load(answer)['choices'][0]['message']
        except urllib.error.HTTPError as error:                  # the reason stands in the body: a prompt too long, a model still loading
            raise RuntimeError('the server of the language model answered %d: %s' % (error.code, error.read(500).decode('utf-8', 'replace'))) from None
        except OSError as error:
            why = getattr(error, 'reason', error)
            if isinstance(why, TimeoutError):                    # it is at work still, or stuck
                raise RuntimeError('the language model at %s has not answered within %.0f minutes' % (self.address, self.patience / 60)) from None
            raise RuntimeError('no language model answers at %s (%s). Start its server again' % (self.address, why)) from None      # it has ended since the start
        calls = []
        for c in message.get('tool_calls') or []:
            # The interface says a string of JSON, and llama.cpp and vLLM send one. Other servers send the object itself, null, or nothing.
            # An object is taken as it is. Anything else is None, as a string that broke off: the agent answers it with an error instead of guessing
            arguments = c['function'].get('arguments')
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    arguments = None
            elif not isinstance(arguments, dict):
                arguments = None
            calls.append({'name': c['function']['name'], 'arguments': arguments})
        return {'content': message.get('content') or '', 'tool_calls': calls,
                'reasoning': message.get('reasoning') or message.get('reasoning_content') or '', 'raw': json.dumps(message, ensure_ascii=False)}


# ------------------------------------------------------------------------------------- no model
def follow_the_tools(answers):
    """The decision of a model that does as the tools say. answers: {tool name: what the tool answered}.
    Where a tool gives the verdict of its rule, that verdict; where it gives none, present from a probability of 0.5."""
    present, absent, quoted = [], [], []
    for answer in answers.values():
        if UNLIKE in answer:
            return dict(action='doctor_reads', findings_present=[], findings_absent=[], reason='The case is ' + answer[UNLIKE] + '.')
        for f in answer.get('findings', []):
            verdict = f.get('verdict_of_the_validated_rule', f.get('verdict_of_the_rule'))
            if verdict is None:
                verdict = 'present' if f['probability'] >= 0.5 else 'absent'
            if verdict not in ('present', 'absent'):
                return dict(action='doctor_reads', findings_present=[], findings_absent=[],
                            reason='%s: probability %.3f, which the tool does not hold certain enough.' % (f['finding'], f['probability']))
            (present if verdict == 'present' else absent).append(f['finding'])
            quoted.append('%s %.3f' % (f['finding'], f['probability']))
    return dict(action='final_diagnosis', findings_present=present, findings_absent=absent, reason='Probabilities: ' + '; '.join(quoted) + '.')


SEES = 'This stand-in looks at no image.\nLESION: none'


def takes_the_marks(answers):
    """What a model says it sees that takes every mark it was told of for a lesion: one line each, 'clear' where the tool calls the
    mark certain. answers: what the marking tools answered. None where they marked nothing."""
    lines = ['LESION: %s | %s | %s' % (one['kind'], m['place'], 'clear' if m.get('certain') else 'possible')
             for answer in answers for one in answer.get('marked') or [] for m in one['largest']]
    return 'This stand-in looks at no image: it takes over what the tool marked.\n' + '\n'.join(lines) if lines else None


class MockLLM:
    """A stand-in for the language model that needs no GPU and no download: it calls every tool, then hands in the
    decision `decide` makes of the tools' answers (default: follow_the_tools). It writes its turns in MedGemma's own
    call syntax, so the parser, the agent and the guard run exactly as they do with the real model. It looks at no image.

        MockLLM()                                     an obedient model
        MockLLM(decide=lambda answers: {...})         any other: e.g. one that reports everything as absent, to watch the guard
        MockLLM(sees='LESION: scar | centre | clear') what it says it saw in the image, for an agent that writes reports
    Left to itself it says it saw no lesion; after a tool that marks lesions, those the tool told it of (takes_the_marks)."""
    called = 'The stand-in for MedGemma'

    def __init__(self, decide=follow_the_tools, sees=None):
        self.decide, self.sees = decide, sees

    def describe(self):
        return dict(mock=getattr(self.decide, '__name__', 'decide'))

    def __call__(self, messages, tools):
        names = [t['function']['name'] for t in tools if t['function']['name'] != 'submit_decision']
        asked = next(c['text'] for m in messages if m['role'] == 'user' for c in m['content'] if c['type'] == 'text')
        case_id = re.match(r'Case (.*?): one ', asked).group(1)
        answers = {}
        for m in messages:
            if m['role'] == 'tool' and m['name'] in names and 'error' not in json.loads(m['content']):
                answers[m['name']] = json.loads(m['content'])
        missing = [n for n in names if n not in answers]
        if missing:
            raw = '<|channel>thought\nI examine the case with %s first.\n<channel|>' % ' and '.join(missing)
            raw += ''.join(format_call(n, {'case_id': case_id}) for n in missing)
        else:
            raw = '<|channel>thought\nEvery tool has answered. I decide.\n<channel|>' + format_call('submit_decision', self.decide(answers))
        return parse_output(raw + '<|tool_response>')

    def say(self, messages):
        """what it `sees`; where it is asked for the list that this left out, that it saw no lesion; and at the end a report in the
        form that is asked for, which leaves the words to the program"""
        asked = messages[-1]['content'] if messages and isinstance(messages[-1]['content'], list) else []
        if any(c['type'] == 'text' and c['text'].startswith(LIST_NOW.split('\n')[0]) for c in asked):
            return parse_output('LESION: none')
        first = not any(m['role'] == 'assistant' and not m.get('tool_calls') for m in messages)        # a turn that called a marking tool is no turn in words
        marked = [json.loads(m['content']) for m in messages if m['role'] == 'tool' and 'error' not in json.loads(m['content'])]
        sees = self.sees if self.sees is not None else takes_the_marks(marked) or SEES
        return parse_output(sees if first else 'FINDINGS:\nMEASURED:\nASSESSMENT:')


class ScriptedLLM:
    """Says the given answers in turn, then nothing. An answer: {'content': text, 'tool_calls': [{'name', 'arguments'}]}."""

    def __init__(self, answers):
        self.answers = iter(answers)

    def __call__(self, messages, tools):
        return next(self.answers, {'content': 'hm', 'tool_calls': []})
