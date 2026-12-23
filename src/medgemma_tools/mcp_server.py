"""The tools over MCP: Claude calls them from the app on a phone, the desktop app or claude.ai; the guard has the last word.

    medgemma-tools serve --tool card.yaml --public-url https://the-address-of-this-machine
    serve([tool], public_url='https://the-address-of-this-machine')            the same from Python

It prints the address of the connector. Add that to Claude as a custom connector (on claude.ai or in the desktop app;
the phone gets it from there). Claude's servers call the connector, not the phone: the address has to be one the
internet can reach, over https. A tunnel to this machine does that, or a machine that has such an address already.

What Claude is given, and how a case goes:

    new_case()                       -> a case id and the address of the case's page. The user puts the image there
                                        themselves: an image in the conversation does not reach a tool. Where the
                                        app can, it shows the button for that in the conversation (mcp_view.py).
    <your tool>(case_id)             -> what the tool measured, word for word what MedGemma is told
    submit_decision(case_id, ...)    -> what goes out: reported with its findings, or referred to a doctor

The rule is the agent's (agent.py): a case goes out without a doctor only if Claude called every tool, handed in a
well-formed final diagnosis AND the limits of the tools report the same findings. Claude can send a case to a doctor
that the rule would have reported, never the other way round. The first decision on a case is the decision: a second
one gets the first one's outcome again, and a tool asked twice gives its first answer again (the passes of a Bayesian
network are not drawn anew until they suit).

A tool that marks where lesions are (segment.py) is called before the others, as the agent has MedGemma do: another tool asked
before it answers `call first`. Its marks are numbers like any other answer. Nothing tells this server whether Claude has thought
about them before it asks the next tool: the order of the calls is all it holds.

Where the image goes. From the user's browser to this server, and no further: Claude is told the numbers, not shown
the picture. It is held in memory, never written to a file, and dropped when the case is decided (a small copy for the
result page, and the copy on which a tool drew its marks, stay until the case is forgotten, an hour after it began).
show_image=True sends Claude a copy with the first tool's answer, as the agent shows MedGemma the image, with the marks
drawn in where that tool marks lesions; the picture then leaves this machine. The page of a case shows the picture with the
marks to whoever has its address; the card in the conversation lists the marks without a picture.

Who can use it. Whoever has the address of the connector can start cases and run the tools: the key in it is the only
lock, so keep the address to yourself. Whoever has the address of a case's page can put an image there and read the
result.

What is not in this server's hands: what Claude writes in the conversation. The outcome that counts is the one
submit_decision returns and the case's page shows.

Needs the mcp package, version 2 (Python 3.10 or newer): pip install "medgemma-tools[mcp]"
"""
import base64
import io
import json
import os
import secrets
import threading
import time

from .agent import DECISION, Agent, check_decision, eight_bits
from .display import headline, result_card, result_text, small_copy
from .mcp_view import CARD, EXTENSION, MIME, TOOL_META, URI, resource_meta, view
from .pages import HEADERS, MAX_BYTES, PICK, TOO_LARGE, check_key, notice, open_image, page

NEW_CASE = ('Start a case. Returns its case_id and the address of a page where the user puts the image themselves: an image in the '
            'conversation does not reach the tools. Call it first, give the user the address, and go on when they say the image is there. '
            'Where the app can, it also shows a button for the image right here; the address does the same.')
AFTER_NEW_CASE = ' Takes the case_id of new_case, once the user has put the image on the page of the case.'
OUTCOME = ' Its answer is what goes out: your decision, checked against the limits of the tools.'
CASE_ID = {'type': 'string', 'description': 'the case, as new_case named it'}

# What Claude is told about the tools as a whole: the instructions of the agent (agent.SYSTEM), for a model that is handed the image
# by the user through a page, and that has a user to tell the outcome to.
INSTRUCTIONS = """These tools read medical images with classifiers that say how certain they are. For every case one thing is decided: is the reading certain enough to stand without a doctor having looked at the image?
1. Call new_case and give the user the address it returns. They put the image there themselves, at the address or with the button the app may show under the call; an image in the conversation does not reach the tools. Go on when they say it is there.
2. Call every examination tool with the case id.%s
3. Call submit_decision once. final_diagnosis: the reading is certain enough to stand as it is, for a disease that is clearly present as well as for one that is clearly absent; put every finding the tools report into exactly one of the two lists. doctor_reads: it is not certain enough. Rest the decision on the tools' output: the probability of each finding and how uncertain it is (the width of the interval where there is one, and the entropy: 0 bits is certain, 1 bit no better than a coin). Where a tool gives the verdict of its validated rule, follow it%s. A missed disease is worse than an unneeded reading: when in doubt, choose doctor_reads. Never invent a number.
4. submit_decision answers with what goes out. The server has checked your decision against the limits of the tools and has the last word; the first decision on a case is final. Tell the user that outcome as it stands, with the numbers behind it and the address of the result. If the case is referred, say that a doctor must read the image, and call no finding present or absent yourself.
%s
Research software. Not a medical device, and not for use in the care of patients."""
BLIND = ('', 'You are not shown the image, only what the tools measured.')
# ... with a tool that marks lesions (%s: its name; then what the picture shows, where Claude is sent one)
MARKS_FIRST = (' Call %s first: it marks the places where it finds lesions, each with a probability.%s A mark shows where to look. It is no diagnosis: '
               'the tool overlooks lesions and marks things that are none, so no finding is present because of a mark, and none is absent because nothing was marked.')
MARKS_SHOWN = ' The image comes back with a line round every marked place: look at each of them, and at the rest of the image, before you call the next tool.'
SEEING = (' unless the image speaks against it', 'The image comes with the first tool\'s answer. Choose doctor_reads also when it is of poor quality, '
          'when it shows something the tools do not cover, or when what you see disagrees with a tool.')

def picture(image, side=1024):
    """a copy of the image for Claude to look at: JPEG, at most `side` pixels a side (the tools read the image itself)"""
    buffer = io.BytesIO()
    small_copy(image, side).save(buffer, 'JPEG', quality=90)
    return buffer.getvalue()


class Desk:
    """Where the cases are kept while Claude works on them. It knows nothing of MCP: `call` takes the name and the
    arguments of a call and gives the answer, `put_image` takes an upload, `page` draws a case.

    tools               one MedicalTool or several, as for the Agent. They read case['image'].
    public_url          the address this server is reached at from outside, for the pages of the cases
    show_image          True: Claude is sent a copy of the image with the first tool's answer
    require_validated   True: a case goes out only on limits set by `calibrate`
    keep                seconds a case is kept from its beginning; max_cases: how many at once (the oldest go first)
    clock               the time of day: time.monotonic stands still while a Mac sleeps, and a case would outlive its hour by the night"""

    def __init__(self, tools, public_url='http://127.0.0.1:8000', show_image=False, require_validated=False, keep=3600, max_cases=100, clock=time.time):
        self.agent = Agent(None, tools, require_validated=require_validated)     # no model of its own: it holds the tools and the guard
        self.by_name = {t.name: t for t in self.agent.tools}
        if 'new_case' in self.by_name:
            raise ValueError('new_case is taken: give the tool another name')
        other = [t.name for t in self.agent.tools if getattr(t, 'input', 'image') != 'image']
        if other:
            raise ValueError('a case of this server is an image; these tools read another field of the case: %s' % ', '.join(other))
        self.public_url, self.show_image, self.keep, self.max_cases, self.clock = public_url.rstrip('/'), show_image, keep, max_cases, clock
        self.first = [t.name for t in self.agent.first]                          # the tools that mark lesions: they answer before the others
        self.cases, self.lock = {}, threading.Lock()                             # one call at a time: the tools share one network

    # ------------------------------------------------------------------ what Claude is shown
    def instructions(self):
        unless, image = SEEING if self.show_image else BLIND
        marks = MARKS_FIRST % (' and '.join(self.first), MARKS_SHOWN if self.show_image else '') if self.first else ''
        return INSTRUCTIONS % (marks, unless, image)

    def schemas(self):
        """the tools as Claude is shown them: [{'name', 'description', 'parameters'}]"""
        decision, asked = DECISION['function'], DECISION['function']['parameters']
        out = [dict(name='new_case', description=NEW_CASE, parameters={'type': 'object', 'properties': {}})]
        out += [dict(name=t.name, description=t.description.rstrip() + AFTER_NEW_CASE, parameters=t.schema()['function']['parameters']) for t in self.agent.tools]
        return out + [dict(name='submit_decision', description=decision['description'] + OUTCOME, parameters=dict(
            asked, properties=dict({'case_id': CASE_ID}, **asked['properties']), required=['case_id'] + asked['required']))]

    def address(self, case):
        return '%s/case/%s' % (self.public_url, case['id'])

    # ------------------------------------------------------------------ the cases
    def forget(self):
        """cases older than `keep` go, and the oldest of more than `max_cases`"""
        now = self.clock()
        for case_id in [k for k, c in self.cases.items() if now - c['began'] > self.keep]:
            del self.cases[case_id]
        for case_id in list(self.cases)[:max(0, len(self.cases) - self.max_cases)]:
            del self.cases[case_id]

    def tidy(self, stop, every=1.0):
        """`forget` on time, until stop (a threading.Event) is set: nobody has to call before an image goes"""
        while not stop.wait(every):
            with self.lock:
                self.forget()

    def new_case(self):
        case = dict(id=secrets.token_hex(10), began=self.clock(), image=None, thumb=None, shown=False, answers={}, verdicts={}, marks={}, pictures={}, result=None)
        self.cases[case['id']] = case
        self.forget()
        rest = [name for name in self.by_name if name not in self.first]
        order = '%s first, then %s' % (' and '.join(self.first), ' and '.join(rest)) if self.first and rest else ' and '.join(self.by_name)
        return {'case_id': case['id'], 'page_for_the_image': self.address(case), 'kept_for_minutes': round(self.keep / 60),
                'next': 'Give the user the address. They put one %s there. When they say it is there, call %s with this case_id, then submit_decision.'
                        % (', '.join(sorted({t.modality for t in self.agent.tools})), order)}

    def put_image(self, case_id, data):
        """The user's upload. Returns a sentence for them; LookupError: no such case; ValueError: no image, or too late for one."""
        with self.lock:
            self.forget()
            case = self.cases.get(case_id)
            if case is None:                                                     # asked first: nothing is opened for someone who has no case
                raise LookupError('No such case. A case is kept for %d minutes: ask Claude for a new one.' % round(self.keep / 60))
            if case['answers'] or case['result']:                                # what the tools measured belongs to the image they were given
                raise ValueError('This case has been examined already. Ask Claude for a new case for another image.')
            image = open_image(data)
            if self.show_image:
                eight_bits(image)
            case['image'], case['thumb'] = data, small_copy(image)               # kept as it came: unfolded, a photograph of 6 MB takes 180
            return 'The image is here. Go back to Claude and say so.'

    def call(self, name, arguments):
        """One call of Claude's -> (the answer, a JPEG to show with it or None). An answer with 'error' changes nothing."""
        arguments = arguments if isinstance(arguments, dict) else {}
        with self.lock:
            self.forget()
            if name == 'new_case':
                return self.new_case(), None
            case = self.cases.get(str(arguments.get('case_id')))
            if case is None or name not in list(self.by_name) + ['submit_decision']:
                return {'error': 'no such tool or case; the tools are %s, a case begins with new_case and is kept for %d minutes'
                                 % (', '.join(['new_case'] + list(self.by_name) + ['submit_decision']), round(self.keep / 60))}, None
            if case['result'] is not None:                                       # decided: nothing is measured or decided a second time
                return self.outcome(case), None
            if name == 'submit_decision':
                if set(case['answers']) != set(self.by_name):
                    return {'error': 'call first: ' + ', '.join(sorted(set(self.by_name) - set(case['answers'])))}, None
                case['result'] = self.agent.result(case['id'], check_decision(arguments, self.agent.findings), case['answers'], case['verdicts'],
                                                   marks=case['marks'] if self.first else None)
                case['image'] = None                                             # the picture has done its work
                return self.outcome(case), None
            if case['image'] is None:
                return {'error': 'case %s has no image yet: the user puts it at %s' % (case['id'], self.address(case))}, None
            ahead = [first for first in self.first if first not in case['answers']]
            if ahead and name not in self.first:                                 # the marks come first: they show where to look
                return {'error': 'call first: ' + ', '.join(ahead)}, None
            show = self.show_image and not case['shown']
            image, marked = open_image(case['image']) if show or name not in case['answers'] else None, None
            if name not in case['answers']:                                      # asked again, a tool gives its first answer again
                try:
                    answer, verdicts, marked = self.read(name, case, image)
                except Exception as error:                                       # the network could not read this image
                    return {'error': 'the tool could not read the image: %s' % error}, None
                case['answers'][name] = answer
                case['verdicts'].update(verdicts)
            case['shown'] = case['shown'] or show
            return case['answers'][name], (marked if self.show_image else None) or (picture(image) if show else None)

    def read(self, name, case, image):
        """(a tool's answer, its verdicts, None). For a tool that marks lesions: (its answer, no verdicts, a JPEG of the image with its
        marks drawn in, or None where it marked nothing); the marks and that picture are kept with the case, for the result"""
        tool = self.by_name[name]
        if not tool.first:
            return (*tool.run({'id': case['id'], 'image': image}), None)
        read = tool.read({'id': case['id'], 'image': image})
        case['marks'][name] = read['marks']
        if read['picture'] is not None:
            case['pictures'][name] = picture(read['picture'])
        return read['answer'], {}, case['pictures'].get(name)

    def where(self):
        """where an image goes, in a sentence for the one who is about to send it"""
        return 'One %s. It goes to the server of the tools; Claude is %s.' % (
            ', '.join(sorted({t.modality for t in self.agent.tools})), 'sent a copy to look at' if self.show_image else 'told the numbers, not shown the picture')

    def card(self, case_id):
        """The result card of a decided case for the page in the conversation, without the style the page has already; None if
        there is none. It travels through Claude's servers: the small copy of the image is on it only where Claude is shown the image anyway,
        and the marks of a tool that marks lesions are listed without their picture (the page of the case has it)."""
        with self.lock:
            case = self.cases.get(case_id)
            if case is None or case['result'] is None:
                return None
            return result_card(case['result'], image=case['thumb'] if self.show_image else None).split('</style>', 1)[1]

    def outcome(self, case):
        """what Claude is told of a decided case"""
        r = case['result']
        return {'case_id': r['case_id'], 'outcome': headline(r), 'action': r['action'], 'findings_present': r['findings_present'],
                'findings_absent': r['findings_absent'], 'why': r['why'], 'validated': r['validated'], 'in_words': result_text(r),
                'page_of_the_result': self.address(case),
                'next': 'This is what goes out; the decision on this case is made. Tell the user as it stands, with the address of the result.'
                        + ('' if r['action'] == 'report' else ' A doctor must read the image: call no finding present or absent yourself.')}

    # ------------------------------------------------------------------ the page of a case
    def page(self, case_id):
        """(the page of a case as HTML, found or not). Before the image: where to put it; after the decision: the result card."""
        with self.lock:
            self.forget()
            case = self.cases.get(case_id)
            if case is None:
                return page('No such case', notice('No such case', 'A case is kept for %d minutes. Ask Claude for a new one.' % round(self.keep / 60))), False
            if case['result'] is not None:                                       # with the pictures of the marks: this page comes from here, not through Claude
                pictures = {name: open_image(data) for name, data in case['pictures'].items()}
                return page('Case %s' % case['id'], result_card(dict(case['result'], pictures=pictures) if pictures else case['result'], image=case['thumb'])), True
            if case['answers']:
                head, more = ('The image has been examined', 'Claude has the numbers and has not handed in its decision yet. Come back when it has.'), ''
            elif case['image'] is not None:
                head, more = ('The image is here', 'Go back to Claude and say so.'), PICK % 'Choose another image'
            else:
                head, more = ('Put the image here', self.where()), PICK % 'Choose the image'
            return page(head[0], notice(head[0], head[1], 'Case %s' % case['id'], case['thumb'], more)), True


# ------------------------------------------------------------------------------------- MCP and the web
def need_mcp():
    """says what to install, where Python would only say what it did not find (version 1 of mcp has other names for everything used here)"""
    from importlib import metadata
    try:
        found = int(metadata.version('mcp').split('.')[0]) >= 2
    except (metadata.PackageNotFoundError, ValueError):
        found = False
    if not found:
        raise ImportError('the MCP server needs the mcp package, version 2 (Python 3.10 or newer): pip install "medgemma-tools[mcp]"')


def protocol(desk):
    """the desk as an MCP server (mcp.server.Server): its tools listed and called"""
    need_mcp()
    import anyio
    import mcp.types as T
    from mcp.server import Server
    from mcp.shared.exceptions import MCPError

    from . import __version__

    async def list_tools(ctx, params):                                           # the first and the last tool name the page the app may draw under them
        return T.ListToolsResult(tools=[T.Tool(name=s['name'], description=s['description'], input_schema=s['parameters'],
                                               _meta=TOOL_META if s['name'] in ('new_case', 'submit_decision') else None) for s in desk.schemas()])

    async def call_tool(ctx, params):
        answer, shown = await anyio.to_thread.run_sync(desk.call, params.name, params.arguments)        # a network at work must not hold up the server
        content = [T.TextContent(type='text', text=json.dumps(answer))]
        if shown is not None:
            content.append(T.ImageContent(type='image', data=base64.b64encode(shown).decode('ascii'), mime_type='image/jpeg'))
        card = desk.card(answer['case_id']) if 'page_of_the_result' in answer else None
        return T.CallToolResult(content=content, structured_content=answer, is_error='error' in answer, _meta={CARD: card} if card else None)

    async def list_resources(ctx, params):
        return T.ListResourcesResult(resources=[T.Resource(name='The case in the conversation', uri=URI, mime_type=MIME, _meta=resource_meta(desk.public_url))])

    async def read_resource(ctx, params):
        if str(params.uri) != URI:
            raise MCPError(-32602, 'no such resource: %s' % params.uri)
        return T.ReadResourceResult(contents=[T.TextResourceContents(uri=URI, mime_type=MIME, text=view(desk.where(), __version__),
                                                                     _meta=resource_meta(desk.public_url))])

    server = Server('medgemma-tools', version=__version__, instructions=desk.instructions(), on_list_tools=list_tools, on_call_tool=call_tool,
                    on_list_resources=list_resources, on_read_resource=read_resource)
    server.extensions[EXTENSION] = {}
    return server


def application(desk, key):
    """The web application (Starlette; run it with uvicorn). MCP is spoken at /<key>/mcp; a case's page is at /case/<id>,
    where GET draws it and PUT takes the image."""
    need_mcp()
    import anyio
    from mcp.server.transport_security import TransportSecuritySettings
    from starlette.responses import HTMLResponse, PlainTextResponse
    from starlette.routing import Route

    def page(request):
        text, found = desk.page(request.path_params['case_id'])
        return HTMLResponse(text, 200 if found else 404, HEADERS)

    # The button in the conversation sends the image from a frame of Claude's, which is another origin than this server. Any origin
    # may send: the address of the case is the permission, and there is no cookie or login here that a page could borrow.
    anywhere = dict(HEADERS, **{'Access-Control-Allow-Origin': '*'})
    asked_first = dict(anywhere, **{'Access-Control-Allow-Methods': 'PUT', 'Access-Control-Allow-Headers': 'Content-Type', 'Access-Control-Max-Age': '600'})

    async def put(request):
        case_id, parts, size = request.path_params['case_id'], [], 0
        if case_id in desk.cases:                                               # nothing is taken in for a case there is not
            async for chunk in request.stream():
                parts.append(chunk)
                size += len(chunk)
                if size > MAX_BYTES:
                    return PlainTextResponse(TOO_LARGE, 413, anywhere)
        try:
            return PlainTextResponse(await anyio.to_thread.run_sync(desk.put_image, case_id, b''.join(parts)), 200, anywhere)
        except LookupError as error:
            return PlainTextResponse(error.args[0], 404, anywhere)
        except ValueError as error:
            return PlainTextResponse(str(error), 400, anywhere)

    def may_i(request):                                                          # a browser asks before it sends from another origin
        return PlainTextResponse('', 204, asked_first)

    # The check of the Host header guards a server on one's own machine that has no lock. This one is called under the name of a
    # tunnel or a host, which the check would refuse, and has its lock in the address.
    return protocol(desk).streamable_http_app(
        streamable_http_path='/%s/mcp' % check_key(key), json_response=True, stateless_http=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
        custom_starlette_routes=[Route('/case/{case_id}', page, methods=['GET']), Route('/case/{case_id}', put, methods=['PUT']),
                                 Route('/case/{case_id}', may_i, methods=['OPTIONS'])])


def serve(tools, host='127.0.0.1', port=8000, public_url=None, key=None, **options):
    """Serve the tools until stopped.

    public_url   the address the internet reaches this server at (a tunnel's, a host's); default: this machine alone
    key          the lock of the connector's address; default: MEDGEMMA_TOOLS_MCP_KEY from the environment, else a new one at every start
    options      show_image, require_validated, keep, max_cases: see Desk"""
    import uvicorn
    public_url = (public_url or 'http://%s:%d' % (host, port)).rstrip('/')
    key = check_key(key or os.environ.get('MEDGEMMA_TOOLS_MCP_KEY') or secrets.token_urlsafe(24))
    desk = Desk(tools, public_url, **options)
    app = application(desk, key)
    print('Tools: %s' % ', '.join(desk.by_name))
    print('Claude is %s.' % ('sent a copy of every image' if desk.show_image else 'told the numbers and not shown the images: they stay on this machine'))
    print('The connector for Claude. Whoever has this address can use the tools: keep it to yourself.\n  %s/%s/mcp' % (public_url, key))
    if not public_url.startswith('https://'):
        print('Claude cannot reach this address: it needs one on the internet, over https. Start again with that address as the public url.')
    stop = threading.Event()
    threading.Thread(target=desk.tidy, args=(stop,), daemon=True).start()
    try:
        uvicorn.run(app, host=host, port=port, log_level='warning')             # no line per request: the addresses hold the key and the cases
    finally:
        stop.set()
