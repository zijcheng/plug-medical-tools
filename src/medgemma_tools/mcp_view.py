"""What Claude shows inside the conversation: the button that takes the image, and the result card (MCP Apps).

A tool of an MCP server can name a page that the app draws in the conversation, in a frame of its own. Here new_case
and submit_decision name the same one. After new_case it shows a button: the image goes from the frame straight to this
server, as it does from the page of the case, and Claude is told that it is there. After submit_decision it shows the
result card. Where an app draws no such page, nothing is lost: the tools answer in words as before, with the address
of the case's page.

The page speaks to the app in the messages of MCP Apps (https://github.com/modelcontextprotocol/ext-apps, version
2026-01-26), written out here: like the card, it loads nothing from anywhere. It has been run against the host side of
that project's own library in a browser, not yet in the Claude apps.

An image attached to the conversation is another matter: Claude hands those only to connectors of its directory, not to
one added by its address.
"""
import json

from .display import STYLE
from .pages import MAX_BYTES, PAGE_STYLE, TOO_LARGE

URI = 'ui://medgemma-tools/case'
MIME = 'text/html;profile=mcp-app'
EXTENSION = 'io.modelcontextprotocol/ui'
TOOL_META = {'ui': {'resourceUri': URI}, 'ui/resourceUri': URI}             # the second key: the name hosts read before the first was settled
CARD = 'medgemma-tools/card'                                 # where a result carries its card: in _meta, which is for the page and not for the model

VIEW = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Case</title><style>__STYLE__
body { padding: 0; background: transparent; }
main { margin: 0; }
.mgt-card { margin: 0; }
.mgt-card .mgt-button { min-height: 2.75rem; }
</style></head><body><main id="main"></main>
<script>
const main = document.getElementById('main'), waiting = {}, WHERE = __WHERE__;
let count = 0, theme = '';

// ---- the messages of MCP Apps: JSON-RPC 2.0 to and from the window around this frame
const post = (message) => window.parent.postMessage(Object.assign({jsonrpc: '2.0'}, message), '*');
const ask = (method, params) => new Promise((done, failed) => { waiting[++count] = [done, failed]; post({id: count, method: method, params: params}); });
const fit = () => post({method: 'ui/notifications/size-changed', params: {height: Math.ceil(document.documentElement.getBoundingClientRect().height)}});

window.addEventListener('message', (event) => {
  const m = event.data;
  if (event.source !== window.parent || !m || m.jsonrpc !== '2.0') return;
  if (m.method === undefined) {                              // the answer to something asked
    const asked = waiting[m.id];
    delete waiting[m.id];
    if (asked) asked['error' in m ? 1 : 0]('error' in m ? m.error : m.result);
  } else if (m.method === 'ui/notifications/tool-result') show(m.params || {});
  else if (m.method === 'ui/notifications/host-context-changed') look(m.params);
  else if (m.id !== undefined) post({id: m.id, result: {}});  // asked by the app (is the page there, may it be closed): yes
});

// ---- what is drawn
const el = (tag, name, text) => { const e = document.createElement(tag); if (name) e.className = name; if (text) e.textContent = text; return e; };

function look(context) {                                     // light or dark as the app is, which need not be as the system is
  if (context && context.theme) theme = context.theme;
  if (theme) for (const card of document.querySelectorAll('.mgt-card')) card.dataset.theme = theme;
}

function draw(headline, text, label, more) {                 // a card in the look of the result card; every text is written as text
  const card = el('div', 'mgt-card'), head = el('div', 'mgt-head'), inner = el('div'), status = el('div', 'mgt-status'), foot = el('div', 'mgt-foot');
  card.setAttribute('role', 'group');
  card.setAttribute('aria-label', headline);
  status.append(el('span', '', headline));
  inner.append(el('div', 'mgt-case', label), status, el('div', 'mgt-why', text));
  head.append(inner);
  foot.append(el('p', '', 'Research software. Not a medical device, and not for a diagnosis.'));
  card.append(head);
  if (more) card.append(more);
  card.append(foot);
  main.replaceChildren(card);
  look();
  fit();
}

function take(s, here, note) {                               // after new_case: the button that takes the image
  const more = el('div', 'mgt-finding'), file = el('input'), button = el('button', 'mgt-button', here ? 'Choose another image' : 'Choose the image');
  const said = el('div', 'mgt-note mgt-said', note);
  file.type = 'file'; file.accept = 'image/*'; file.hidden = true; button.type = 'button';
  said.setAttribute('role', 'status');
  button.onclick = () => file.click();
  file.onchange = async () => {
    if (!file.files.length) return;
    said.textContent = 'Sending the image ...';
    try {
      if (file.files[0].size > __MAX_BYTES__) throw '__TOO_LARGE__';
      const answer = await fetch(s.page_for_the_image, {method: 'PUT', body: file.files[0]});
      if (!answer.ok) throw answer.status < 500 && /^text\\/plain/.test(answer.headers.get('Content-Type')) ? await answer.text() : '';
    } catch (why) {
      said.textContent = typeof why === 'string' && why || 'The image could not be sent from here. Open ' + s.page_for_the_image + ' and put it there.';
      file.value = '';                                       // or the same image, chosen again, would be no change and would not be sent
      return fit();
    }
    take(s, true, 'Telling Claude ...');
    let told = false;
    try {
      told = !(await ask('ui/message', {role: 'user', content: [{type: 'text', text: 'The image of case ' + s.case_id + ' is there.'}]})).isError;
    } catch (error) {}
    take(s, true, told ? '' : 'Tell Claude that the image is there.');
  };
  more.append(file, button, said);
  draw(here ? 'The image is here' : 'Put the image here', here ? 'Claude goes on when it is told so.' : WHERE, 'Case ' + s.case_id, more);
}

function show(result) {                                      // what a tool answered, handed on by the app
  let s = result.structuredContent;
  if (!s) { try { s = JSON.parse(result.content[0].text); } catch (error) { return; } }
  const card = (result._meta || {})['__CARD__'];
  if (s.page_of_the_result && card) { main.innerHTML = card; look(); fit(); }     // drawn by the server of the tools, every name in it written as text
  else if (s.page_of_the_result) draw(s.outcome, s.why ? s.why[0].toUpperCase() + s.why.slice(1) + '.' : '', 'Case ' + s.case_id);
  else if (s.page_for_the_image) take(s, false, '');
  else if (s.error) draw('Sent back', s.error, '');
}

if (window.ResizeObserver) new ResizeObserver(fit).observe(document.documentElement);
ask('ui/initialize', {appInfo: {name: 'medgemma-tools', version: '__VERSION__'}, appCapabilities: {}, protocolVersion: '2026-01-26'}).then((host) => {
  look(host.hostContext);
  post({method: 'ui/notifications/initialized', params: {}});
});
</script></body></html>"""


def view(where, version=''):
    """the page as HTML. where: the sentence under 'Put the image here', which says where the image goes"""
    in_script = json.dumps(where).replace('<', '\\u003c')                        # a text inside a script must not end the script, or begin a comment in it
    return (VIEW.replace('__STYLE__', STYLE + PAGE_STYLE).replace('__WHERE__', in_script).replace('__CARD__', CARD)
            .replace('__VERSION__', version).replace('__MAX_BYTES__', str(MAX_BYTES)).replace('__TOO_LARGE__', TOO_LARGE))


def resource_meta(public_url):
    """what the app is asked to allow the page: to send to this server, and nothing else"""
    scheme, _, rest = public_url.partition('://')
    return {'ui': {'csp': {'connectDomains': ['%s://%s' % (scheme, rest.split('/')[0])]}, 'prefersBorder': False}}
