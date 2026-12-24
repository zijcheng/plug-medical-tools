"""The pages a phone is shown: where an image is put, what a case is waiting for, the result card. And the uploads they
send. Shared by the MCP server (mcp_server.py) and the page for a phone (phone.py).

Like the card, a page needs nothing but the standard library and loads nothing from anywhere: no fonts, scripts or
pictures of another address. It is not kept by a browser or a proxy, and it follows the system's light or dark.
"""
import html
import io
import re
import warnings

from .display import STYLE, thumbnail
from .tool import upright

MAX_BYTES = 20 << 20                                 # an upload larger than this is refused
TOO_LARGE = 'The image is larger than %d MB.' % (MAX_BYTES >> 20)
FORMATS = ('JPEG', 'PNG', 'WEBP', 'TIFF', 'BMP')     # Pillow knows many more, and for some of them it starts other programs on what a stranger sent
FILES = ('.jpg', '.jpeg', '.png', '.webp', '.tif', '.tiff', '.bmp')

PAGE_STYLE = """
html { color-scheme: light dark; }
body { margin: 0; padding: 1rem; }
main { max-width: 27.5rem; margin: 0 auto; }
.mgt-card { width: 100%; }
.mgt-card .mgt-button { display: block; width: 100%; padding: 0.75rem 1rem; border: 0; border-radius: 10px; background: var(--mgt-label);
  color: var(--mgt-bg); font: inherit; font-weight: 600; cursor: pointer; }
.mgt-card .mgt-button:focus-visible { outline: 3px solid var(--mgt-accent); outline-offset: 2px; }
.mgt-card .mgt-said { margin-top: 0.5rem; min-height: 1.125rem; }
.mgt-tries { display: flex; gap: 0.75rem; margin-top: 0.5rem; }
.mgt-tries button { flex: 1; min-width: 0; padding: 0.5rem 0.25rem; border: 1px solid var(--mgt-separator); border-radius: 10px; background: none;
  color: var(--mgt-label); font: inherit; font-size: 0.8125rem; line-height: 1.125rem; cursor: pointer; }
.mgt-tries button:focus-visible { outline: 3px solid var(--mgt-accent); outline-offset: 2px; }
.mgt-tries img { display: block; width: 4rem; height: 4rem; margin: 0 auto 0.375rem; border-radius: 6px; object-fit: cover; image-rendering: pixelated; }
.mgt-press { padding: 0; border: 0; background: none; color: LinkText; font: inherit; text-decoration: underline; cursor: pointer; }
.mgt-next { display: block; padding: 0.75rem; text-align: center; color: LinkText; font: 1.0625rem/1.375rem -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif; }
"""
# notranslate: a browser that translates a page sends its text to its maker, and here that is a report on a patient
PAGE = ('<!doctype html><html lang="en" translate="no"><head><meta charset="utf-8"><meta name="google" content="notranslate">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">%s'
        '<title>%s</title><style>%s</style></head><body><main>%s</main></body></html>')

# The button that sends an image to the address of the page it stands on. The answer names the page to go to (Location), or this one is drawn anew.
PICK = """<div class="mgt-finding"><input type="file" accept="image/*" id="file" hidden>
<button type="button" class="mgt-button" id="pick">%s</button><div class="mgt-note mgt-said" id="said" role="status" aria-live="polite"></div></div>
<script>
const file = document.getElementById('file'), said = document.getElementById('said');
document.getElementById('pick').onclick = () => file.click();
file.onchange = async () => {
  if (!file.files.length) return;
  said.textContent = 'Sending the image ...';
  try {
    if (file.files[0].size > MAX_BYTES) throw 'TOO_LARGE';
    const answer = await fetch(location.href, {method: 'PUT', body: file.files[0]});
    // a tunnel answers for a page that is gone, and what it says is a page of its own
    if (!answer.ok) throw answer.status < 500 && /^text\\/plain/.test(answer.headers.get('Content-Type')) ? await answer.text() : '';
    if (answer.headers.get('Location')) location.assign(answer.headers.get('Location'));
    else location.reload();
  } catch (why) { said.textContent = typeof why === 'string' && why || 'The image could not be sent. Try again.'; }
  file.value = '';                                   // or the same image, chosen again, would be no change and would not be sent
};
document.ondragover = drag => drag.preventDefault();  // on a laptop the image can also be dropped on the page
document.ondrop = drag => { drag.preventDefault(); file.files = drag.dataTransfer.files; file.onchange(); };
</script>""".replace('MAX_BYTES', str(MAX_BYTES)).replace('TOO_LARGE', TOO_LARGE)

# Pictures to try. A button asks the server to read a picture it has; nothing is sent but the press
TRY = '<div class="mgt-finding"><div class="mgt-note">No image at hand? Try one of these:</div><div class="mgt-tries">%s</div></div>'

# What a button with data-go does: the server does what stands there, and says where to go or what to say. It stands behind PICK.
# 202: an update has begun, which ends this server and starts the next one at the same address. The page waits for that one and is
# drawn anew, or it would go on showing the version before. So is a page left open since an earlier update.
PRESS = """<script>
const version = text => (/Version \\w+ of [\\d-]+/.exec(text) || ['a version without a number'])[0], mine = version(document.body.textContent);
const drawn = async () => { const page = await fetch(location.href); if (!page.ok) throw ''; return page.text(); };
const anew = was => { sessionStorage.setItem('before', was); location.reload(); };
const before = sessionStorage.getItem('before');
sessionStorage.removeItem('before');
if (before) said.textContent = before === mine ? 'The update did not go through. The foot of this page says why.' : 'Updated. This is now ' + mine.replace('V', 'v') + '.';
async function follow(button) {
  const all = document.querySelectorAll('button'), name = button.textContent, began = Date.now(), first = await drawn().catch(() => '');
  for (const one of all) one.disabled = true;        // an image sent now would be lost
  button.textContent = 'Updating ...';
  for (let late = false; ; ) {
    await new Promise(go => setTimeout(go, 2000));
    try {
      const now = await drawn();
      if (first ? now !== first : version(now) !== mine) return anew(first ? version(first) : mine);        // the same version with another foot: it says what went wrong
    } catch (between_the_two) {}
    if (late || Date.now() - began < 180000) continue;
    late = true;
    for (const one of all) one.disabled = false;
    button.textContent = name;
    said.textContent = 'The update is taking longer than usual. This page keeps waiting for it. If nothing comes, click the icon of the app.';
  }
}
for (const button of document.querySelectorAll('[data-go]')) button.onclick = async () => {
  said.textContent = 'One moment ...';
  try {
    const answer = await fetch(button.dataset.go, {method: 'PUT'}), there = answer.headers.get('Location');
    if (there) return location.assign(there);
    said.textContent = await answer.text();
    if (answer.status === 202) follow(button);
    else if (/\\/update$/.test(button.dataset.go)) {
      const now = await drawn().catch(() => '');
      if (now && version(now) !== mine) anew(mine);
    }
  } catch (no_connection) { said.textContent = 'There is no answer. Is the program still running?'; }
};
</script>"""

# The page of a case that is being read asks for itself again. By the tag alone a browser would stay on the error page of a tunnel that was away for a moment.
AGAIN = """<noscript><meta http-equiv="refresh" content="SECONDS"></noscript><script>
(async function again() {
  await new Promise(go => setTimeout(go, SECONDS * 1000));
  try {
    if ((await fetch(location.href)).status < 500) return location.reload();
  } catch (no_connection) {}
  document.querySelector('.mgt-why').textContent = 'There is no answer at the moment. This page keeps asking.';
  again();
})();
</script>"""

# Nothing but the page itself: no script, style, picture or request to anywhere else. A page is not kept by a browser or a proxy.
HEADERS = {'Cache-Control': 'no-store', 'Referrer-Policy': 'no-referrer', 'X-Content-Type-Options': 'nosniff', 'X-Frame-Options': 'DENY',
           'Content-Security-Policy': "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; connect-src 'self'"}


def open_image(data):
    """the bytes of an upload as a PIL image, turned the way its camera held it; ValueError if they are no image"""
    from PIL import Image
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)       # a small file that unfolds to an enormous picture
            image = Image.open(io.BytesIO(data), formats=FORMATS)
            image.load()
            # A phone stores a photograph as the sensor lay and notes how it was held. The tool reads the picture as the user saw it.
            return upright(image)
    except Exception:
        raise ValueError('This is no image the server can open. PNG and JPEG are safe choices.') from None


def check_key(key, least=16):
    if not re.fullmatch(r'[A-Za-z0-9_-]{%d,}' % least, key or ''):
        raise ValueError('the key is part of an address and its only lock: %d or more of the characters A-Z a-z 0-9 _ -' % least)
    return key


def page(title, body, refresh=None):
    """a whole page around a body. refresh: seconds after which the browser asks for the page again (a case that is being read)"""
    return PAGE % (AGAIN.replace('SECONDS', str(refresh)) if refresh else '', html.escape(title), STYLE + PAGE_STYLE, body)


def offered(examples):
    """HTML for `more` of a notice, under PICK: [(name, small copy, the address of its button)] as pictures to press; '' without any"""
    e = html.escape
    return TRY % ''.join('<button type="button" data-go="%s"><img src="%s" alt="">%s</button>' % (e(go, quote=True), e(thumb, quote=True), e(name))
                         for name, thumb, go in examples) if examples else ''


def notice(headline, text, case='', thumb=None, more='', foot=()):
    """A card that says where a case stands, in the look of the result card. headline, text and case are written as text;
    thumb: the small copy of the image, or None; more: HTML to follow, e.g. PICK % 'Choose the image'; foot: lines of HTML at its end."""
    e = html.escape
    return ('<div class="mgt-card" role="group" aria-label="%s"><div class="mgt-head">%s<div><div class="mgt-case">%s</div>'
            '<div class="mgt-status"><span>%s</span></div><div class="mgt-why">%s</div></div></div>%s'
            '<div class="mgt-foot">%s<p>Research software. Not a medical device, and not for a diagnosis.</p></div></div>') % (
        e(headline, quote=True), thumbnail(thumb) if thumb is not None else '', e(case), e(headline), e(text), more, ''.join('<p>%s</p>' % line for line in foot))
