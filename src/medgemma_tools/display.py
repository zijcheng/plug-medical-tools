"""A result as a card: the case, what each tool measured with its uncertainty, and the decision.

    from medgemma_tools import show
    show(agent.run(image), image=image)        in a notebook: draws the card; in a terminal: prints it as text

    result_card(result)                        the card as HTML, to put on a page of your own
    result_text(result)                        the same in plain text
    conversation_card(conversation(result))    how the result came about, step by step: what the model wrote, and what it was answered

Of an agent that writes reports (report.py) the card shows the report first, then what each tool measured. Where a tool marked
lesions (segment.py) the card shows the image with the marks, and under it what was marked: how many of each kind, and how certain.

The card needs nothing but the standard library: no fonts, scripts or images are loaded from anywhere. It follows the
system's light or dark appearance (theme='light' or 'dark' fixes one, for a page that does not follow the system), keeps
every text at a contrast of 4.5 to 1 or more, and says in words whatever it shows in colour.
"""
import base64
import html
import io
import json
import sys

from . import report as R

# One set of colours per appearance. Text colours are held to 4.5:1 on the card (tests/test_display.py computes it).
THEMES = {
    'light': {'bg': '#ffffff', 'label': '#000000', 'label2': 'rgba(60, 60, 67, 0.73)', 'separator': 'rgba(60, 60, 67, 0.29)',
              'track': 'rgba(120, 120, 128, 0.16)', 'zone': 'rgba(120, 120, 128, 0.36)', 'accent': '#007aff',
              'go': '#248a3d', 'stop': '#c93400'},
    'dark': {'bg': '#1c1c1e', 'label': '#ffffff', 'label2': 'rgba(235, 235, 245, 0.6)', 'separator': 'rgba(84, 84, 88, 0.6)',
             'track': 'rgba(120, 120, 128, 0.32)', 'zone': 'rgba(120, 120, 128, 0.6)', 'accent': '#0a84ff',
             'go': '#30d158', 'stop': '#ff9f0a'},
}
FONT = '-apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'

WORDS = {'present': 'Present', 'absent': 'Absent', 'refer': 'A doctor reads', None: 'No limits'}


def variables(theme):
    return ' '.join('--mgt-%s: %s;' % (name, value) for name, value in THEMES[theme].items())


STYLE = """
.mgt-card { %(light)s
  box-sizing: border-box; max-width: 27.5rem; margin: 0.5rem 0; padding: 1rem; border-radius: 14px;
  border: 1px solid var(--mgt-separator); background: var(--mgt-bg); color: var(--mgt-label);
  font-family: %(font)s; font-size: 1.0625rem; line-height: 1.375rem; font-variant-numeric: tabular-nums; text-align: left; }
@media (prefers-color-scheme: dark) { .mgt-card:not([data-theme="light"]) { %(dark)s } }
.mgt-card[data-theme="dark"] { %(dark)s }
.mgt-card * { box-sizing: border-box; margin: 0; padding: 0; }
.mgt-head { display: flex; gap: 0.75rem; align-items: center; }
.mgt-thumb { width: 3.5rem; height: 3.5rem; border-radius: 10px; object-fit: cover; flex: none; border: 1px solid var(--mgt-separator); }
.mgt-case { font-size: 0.8125rem; line-height: 1.125rem; color: var(--mgt-label2); }
.mgt-status { display: flex; gap: 0.5rem; align-items: center; font-size: 1.25rem; line-height: 1.5625rem; font-weight: 600; }
.mgt-status svg { width: 1.25rem; height: 1.25rem; flex: none; }
.mgt-go { color: var(--mgt-go); } .mgt-stop { color: var(--mgt-stop); }
.mgt-status span { color: var(--mgt-label); }
.mgt-why { font-size: 0.8125rem; line-height: 1.125rem; color: var(--mgt-label2); }
.mgt-finding { margin-top: 0.75rem; padding-top: 0.75rem; border-top: 1px solid var(--mgt-separator); }
.mgt-row { display: flex; justify-content: space-between; align-items: baseline; gap: 0.75rem; }
.mgt-name { font-weight: 600; overflow-wrap: anywhere; }
.mgt-verdict { font-size: 0.9375rem; line-height: 1.25rem; color: var(--mgt-label2); white-space: nowrap; }
.mgt-p { font-size: 1.375rem; line-height: 1.75rem; font-weight: 600; }
.mgt-note { font-size: 0.8125rem; line-height: 1.125rem; color: var(--mgt-label2); }
.mgt-track { position: relative; height: 6px; margin: 0.5rem 0 0.375rem; border-radius: 3px; background: var(--mgt-track); }
.mgt-zone, .mgt-band { position: absolute; top: 0; height: 6px; }
.mgt-zone { background: var(--mgt-zone); }
.mgt-zone:first-child { border-radius: 3px 0 0 3px; } .mgt-zone.mgt-right { border-radius: 0 3px 3px 0; }
.mgt-band { min-width: 2px; border-radius: 3px; background: var(--mgt-accent); }
.mgt-dot { position: absolute; top: -4px; width: 14px; height: 14px; margin-left: -7px; border-radius: 50%%;
  background: var(--mgt-accent); border: 2px solid var(--mgt-bg); }
.mgt-foot { margin-top: 0.75rem; padding-top: 0.75rem; border-top: 1px solid var(--mgt-separator);
  font-size: 0.8125rem; line-height: 1.125rem; color: var(--mgt-label2); }
.mgt-foot p + p { margin-top: 0.375rem; }
.mgt-report p { margin-top: 0.125rem; overflow-wrap: anywhere; }
.mgt-report .mgt-name { margin-top: 0.625rem; font-size: 0.9375rem; line-height: 1.25rem; }
.mgt-report .mgt-note { margin-top: 0.25rem; }
.mgt-picture { display: block; width: 100%%; height: auto; margin: 0.5rem 0; border-radius: 10px; border: 1px solid var(--mgt-separator); }
.mgt-key { display: flex; flex-wrap: wrap; gap: 0 0.5rem; align-items: baseline; margin-top: 0.25rem; }
.mgt-swatch { flex: none; align-self: center; width: 0.75rem; height: 0.75rem; border-radius: 50%%; border: 1px solid var(--mgt-label2); }
.mgt-key .mgt-name { font-size: 0.9375rem; line-height: 1.25rem; overflow-wrap: break-word; }
.mgt-key .mgt-note { margin-left: auto; text-align: right; }
.mgt-marks .mgt-note { margin-top: 0.375rem; }
.mgt-marks table { width: 100%%; margin-top: 0.375rem; border-collapse: collapse; font-size: 0.8125rem; line-height: 1.125rem; }
.mgt-marks th, .mgt-marks td { padding: 0.125rem 0.5rem 0.125rem 0; text-align: left; font-weight: 400; vertical-align: top; }
.mgt-marks th { color: var(--mgt-label2); }
.mgt-marks summary { margin-top: 0.375rem; font-size: 0.8125rem; line-height: 1.125rem; color: var(--mgt-label2); cursor: pointer; }
.mgt-marks summary:focus-visible { outline: 3px solid var(--mgt-accent); outline-offset: 2px; }
@media (prefers-contrast: more) { .mgt-card { --mgt-label2: var(--mgt-label); --mgt-separator: var(--mgt-label); } }
""" % {'light': variables('light'), 'dark': variables('dark'), 'font': FONT}

ICONS = {       # drawn here, not taken from an icon set: a tick in a circle, an arrow in a circle
    'report': '<svg class="mgt-go" viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="10" fill="currentColor"/>'
              '<path d="M5.6 10.4l3 3 5.8-6.4" fill="none" stroke="var(--mgt-bg)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    'refer': '<svg class="mgt-stop" viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="10" fill="currentColor"/>'
             '<path d="M5.5 10h8.4M10.6 6.4l3.6 3.6-3.6 3.6" fill="none" stroke="var(--mgt-bg)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
}


def headline(result):
    if result['action'] != 'report':
        return 'Referred to a doctor'
    present = result.get('findings_present') or []
    return 'Reported: %s' % ', '.join(present) if present else 'Reported: nothing found'


def sentence(text):
    text = str(text).strip()
    return text[:1].upper() + text[1:] + ('' if text.endswith(('.', '!', '?')) else '.') if text else ''


def limits_note(f):
    """the limits of a finding in words, or what stands in their place"""
    if 'decided' in f:
        return 'No limit is used: the language model decides.'
    if not f.get('limits'):
        return 'No limits: nothing checks the model on this finding.'
    t_out, t_in = f['limits']
    what = 'interval' if f.get('by') == 'interval' else 'probability'
    parts = ['absent if the %s stays at or below %.3f' % (what, t_out) if t_out is not None else 'never absent without a doctor',
             'present at or above %.3f' % t_in if t_in is not None else 'never present without a doctor']
    return sentence('%s: %s, %s' % ('Validated limits' if f.get('validated') else 'Limits set by hand, not validated', parts[0], parts[1]))


def measured(f):
    if f.get('interval'):
        return '%s%d %% interval %.3f to %.3f' % ('' if f.get('variance') is None else 'Variance %s, ' % R.number(f['variance']), f.get('level') or 95, *f['interval'])
    return 'One pass: no interval'


# The guard's reason in the words of the page, for whoever does not know the package
REASONS = {'outside the validated limits': 'The classifier is not certain enough: its interval does not stay within the validated limits.',
           'outside the limits': 'The classifier is not certain enough: its interval does not stay within the limits.',
           'the model refers': '%s does not find the reading certain enough.', 'no valid decision from the model': '%s gave no valid decision.',
           R.OWN_WORD: '%s decided this by itself. No limit has checked it.',
           'model and tool disagree': '%s and the classifier do not agree.',
           'model and validated rule agree': '%s and the classifier agree, and the classifier is certain enough.'}


def reason(result):
    """why it was decided so; for a result with a report in plain words"""
    why = result.get('why', '')
    if not result.get('report'):
        return sentence(why)
    who = result.get('called', 'The model')
    if why == 'model and validated rule agree' and result['findings_present'] and result['seen'] == []:      # `together` in report.py says so too
        return 'The classifier is certain enough. %s saw no sign of it in the image, and goes by the classifier.' % who
    plain = REASONS.get(why)
    return (plain % who if '%s' in plain else plain) if plain else sentence(why.replace('the model saw', who + ' saw').replace('the tool says', 'the classifier says'))


def headings(result):
    """the parts of a report and what stands above each"""
    return (('findings', 'What %s sees in the image' % result.get('called', 'the model').replace('The ', 'the ', 1)), ('measured', 'What the classifier measured'),
            ('assessment', 'Both together'), ('next_step', 'Next step'))


def report_part(result):
    """the report of a result in HTML; '' where there is none. A part the program had to write says so, and why"""
    if not result.get('report'):
        return ''
    e, who, out = html.escape, result.get('called', 'The model'), []
    for part, heading in headings(result):
        one = result['report'][part]
        out.append('<div class="mgt-name">%s</div><p>%s</p>' % (e(heading), e(one['text'])))
        if one['faults']:
            out.append('<div class="mgt-note">Written by the program. %s left this part out or it did not pass the check: %s.</div>' % (e(who), e('; '.join(one['faults']))))
    out.append('<div class="mgt-note">%s is a language model. It can overlook a lesion, or see one that is not there. No doctor has checked this report.</div>' % e(who))
    return '<div class="mgt-finding mgt-report"><div class="mgt-status"><span>Report</span></div>%s</div>' % ''.join(out)


# ------------------------------------------------------------------------------------- what a tool marked
SHOWN = 40                                           # marks the card lists one by one, the largest of each kind first


def by_kind(marks):
    """the marks of one tool by kind, in the tool's order: [(kind, its marks)]"""
    kinds = list(dict.fromkeys(m['kind'] for m in marks))
    return [(kind, [m for m in marks if m['kind'] == kind]) for kind in kinds]


def counted(marks):
    """'12 marks, 9 certain' of the marks of one kind; without limits nothing says which are certain"""
    said = '%d mark%s' % (len(marks), '' if len(marks) == 1 else 's')
    return said if all(m.get('certain') is None for m in marks) else '%s, %d certain' % (said, sum(bool(m.get('certain')) for m in marks))


def marked_text(result):
    """what the marking tools marked, one line per tool; [] where there is none"""
    return ['%s marked: %s' % (name, '; '.join('%s: %s' % (kind, counted(mine)) for kind, mine in by_kind(marks)) or 'nothing')
            for name, marks in (result.get('marks') or {}).items()]


def picture_data(image, side=880):
    """the picture with the marks as an address that holds it: twice the width of the card, for a screen that shows two pixels in one"""
    copy = image.convert('RGB')
    copy.thumbnail((side, side))
    buffer = io.BytesIO()
    copy.save(buffer, 'JPEG', quality=88)
    return 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')


def marks_part(result):
    """What the marking tools marked, in HTML; '' where there is none. The picture with the marks, then every kind with the colour of
    its line and how many marks it has, then (folded) every mark with its place, probability and interval."""
    e, out = html.escape, []
    for name, marks in (result.get('marks') or {}).items():
        answer, picture = (result.get('tool_answers') or {}).get(name) or {}, (result.get('pictures') or {}).get(name)
        colours = {one['kind']: one.get('colour_in_the_picture') for one in answer.get('marked') or []}     # by name; a mark holds the colour itself
        bayesian, limits = any(m.get('interval') for m in marks), any(m.get('certain') is not None for m in marks)
        level = next((k.split('_')[1] for one in answer.get('marked') or [] for m in one.get('largest') or [] for k in m if k.startswith('interval_')), None)
        said = ['<div class="mgt-row"><div class="mgt-name">Where the segmentation network marked lesions</div><div class="mgt-verdict">%s</div></div>'
                % e('%d mark%s' % (len(marks), '' if len(marks) == 1 else 's') if marks else 'Nothing marked')]
        if picture is not None:
            said.append('<img class="mgt-picture" alt="%s" src="%s">' % (e('The image with a line round every marked place: ' + (
                '; '.join('%s, %s' % (kind, counted(mine)) for kind, mine in by_kind(marks)) or 'nothing was marked'), quote=True), picture_data(picture)))
        for kind, mine in by_kind(marks):
            rgb = mine[0].get('rgb')
            said.append('<div class="mgt-key">%s<div class="mgt-name">%s</div><div class="mgt-note">%s%s</div></div>' % (
                '<span class="mgt-swatch" style="background: rgb(%d, %d, %d)"></span>' % tuple(rgb) if rgb else '',
                e(R.capital(kind)), e(counted(mine)), ' &middot; %s line' % e(colours[kind]) if colours.get(kind) else ''))
        nothing = answer.get('nothing_marked') or []
        note = ['Not marked: %s.' % R.listed(nothing)] if nothing and marks else []
        note += ['A broken line: the network is not certain of that mark.'] if limits and any(m.get('certain') is False for m in marks) else []
        note += ['A mark shows where to look. It is no diagnosis: the network overlooks lesions and marks things that are none.']
        note += [] if bayesian or not marks else ['One pass: no interval.']
        said.append('<div class="mgt-note">%s</div>' % e(' '.join(note)))
        if marks:
            rows = ''.join('<tr><td>%s</td><td>%s</td><td>%.3f</td><td>%s</td><td>%s</td></tr>' % (
                e(m['kind']), e(m['place']), m['probability'], '%.3f to %.3f' % tuple(m['interval']) if m.get('interval') else 'one pass',
                {True: 'certain', False: 'possible', None: 'no limits'}[m.get('certain')]) for m in marks[:SHOWN])
            more = '<div class="mgt-note">And %d more.</div>' % (len(marks) - SHOWN) if len(marks) > SHOWN else ''
            said.append('<details><summary>Every mark</summary><table><tr><th>Lesion</th><th>Place</th><th>Probability</th><th>%s</th><th></th></tr>%s</table>%s</details>'
                        % (e('%s %% interval' % level if level else 'Interval'), rows, more))
        out.append('<div class="mgt-finding mgt-marks">%s</div>' % ''.join(said))
    return ''.join(out)


def result_text(result):
    """the card in plain text, for a terminal"""
    lines = ['Case %s: %s' % (result.get('case_id', ''), headline(result)), '  %s' % reason(result)]
    lines += ['  %s: %s' % (heading, result['report'][part]['text']) for part, heading in headings(result)] if result.get('report') else []
    lines += ['  %s' % line for line in marked_text(result)]
    for f in result['findings']:
        lines.append('  %s: %s. Probability %.3f, %s.' % (f['finding'], WORDS.get(f.get('decided', f.get('verdict')), 'No limits'), f['probability'],
                                                      measured(f)[0].lower() + measured(f)[1:]))
        lines.append('    %s' % limits_note(f))
    if result.get('model') and result['model'].get('reason') and not result.get('report'):
        lines.append('  The model: %s' % result['model']['reason'])
    return '\n'.join(lines)


def percent(value):
    return '%.1f%%' % (100 * min(1.0, max(0.0, float(value))))


def track(f):
    """the scale from 0 to 1: where the rule decides by itself (the two darker ends), the interval (the band), the probability (the dot)"""
    parts = []
    if f.get('limits'):
        t_out, t_in = f['limits']
        if t_out is not None:
            parts.append('<div class="mgt-zone" style="left: 0; width: %s"></div>' % percent(t_out))
        if t_in is not None:
            parts.append('<div class="mgt-zone mgt-right" style="left: %s; right: 0"></div>' % percent(t_in))
    if f.get('interval'):
        low, high = f['interval']
        parts.append('<div class="mgt-band" style="left: %s; width: %s"></div>' % (percent(low), percent(max(0.0, high - low))))
    parts.append('<div class="mgt-dot" style="left: %s"></div>' % percent(f['probability']))
    said = 'Probability %.3f, %s. %s' % (f['probability'], measured(f)[0].lower() + measured(f)[1:], limits_note(f))
    return '<div class="mgt-track" role="img" aria-label="%s">%s</div>' % (html.escape(said, quote=True), ''.join(parts))


def for_the_eye(image):
    """A PIL image as a copy with 8 bits a colour, to be looked at. One with 16 bits a pixel is shown from its darkest to its
    brightest point (`convert` alone would make it all white): what a tool reads is the image itself."""
    if image.mode[0] in 'IF':
        import numpy as np
        from PIL import Image
        x = np.nan_to_num(np.asarray(image, dtype=np.float64))
        image = Image.fromarray(((x - x.min()) / (np.ptp(x) or 1) * 255).astype(np.uint8))
    return image.convert('RGB')


def small_copy(image, side=112):
    """A PIL image for the eye alone (for_the_eye), at most `side` pixels a side."""
    copy = for_the_eye(image)
    copy.thumbnail((side, side))
    return copy


def as_data(image, size=112):
    """a small copy of an image as an address that holds the picture itself: nothing is uploaded or linked"""
    from .agent import as_image
    buffer = io.BytesIO()
    small_copy(as_image(image), size).save(buffer, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')


def thumbnail(image, size=112):
    """a small copy of the case's image, written into the card itself"""
    return '<img class="mgt-thumb" alt="The image of the case" src="%s">' % as_data(image, size)


def result_card(result, image=None, title=None, theme='auto'):
    """The result of Agent.run as a card in HTML (a text; put it on a page, or let `show` draw it in a notebook).

    image    the case's image, for a small copy beside the decision (a path, a PIL image, an array of 8-bit pixels)
    title    what stands above the decision; default 'Case <id>'
    theme    'auto': light or dark as the system is; 'light' or 'dark': that one"""
    if theme not in ('auto', 'light', 'dark'):
        raise ValueError("theme: 'auto', 'light' or 'dark', got %r" % (theme,))
    e, action = html.escape, 'report' if result['action'] == 'report' else 'refer'
    head = '<div class="mgt-head">%s<div><div class="mgt-case">%s</div><div class="mgt-status">%s<span>%s</span></div><div class="mgt-why">%s</div></div></div>' % (
        thumbnail(image) if image is not None else '', e(title or 'Case %s' % result.get('case_id', '')), ICONS[action], e(headline(result)),
        e(reason(result)))
    findings = []
    for f in result['findings']:
        findings.append(
            '<div class="mgt-finding"><div class="mgt-row"><div class="mgt-name">%s</div><div class="mgt-verdict">%s</div></div>'
            '<div class="mgt-row"><div class="mgt-p">%.3f</div><div class="mgt-note">%s</div></div>%s<div class="mgt-note">%s</div></div>' % (
                e(f['finding']), e(WORDS.get(f.get('decided', f.get('verdict')), 'No limits')), f['probability'], e(measured(f)), track(f), e(limits_note(f))))
    foot = []
    if result.get('model') and result['model'].get('reason') and not result.get('report'):       # a report says it at length
        foot.append('<p>The model: %s</p>' % e(result['model']['reason']))
    foot.append('<p>Research software. Not a medical device, and not for a diagnosis.</p>')
    label = '%s. %s' % (title or 'Case %s' % result.get('case_id', ''), headline(result))
    return '<style>%s</style><div class="mgt-card" role="group" aria-label="%s"%s>%s%s<div class="mgt-foot">%s</div></div>' % (
        STYLE, e(label, quote=True), '' if theme == 'auto' else ' data-theme="%s"' % theme, head, report_part(result) + marks_part(result) + ''.join(findings), ''.join(foot))



# ------------------------------------------------------------------------------------- what was said
TALK_STYLE = """
.mgt-card .mgt-turn { margin-top: 0.75rem; padding-top: 0.75rem; border-top: 1px solid var(--mgt-separator); }
.mgt-card .mgt-part { margin-top: 0.5rem; font-size: 0.8125rem; line-height: 1.125rem; color: var(--mgt-label2); }
.mgt-card .mgt-words { margin-top: 0.125rem; font-size: 0.9375rem; line-height: 1.25rem; white-space: pre-wrap; overflow-wrap: anywhere; }
.mgt-card .mgt-code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.8125rem; line-height: 1.125rem; }
.mgt-card details { margin-top: 0.5rem; }
.mgt-card summary { font-size: 0.8125rem; line-height: 1.125rem; color: var(--mgt-label2); cursor: pointer; }
.mgt-card summary:focus-visible { outline: 3px solid var(--mgt-accent); outline-offset: 2px; }
"""
IMAGE_SHOWN = '[the image of the case]'


def conversation(result):
    """The conversation of a case as text, in order. result: of Agent.run, with its 'messages' and 'raw'. One dict per step:
        {'who': 'instructions', 'text'}                     what the model was told before the case
        {'who': 'agent', 'text'}                            what it was asked
        {'who': 'model', 'turn', 'does', 'reasoning', 'text', 'calls': [{'name', 'arguments'}], 'raw'}       one turn of the model
        {'who': 'tool', 'name', 'answer'}                   what a tool answered it
    'does' says what the turn is for: 'look' (before any tool has spoken, or any but those that mark lesions: the step then has
    'marked': True), 'mark' (it calls a tool that marks lesions), 'ask' (it calls another tool), 'decide', 'report', or 'write'.
    'raw' is the turn word for word, as the model wrote it. 'reasoning' is as it was handed back to the model: empty for
    an agent with hand_back_reasoning=False (it stands in 'raw' all the same).
    The image is not in it: where the model was shown it, the text says so and no more."""
    steps, raw, turn, asked, marked, had_classifier = [], list(result.get('raw') or []), 0, None, False, False
    marking = {m['name'] for m in result['messages'] if m['role'] == 'tool' and 'marked' in json.loads(m['content'])}
    for m in result['messages']:
        if m['role'] == 'assistant':
            turn += 1
            calls = [dict(name=c['function']['name'], arguments=c['function']['arguments']) for c in m.get('tool_calls') or []]
            does = 'decide' if any(c['name'] == 'submit_decision' for c in calls) else 'mark' if any(c['name'] in marking for c in calls) else 'ask' if calls else asked or 'write'
            extra = dict(marked=True) if does == 'look' and marked else {}
            if does == 'look' and had_classifier:
                extra['after_classifier'] = True
            steps.append(dict(who='model', turn=turn, does=does, reasoning=m.get('reasoning') or '', text=m.get('content') or '', calls=calls,
                              raw=raw[turn - 1] if turn <= len(raw) else '', **extra))
        elif m['role'] == 'tool':
            ans = json.loads(m['content'])
            if m['name'] != 'submit_decision' and m['name'] not in marking and not (isinstance(ans, dict) and 'error' in ans):
                had_classifier = True
            steps.append(dict(who='tool', name=m['name'], answer=json.loads(m['content'])))
        else:
            parts = [m['content']] if isinstance(m['content'], str) else [c['text'] if c['type'] == 'text' else IMAGE_SHOWN for c in m['content']]
            steps.append(dict(who='instructions' if m['role'] == 'system' else 'agent', text='\n'.join(parts)))
            again = parts[-1].startswith(R.LIST_NOW.split('\n')[0])              # asked for the list its look ended without: the same look goes on
            marked = marked if again else parts[-1].startswith(R.LOOK_MARKED.split('%')[0])
            # a request to look is known by its own words: with a marking tool the first request is to call that tool, and a model
            # that answers it in words has not looked yet
            asked = ('look' if marked or again or parts[-1].startswith(R.LOOK.split('%')[0]) else 'report' if parts[-1].startswith(R.REPORT.split('\n')[0]) else None)
    return steps


DOES = {'look': '%s looks at the image, before it knows any number', 'ask': '%s asks the classifier', 'decide': '%s weighs both and decides',
        'report': '%s writes the report', 'write': '%s writes', 'mark': '%s asks the segmentation network where to look',
        'look at the marks': '%s looks at the marked places, before the classifier has given a number',
        'look after classifier': '%s looks at the image', 'look at the marks after classifier': '%s looks at the marked places'}
STAGES = ('%s is looking at the image', 'The classifier is reading the image', '%s is weighing what it saw against the classifier', '%s is writing the report')
# ... of an agent with a tool that marks lesions
STAGES_MARKING = ('The segmentation network is marking where lesions may be', '%s is looking at the marked places', 'The classifier is reading the image',
                  '%s is weighing what it saw against the classifier', '%s is writing the report')
STAGES_TRIAGE = ('The classifier is reading the image', 'The segmentation network is marking suspicious regions',
                 '%s is looking at the marked places', '%s is weighing what it saw against the classifier', '%s is writing the report')
STAGES_TRIAGE_SKIP = ('The classifier is reading the image', '%s is looking at the image',
                      '%s is weighing what it saw against the classifier', '%s is writing the report')


def _triage_skipped(steps, marks, done):
    """True in triage-first mode once the classifier answered and the model chose to skip localization."""
    if marks or 'mark' in done or 'answer' not in done:
        return False
    answered_at = next((i for i, s in enumerate(steps) if s['who'] == 'tool' and s['name'] != 'submit_decision'
                        and isinstance(s['answer'], dict) and 'marked' not in s['answer'] and 'error' not in s['answer']), len(steps))
    after = steps[answered_at + 1:]
    return any(s.get('does') == 'write' or (s['who'] == 'agent' and R.LOOK.split('%')[0] in s['text']) for s in after)


def stage(steps, called='The model', marking=False):
    """Where an agent that writes reports is, from what was said so far: 'Step 2 of 4: ...'. marking: one of its tools marks lesions,
    which is one step more, the first"""
    marks = {s['name'] for s in steps if s['who'] == 'tool' and isinstance(s['answer'], dict) and 'marked' in s['answer']}
    done = {s.get('does') for s in steps} | {'answer' for s in steps if s['who'] == 'tool' and s['name'] != 'submit_decision' and s['name'] not in marks
                                             and not (isinstance(s['answer'], dict) and 'error' in s['answer'])}       # "call the other tool first" is no answer
    if steps and steps[-1]['who'] == 'agent' and steps[-1]['text'].startswith(R.LIST_NOW.split('\n')[0]):
        done.discard('look')                                                     # asked for the list its look ended without: it is still looking
    triage = marking and any(s.get('does') == 'ask' for s in steps) and (
        next((i for i, s in enumerate(steps) if s.get('does') == 'ask'), 999) < next((i for i, s in enumerate(steps) if s.get('does') in ('mark', 'look')), 999))
    if triage:
        if _triage_skipped(steps, marks, done):
            n = 3 if 'decide' in done else 2 if 'look' in done else 1
            return 'Step %d of %d: %s.' % (n + 1, len(STAGES_TRIAGE_SKIP), STAGES_TRIAGE_SKIP[n] % called if '%s' in STAGES_TRIAGE_SKIP[n] else STAGES_TRIAGE_SKIP[n])
        if 'answer' in done and not marks and 'mark' not in done and 'look' not in done and 'decide' not in done:
            return 'Step 2 of %d: %s is deciding whether to run lesion localization.' % (len(STAGES_TRIAGE), called)
        n = 4 if 'decide' in done else 3 if 'look' in done else 2 if marks else 1 if 'answer' in done else 0
        return 'Step %d of %d: %s.' % (n + 1, len(STAGES_TRIAGE), STAGES_TRIAGE[n] % called if '%s' in STAGES_TRIAGE[n] else STAGES_TRIAGE[n])
    n = 3 if 'decide' in done else 2 if 'answer' in done else 1 if 'look' in done else 0
    stages = STAGES_MARKING if marking else STAGES
    n = n + 1 if marking and (n or marks) else n
    return 'Step %d of %d: %s.' % (n + 1, len(stages), stages[n] % called if '%s' in stages[n] else stages[n])


def as_json(value):
    return json.dumps(value, indent=1, ensure_ascii=False, default=str)


def answered(answer):
    """the numbers of a tool's answer in a line for each finding, or for each kind of lesion it marked; '' where it has none"""
    lines = []
    if isinstance(answer, dict) and 'marked' in answer:
        lines += ['%s: %d mark%s' % (one['kind'], one['marks'], '' if one['marks'] == 1 else 's') + (', %d certain' % one['certain'] if 'certain' in one else '')
                  for one in answer['marked']] or ['Nothing marked.']
    for f in answer.get('findings') or [] if isinstance(answer, dict) else []:
        interval = next((k for k in f if k.startswith('interval_')), None)
        lines.append('%s: probability %.3f' % (f['finding'], f['probability']) + (', variance %s' % R.number(f['variance']) if 'variance' in f else '')
                     + (', %s %% interval %.3f to %.3f' % (interval.split('_')[1], *f[interval]) if interval else ''))
    return '\n'.join(lines)


def conversation_card(steps, theme='auto', called='The model'):
    """`conversation(result)` as a card in HTML, to stand under the result card: how the result came about, step by step, each
    under a name that says what happens in it. What the model saw, what the classifier answered and what was decided can be read at
    once; its reasoning, what it was asked, the instructions and every turn word for word are there too, folded. Every word of the
    model and of a tool is written as text, never as HTML. called: the name a reader knows the model by"""
    if theme not in ('auto', 'light', 'dark'):
        raise ValueError("theme: 'auto', 'light' or 'dark', got %r" % (theme,))
    e = html.escape
    words = lambda text, code: '<div class="mgt-words%s">%s</div>' % (' mgt-code' if code else '', e(text))       # noqa: E731
    part = lambda label, text, code=False: '<div class="mgt-part">%s</div>%s' % (e(label), words(text, code))       # noqa: E731
    fold = lambda label, text, code=False: '<details><summary>%s</summary>%s</details>' % (e(label), words(text, code))       # noqa: E731
    turns, told, n = [], [], 0
    for s in steps:
        if s['who'] in ('instructions', 'agent'):                                # what it was told stands folded in the step it was told for
            told.append(fold('The instructions' if s['who'] == 'instructions' else 'What it was asked', s['text']))
            continue
        if s['who'] == 'tool' and s['name'] == 'submit_decision':
            if 'error' in s['answer']:
                turns.append('<div class="mgt-turn"><div class="mgt-name">The decision was not taken</div>%s</div>' % words(s['answer']['error'], False))
            continue
        n += 1
        if s['who'] == 'tool':
            title = 'The segmentation network answers' if isinstance(s['answer'], dict) and 'marked' in s['answer'] else 'The classifier answers'
            said = [words(answered(s['answer']) or as_json(s['answer']), not answered(s['answer']))]
            said += [fold('The answer of %s in full' % s['name'], as_json(s['answer']), True)]
        else:
            key = (('look at the marks after classifier' if s.get('marked') else 'look after classifier') if s.get('after_classifier')
                   else 'look at the marks' if s.get('marked') else s.get('does') or 'write')
            title, said = DOES[key] % called, []
            said += [words(s['text'], False)] if s['text'] and s.get('does') != 'report' else []         # the report stands above
            said += [words('Certain enough. ' * (a.get('action') == 'final_diagnosis') + 'A doctor should read it. ' * (a.get('action') == 'doctor_reads') + str(a.get('reason', '')), False)
                     for a in [c['arguments'] for c in s['calls'] if c['name'] == 'submit_decision'] if isinstance(a, dict)]
            said += [] if s['text'] or s['calls'] else ['<div class="mgt-part">No text and no call.</div>']
            said += [fold('Its reasoning', s['reasoning'])] if s['reasoning'] else []
            said, told = said + told, []
            said += [fold('Word for word', s['raw'], True)] if s['raw'] else []
        turns.append('<div class="mgt-turn"><div class="mgt-name">%d. %s</div>%s</div>' % (n, e(title), ''.join(said)))
    turns += ['<div class="mgt-turn">%s</div>' % ''.join(told)] if told else []
    head = ('<div class="mgt-head"><div><div class="mgt-case">Step by step</div><div class="mgt-status"><span>How this came about</span></div>'
            '<div class="mgt-why">What goes out is decided by a fixed rule: %s can send an image to a doctor, never keep it from one.</div></div></div>' % e(called[:1].lower() + called[1:] if called.startswith('The ') else called))
    return '<style>%s</style><div class="mgt-card" role="group" aria-label="How this came about"%s>%s%s</div>' % (
        STYLE + TALK_STYLE, '' if theme == 'auto' else ' data-theme="%s"' % theme, head, ''.join(turns))


def show(result, image=None, title=None, theme='auto'):
    """Draws the card where there is a notebook to draw it in (Jupyter, Colab); prints it as text anywhere else."""
    try:
        from IPython import get_ipython
        from IPython.display import HTML, display
        notebook = get_ipython() is not None and get_ipython().__class__.__name__ != 'TerminalInteractiveShell'
    except ImportError:
        notebook = False
    if notebook:
        display(HTML(result_card(result, image, title, theme)))
        return
    text = result_text(result)
    try:
        print(text)
    except UnicodeEncodeError:                       # a console that cannot show a letter of a name gets it in escaped form
        encoding = getattr(sys.stdout, 'encoding', None) or 'ascii'
        print(text.encode(encoding, 'backslashreplace').decode(encoding))
