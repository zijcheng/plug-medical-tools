"""The report on a case: what the model saw in the image itself, what the tools measured, and what follows from both.

    result = Agent(MedGemma(), [tool], report=True).run('photo.jpg')
    result['seen']      what the model noted before any tool had spoken: [{'sign', 'place', 'clear'}]; None without readable notes
    result['report']    {'findings', 'measured', 'assessment', 'next_step'}: each {'text', 'by': 'model' or 'program', 'faults'}

The order of a case is then
    1  the model looks at the image and notes every sign with its place. No tool has spoken yet
    2  it calls the tools. Each reads the image itself, never the notes, and answers with a probability and its uncertainty
    3  the image still in front of it, it weighs the two and hands in its decision; the guard has the last word
    4  it writes the report on the case as it was decided

The look comes first because a number shown to a language model pulls what it sees: with a wrong result in the prompt, a MedGemma of the
first generation called fewer than half of the healthy eyes healthy, and three quarters without it (arXiv 2509.13234). So the notes are
taken before there is a number, and are kept as they were written. Two things follow from them by rule, not by the model's word:
    a sign it saw clearly, while every tool says absent, sends the case to a doctor (`unexplained`, used by the guard)
    the report may name no other sign, no number that was not measured, and leave out none it noted (`faults`)
A part of the report that breaks this is replaced by one the program writes, and says so.

What to look for comes from the tools: `signs`, `questions` and `mild` of a ClassifierTool or its card.

With a tool that marks where lesions are (segment.py) the order begins one step earlier:
    0  the model calls the marking tool; the program shows it the image again, with the marks drawn in
    1  it looks at the marked places and at the rest of the image, and notes what IT sees there, mark or no mark
The notes are then no longer those of an eye that knows nothing: the marks pull it, as a number would. That is the purpose (the
model is shown where to look), and the price: a mark on nothing can be taken over into the notes. The classifier's number still
comes after the notes, and the two rules above hold as before.
"""
import re

# The words for the model. They are part of the method: other words, and it finds other signs and weighs them in another way. Tried
# with MedGemma 2 on a few photographs of the retina, which is enough to see that they work, not how often it is right.
SYSTEM = 'You read medical images for a doctor, together with examination tools. You describe exactly what is in the image, and you never invent a finding or a number.'

LOOK = """Look at this image: one %(modality)s.
First describe what you see%(questions)s
Say where in the image it is: upper left, above the centre, lower right and so on.
Then write one line for each lesion, in this form:
LESION: name | place in the image | clear or possible
Names to use: %(names)s, other.
If nothing looks different from a healthy one, write: LESION: none"""

# What it is told when its answer held no such line, with second_try: it had described the image, and its turn was over before the
# list. Seen with MedGemma 2 E4B on 2026-12-23 in two of six photographs with marks ('I will now format the response as requested.');
# in a third its turn was cut while it still planned
LIST_NOW = """Your answer has no list of lesions yet. Write the list now and nothing else, one line for each lesion that you see, in this form:
LESION: name | place in the image | clear or possible
Names to use: %s, other.
If nothing looks different from a healthy one, write: LESION: none"""

# With a marking tool: the first thing the model is asked, in the conversation about the image, and what it is told if it does not call
MARK_FIRST = 'Case %(case)s: one %(modality)s. Before you describe it, call %(tools)s: it marks the places where it finds lesions.'
MARK_AGAIN = 'Call %s first.'

# ... and the look itself, at the picture with the marks
LOOK_MARKED = """This is the same image again. A line is drawn round every place that the tool marked: %(legend)s.%(broken)s
The tool overlooks lesions, and it marks things that are none. Look at each marked place, and at the rest of the image.
First describe what you see%(questions)s
Say where in the image it is: upper left, above the centre, lower right and so on.
Then write one line for each lesion that YOU see, in this form:
LESION: name | place in the image | clear or possible
Names to use: %(names)s, other.
Leave out a marked place where you see no lesion. If nothing looks different from a healthy one, write: LESION: none"""
BROKEN = ' A broken line: the tool is not certain of that mark.'

# ... and what the conversation of the tools and the decision is told about the second image it is shown
SHOWN = 'The second image is the same one with the marks of %(tool)s drawn in (%(legend)s). It marked %(marked)s.'
# ... or that there is none: a tool that marked nothing draws no picture
NOTHING = '%s marked nothing in this image. It overlooks lesions: that alone does not show that there are none.'
# ... or that it marked something and drew no picture (it reads another field of the case than the image the model is shown)
UNSHOWN = '%(tool)s marked %(marked)s. There is no picture of its marks.'

# The instructions for the tools and the decision, in place of those of agent.py: the tools' answers are weighed against the image
WEIGH = """You read medical images for a doctor, together with examination tools. Each tool reads the same image by itself and answers with a probability (the mean over the passes of its network) and with how uncertain it is (their variance and interval).
You have looked at the image before; your notes come with the case. Call the examination tools first. Then weigh both: what you see in the image and what the tools measured. Neither is right by itself; where they disagree, look at the image again. Then call submit_decision once. It decides one thing: is the reading certain enough?
- final_diagnosis: yes. What you see and what the tools measured support each other, and the tools are certain, whether a disease is present or absent.
- doctor_reads: no, a doctor must look at the image. Choose it when what you see disagrees with a tool, when a tool is not certain enough, when the image is of poor quality or shows something the tools do not cover, and whenever you are in doubt: a missed disease is worse than an unneeded reading.
For a final diagnosis put every finding the tools report into exactly one of the two lists: findings_present if it is there, findings_absent if it is not. Only the findings of the tools belong there, never the lesions you saw; name those in the reason. Never invent a number."""

# In the conversation about the image, which has known of no tool until here
REPORT = """Since you wrote this, examination tools have read the same image by themselves.
What they measured: %(measured)s
What was decided: %(outcome)s
Look at the image once more and write the report for the doctor, in three parts, each on a new line that starts with its name:
FINDINGS: the lesions of your list, each with its place and whether it is clear or possible. If the list is empty, write that you saw none.
MEASURED: the probability and its variance, and in plain words how sure that is.
ASSESSMENT: what follows from both together. Say which lesions of your list support the measured result and which speak against it. If the two do not fit, say so plainly and do not decide for one of them.
One to three short sentences for each part, no lists. No other number, and no lesion that is not in your list. Nothing about treatment, and never that the patient is healthy."""

PARTS = ('findings', 'measured', 'assessment')
NEVER = r'\b(healthy|treat\w*|inject\w*|laser\w*|surger\w*|medicat\w*|drugs?|anti-?vegf)\b'                 # what the model has no ground for
NO = re.compile(r"\b(no|not|none|nor|neither|without|never|absent|absence|cannot|\w+n['\u2019]t)\b", re.I)
SURELY, HARDLY = re.compile(r'\b(sure|surely|certain|certainly|certainty|confident|confidence|reliable|reliably)\b', re.I), re.compile(r'\b(less|low|little|limited)\b', re.I)


def plain(name):
    """a name as it is compared: 'Cotton-wool spots' and 'cotton wool spot' are one, 'hemorrhages' and 'haemorrhage' too"""
    words = re.sub(r'[^a-z]+', ' ', name.lower().replace('haem', 'hem')).split()
    return ' '.join(w[:-1] if w.endswith('s') and not w.endswith('ss') else w for w in words)


# The task of each part in plain words, and its first sentence: a part that is those words is the task said over, and no answer.
# MedGemma 2 E4B, 2026-12-23: after its report it checked itself against the task and quoted it, 'FINDINGS: the lesions of your list,
# each with its place ...', where its turn ended
TASK = {name.lower(): plain(task) for name, task in re.findall(r'(?m)^(FINDINGS|MEASURED|ASSESSMENT): (.*)$', REPORT)}
TASK_BEGINS = {name.lower(): plain(task.split('. ')[0]) for name, task in re.findall(r'(?m)^(FINDINGS|MEASURED|ASSESSMENT): (.*)$', REPORT)}


def said_over(part, text):
    """True where a part of the report is the task of that part in its own words: it holds the task's first sentence, or it is
    six words or more that all stand in the task in that order"""
    words = plain(text)
    return TASK_BEGINS[part] in words or len(words.split()) >= 6 and words in TASK[part]


def to_look_for(tools):
    """(signs {name: how it looks}, questions, mild signs) of the tools together; without signs of its own a tool's findings are looked for"""
    signs, questions, mild = {}, [], set()
    for tool in tools:
        for name, how in (getattr(tool, 'signs', None) or {finding: '' for finding in tool.findings}).items():
            signs[name] = how or signs.get(name, '')             # two tools may name a sign: the one that says how it looks is heard
        questions += [q for q in getattr(tool, 'questions', None) or [] if q not in questions]
        mild |= set(getattr(tool, 'mild', None) or [])
    return signs, questions, mild


def names_of(signs):
    """the names the model is to use for what it sees, each with how it looks where the tool's card says so"""
    return ', '.join('%s (%s)' % (name, how) if how else name for name, how in signs.items())


def look(modality, signs, questions, marking=()):
    """what the model is asked about the image before any tool has spoken; marking: the tools whose marks it is shown in it (it
    then looks at the picture with the marks, after those tools and before every other)"""
    asked = ', one sentence for each of these questions:\n' + '\n'.join('%d. %s' % (n, q) for n, q in enumerate(questions, 1)) if questions else (
        ' in two to four sentences: what is there, and what a healthy one would not show.')
    names = names_of(signs)
    if marking:
        return LOOK_MARKED % dict(legend='; '.join(tool.legend() for tool in marking), questions=asked, names=names,
                                  broken=BROKEN if any(getattr(tool, 'limits', None) for tool in marking) else '')
    return LOOK % dict(modality=modality, questions=asked, names=names)


def counted(answer):
    """what a marking tool marked, in a few words: 'haemorrhages in 12 places (9 certain) and hard exudates in 1 place', or 'nothing'"""
    said = ['%s in %d place%s' % (one['kind'], one['marks'], '' if one['marks'] == 1 else 's') + (' (%d certain)' % one['certain'] if 'certain' in one else '')
            for one in answer.get('marked') or []]
    return listed(said) if said else 'nothing'


def shown(tool, answer):
    """one sentence about the picture with a tool's marks, for the conversation that did not see the tool answer"""
    return SHOWN % dict(tool=tool.name, legend=tool.legend(), marked=counted(answer))


def unshown(tool, answer):
    """... and the sentence for a tool that marked something without a picture"""
    return UNSHOWN % dict(tool=tool.name, marked=counted(answer))


def quoted(answer):
    """What a report may quote of a marking tool's answer, however deep it stands there: (shares, counts, levels).
        shares   parts of a whole, as fractions: every number with a point (a probability, an end of an interval), a value whose
                 name ends in _percent (divided by 100: it is a percentage already), and a percentage that stands in a sentence of
                 the answer ('at most 5 % had ...')
        counts   whole numbers: how many marks, how many of them certain. No percentages: 34 marks are not 34 %
        levels   of the intervals, in per cent: the 95 of 'interval_95'"""
    shares, counts, levels = [], [], []

    def take(value, name=''):
        if isinstance(value, bool) or value is None:
            return
        if isinstance(value, (int, float)):
            if name.endswith('_percent'):
                shares.append(value / 100)
            else:
                (shares if isinstance(value, float) else counts).append(value)
        elif isinstance(value, str):
            for x, _, percent in numbers(value):
                (shares if percent or not float(x).is_integer() else counts).append(x / 100 if percent else x)
        elif isinstance(value, dict):
            for key, one in value.items():
                level = re.fullmatch(r'interval_(\d+)', str(key))
                if level:
                    levels.append(int(level.group(1)))
                take(one, str(key))
        elif isinstance(value, (list, tuple)):
            for one in value:
                take(one, name)
    take(answer)
    return shares, counts, levels


def again(seen, marked=False):
    """how the case is put to the model once it has looked: its own notes, and what to do. marked: it looked at the marks of a tool,
    so one tool had spoken"""
    before = 'Before any other tool spoke' if marked else 'Before any tool spoke'
    if seen is None:
        return 'You have looked at it before, but left no list of lesions. Examine it and hand in your decision.'
    if not seen:
        return '%s you saw no lesion in it. Examine it and hand in your decision.' % before
    return '%s you noted in it:\n%s\nExamine it and hand in your decision.' % (before, '\n'.join(
        '- %s there: %s%s' % ('clearly' if s['clear'] else 'possibly', s['sign'], ', ' + s['place'] if s['place'] else '') for s in seen))       # "clear" alone was read as "not there"


LINE = re.compile(r'^\W*(?:\d+[.)][^\w\n]*)?LESIONS?\W*:(.*)$', re.I | re.M)    # a number may stand before the name, on its line: '1. LESION: ...', '2) LESION: ...'


FORM = 'name | place in the image | clear or possible'                           # of a line, as LOOK, LOOK_MARKED and LIST_NOW give it


def of_the_list(line, names=()):
    """True where the text after 'LESION:' is a line of the model's list: it has its bars, or is a name of up to four words, or says
    that there is none, or begins with one of the names it was given to use (a line with commas for its bars: 'hard exudates, lower
    left, clear'). No line of it: nothing at all, the form of a line said over, and a sentence of the model's planning
    ('- Lesions: The tool marked some areas. I need to check if I see them.', MedGemma 2 E4B, 2026-12-23)"""
    words = plain(line)
    if not words or words == plain(FORM):
        return False
    named = any((words + ' ').startswith(plain(name) + ' ') for name in names)
    return '|' in line or len(line.split()) <= 4 or bool(re.match(r'\W*(none|no|not|nothing)\b', line, re.I)) or named


def notes(text, signs):
    """The answer to `look`: (its description, [{'sign', 'place', 'clear'}]), a sign once with all its places. The list is None where the
    model wrote none: then nobody knows what it saw. A name that is none of the signs stays as it was written. What begins like a line
    of the list and is none (`of_the_list`) stays in the description."""
    names = list(signs) + ['other']
    lines = [line for line in LINE.findall(text) if of_the_list(line, names)]
    seen, known = {}, {plain(name): name for name in signs}
    for line in lines:
        name, place, sure = ([part.strip(' .*`') for part in line.split('|')] + ['', ''])[:3]
        short = plain(name)
        if not short or short not in known and re.match(r'(none|no|not|nothing)\b|(normal|healthy|n a)$', short):
            continue
        like = [k for k in known if short in (k, k.split(' or ')[0]) or set(short.split()) < set(k.split())]             # 'exudates' for 'hard exudates'
        sign = known[short] if short in known else known[like[0]] if len(like) == 1 else name.lower()
        one = seen.setdefault(sign, dict(sign=sign, places=[], clear=False))
        if place and place.lower() not in one['places']:
            one['places'].append(place.lower())
        one['clear'] = one['clear'] or bool(re.match('clear', sure, re.I))
    said = '\n'.join(line.strip() for line in LINE.sub(lambda m: '' if of_the_list(m.group(1), names) else m.group(0), text).splitlines() if line.strip())
    return said, None if not lines else [dict(sign=s['sign'], place=', '.join(s['places']), clear=s['clear']) for s in seen.values()]


def unexplained(seen, verdicts, mild=()):
    """The signs the model saw clearly although every tool says absent. `mild` ones may be there all the same: a few microaneurysms
    are no moderate retinopathy. Their number is what the guard goes by, so a sign it was not sure of does not count."""
    if not seen or not verdicts or set(verdicts.values()) != {'absent'}:
        return []
    return [s['sign'] for s in seen if s['clear'] and s['sign'] not in mild]


# ------------------------------------------------------------------------------------- what the program writes
def listed(items):
    return items[0] if len(items) == 1 else ', '.join(items[:-1]) + ' and ' + items[-1]


def capital(text):
    return text[:1].upper() + text[1:]


def number(x):
    """0.058, and a variance of 5.5e-05 as 0.000055: a power of ten is misread, by readers and by models"""
    return '%.3f' % x if x == 0 or abs(x) >= 0.001 else ('%.12f' % float('%.1e' % x)).rstrip('0')


def noted(seen, who='The model'):
    """the notes of the first look as a sentence; who: the name a reader knows the model by"""
    if seen is None:
        return '%s gave no readable list of what it saw.' % who
    if not seen:
        return '%s saw none of the signs it looked for. That does not mean that there are none.' % who
    kinds = [(word, [s['sign'] + (' (%s)' % s['place'] if s['place'] else '') for s in seen if s['clear'] == clear]) for word, clear in (('Seen clearly', True), ('Possibly there', False))]
    return ' '.join('%s: %s.' % (word, listed(signs)) for word, signs in kinds if signs)


SURE = {'present': 'That is certain enough to say: present', 'absent': 'That is certain enough to say: absent', 'refer': 'That is not certain enough for an answer',
        None: 'The classifier has no limits yet, so nothing says whether that is certain enough'}
# where the model decides: of the number, and the reason of a result that went out on its word
NO_LIMIT, OWN_WORD = 'No limit is held against it', 'the model decided, and no limit checked it'
UNKNOWN = 'That number says nothing here: the image is unlike all those the classifier knows'


def measured(findings):
    """what the tools measured as sentences. findings: `summary` of the agent"""
    out = []
    for f in findings:
        text = '%s: probability %s' % (capital(f['finding']), number(f['probability']))
        if f.get('variance') is not None:
            text += ', variance %s' % number(f['variance'])
        if f.get('interval'):
            text += ', %d %% interval %s to %s' % (f['level'], number(f['interval'][0]), number(f['interval'][1]))
        out.append('%s. %s.' % (text, UNKNOWN if f.get('unlike') else NO_LIMIT if 'decided' in f else SURE[f['verdict']]))
    return ' '.join(out) or 'No tool gave a number.'


def together(seen, findings, verdicts, mild=(), who='The model'):
    """how the two fit, as far as a rule can say it"""
    against, there, who = unexplained(seen, verdicts, mild), 'present' in verdicts.values(), who.replace('The ', 'the ', 1)
    if any(f.get('unlike') for f in findings):
        return 'The classifier does not know images like this one, so its number neither supports nor contradicts what %s saw. A doctor has to look at the image.' % who
    if any('decided' in f for f in findings):
        return '%s weighed the number against the image and decided by itself. No limit has checked that.' % capital(who)
    if against:
        return 'The two do not fit: %s saw %s, and the classifier says absent. A doctor has to look at the image.' % (who, listed(against))
    if not verdicts or set(verdicts.values()) - {'present', 'absent'}:           # 'refer', or None: it has no limits
        return 'The classifier does not settle the question%s.' % (', and what %s saw does not settle it either' % who if seen else '')
    if seen is None:
        return 'The classifier says %s. What %s saw in the image is not known: it left no readable list.' % ('present' if there else 'absent', who)
    if there and seen:
        return 'Both point the same way: %s saw %s, and the classifier says present.' % (who, listed([s['sign'] for s in seen]))
    if there:
        return 'The classifier says present, but %s saw no sign of it. It may have overlooked them.' % who
    return 'Both point the same way: the classifier says absent, and %s saw %s.' % (who, 'no sign that speaks against it' if not seen else 'nothing clearly that speaks against it')


def next_step(result):
    """what happens now. Always the program's words: it is the guard's decision, not the model's"""
    if result['action'] != 'report':
        return 'A doctor reads this image.'
    if result['findings_present']:
        return 'The patient goes to a doctor for treatment, as with any reading that finds %s.' % listed(result['findings_present'])
    if any('decided' in f for f in result['findings']):
        return ('%s decided that no doctor has to read this image. No validated limit has checked that, and it can be wrong. Regular examinations stay as planned, '
                'and whoever has complaints sees a doctor.' % result.get('called', 'The model'))
    return 'The limits of the tool ask for no doctor here. Regular examinations stay as planned, and whoever has complaints sees a doctor.'


def outcome(result):
    """the decision in words for the model that is to write about it"""
    if result['action'] != 'report':
        reason = (result.get('model') or {}).get('reason')
        return 'a doctor reads the image, because %s.' % ('it is not certain enough: ' + reason.rstrip('.') if result['why'] == 'the model refers' and reason else result['why'])
    return 'it goes out as %s.' % ('present: ' + listed(result['findings_present']) if result['findings_present'] else 'absent: ' + listed(result['findings_absent']))


def ask(result):
    """what the model is told and asked when it is to write"""
    return REPORT % dict(measured=measured(result['findings']), outcome=outcome(result))


# ------------------------------------------------------------------------------------- what the model writes
def parts_of(text):
    """{'findings', 'measured', 'assessment'}: the text the model wrote under each name, '' where there is none. A number may stand
    before a name, on its line: '1. FINDINGS: ...'. The texts fall into starts: a new start begins with every name that does not come
    later in the report than the name before it. A start is whole where it has all three parts, none of them empty, the task said over
    or with a question in it (a model that checks itself: '- FINDINGS: lesions with place and clear/possible? Yes.'), its MEASURED
    holds a digit (the task said over in other words, 'Probability and variance.', holds none) and the end of the turn did not cut it.
    The report is the last whole start, all three parts from it: a later start that is not whole (a second draft that was not finished,
    a check list, the task quoted in a final check) displaces nothing. The rest holds where no start is whole. Under a name that
    stands more than once, the last: a model that says the task over before it answers ('- FINDINGS: List the lesions found ...')
    wrote its answer after that. Only the last text of all does not displace an earlier one where it breaks off in the middle of a
    sentence: the turn ended there ('Let's refine: FINDINGS: Microaneurysms are scattered throughout the retina, haemorrhages are
    present in the lower half'). Where there is no text to keep for it, of that last text the sentences it finished are taken.
    A part is one paragraph: what the model thinks on after its report ('Wait, the prompt says ...', 'I will now generate the
    final response.') stood in a paragraph of its own in all twelve recorded places, and is no part of the assessment. The task
    of a part in the task's own words, quoted in a check after the report, displaces nothing either. And a part whose text stands
    before the text of a part that comes before it in the report is of an earlier start, which the answer did not reach again:
    it is missing. The bars of its notes, 'spot | centre | clear', become commas"""
    pieces = re.split(r'(?im)^\W*(?:\d+[.)][^\w\n]*)?(%s)\W*?:' % '|'.join(PARTS), text)
    found, at, starts = dict.fromkeys(PARTS, ''), {}, []
    for n, (name, text) in enumerate(zip(pieces[1::2], pieces[2::2])):
        for paragraph in re.split(r'\n\s*\n', text):                              # a part is one paragraph: the first under its name that says anything
            said = ' '.join(re.sub(r'^[\s*#>-]+|\*\*|[\s*#]+$', ' ', line).strip() for line in paragraph.strip().splitlines()).strip(' *')
            if said:
                break
        cut = 2 * n + 3 == len(pieces) and not re.search(r'[.!?]["\')\]]*$', said)
        early = found[name.lower()] and any(at.get(before, -1) > at[name.lower()] for before in PARTS[:PARTS.index(name.lower())])
        whole = re.match(r'(.*[.!?]["\')\]]*)\s', said) if cut and (early or not found[name.lower()]) else None
        if whole:                                                                # nothing to keep under this name (none, or of an earlier start)
            said, cut = whole.group(1), False
        if not starts or PARTS.index(name.lower()) <= PARTS.index(starts[-1][-1][0]):       # a name that does not come later than the one before it: a new start
            starts.append([])
        starts[-1].append((name.lower(), said, cut))
        if not ((cut or said_over(name.lower(), said)) and found[name.lower()]):
            found[name.lower()], at[name.lower()] = re.sub(r'\s*\|\s*', ', ', said), n
    for start in starts[::-1]:                                                   # the report is the last start that is whole; its second text is its MEASURED
        if len(start) == len(PARTS) and re.search(r'\d', start[1][1]) and not any(cut or not said or '?' in said or said_over(part, said) for part, said, cut in start):
            return {part: re.sub(r'\s*\|\s*', ', ', said) for part, said, cut in start}
    for i, part in enumerate(PARTS):
        if any(at.get(before, -1) > at.get(part, len(pieces)) for before in PARTS[:i]):
            found[part] = ''
    return found


def numbers(text):
    """the numbers of a text as (value, how far it may be off by rounding, whether it is a percentage). The sign of a range counts
    for both of its numbers: '89 to 91 %'"""
    text = text.replace('−', '-')
    found = list(re.finditer(r'(?<![\w.])(\d+(?:\.\d+)?)(?:e(-?\d+))?\s*(%|per ?cent)?', text, re.I))
    out, percent = [], False
    for i in range(len(found) - 1, -1, -1):                                  # from the last number, so that the sign reaches the first of a range
        digits, power, sign = found[i].groups()
        percent = bool(sign) or (percent and bool(re.fullmatch(r'(?:-|–|—|to|and|or)\s*', text[found[i].end():found[i + 1].start()], re.I)))
        scale = 10.0 ** int(power or 0)
        out.append((float(digits) * scale, 0.5 * scale * 10.0 ** -len(digits.partition('.')[2]) + 1e-12, percent))
    return out[::-1]


def unmeasured(text, findings, also=None):
    """the numbers of the text that no tool gave, as far as rounding goes; also: what a marking tool told (`quoted`). A share may
    be written as it is or as a percentage, a count of marks only without a per cent sign. A whole number without the sign is
    read as a count, not as a percentage: 2 places are not the 2 % of the image"""
    shares, counts, levels = also or ((), (), ())
    given = [v for f in findings for v in [f['probability'], f.get('variance'), f.get('deviation')] + list(f.get('interval') or []) + list(f.get('limits') or []) if v is not None]
    given += list(shares)
    whole = [f['level'] for f in findings if f.get('level')] + [f['passes'] for f in findings if f.get('passes')] + list(levels)
    return [('%g' % x) + (' %' if percent else '') for x, off, percent in numbers(text)
            if not ((percent or off < 0.5) and any(abs(x - 100 * v) <= off for v in given)) and not (not percent and any(abs(x - v) <= off for v in given)) and x not in whole
            and (percent or x not in counts)]


def sentences(text):
    return [s for s in re.split(r'(?<=[.!?;])\s+|\n+', text) if s.strip()]


def names_in(text, signs):
    """the signs a text says are there: named in a sentence that does not deny them"""
    said = ' '.join(' %s ' % plain(s) for s in sentences(text) if not NO.search(s))
    return [name for name in signs if any(' %s ' % one in said for one in {plain(name)} | {plain(n) for n in name.split(' or ')})]


def faults(part, text, seen, findings, signs, also=None):
    """what is wrong with one part of the report, in words; [] if nothing is. also: the numbers of the marks, which it may quote (`quoted`)"""
    if part != 'findings' and any(f.get('unlike') for f in findings):            # whatever it makes of the number, there is nothing to be made of it
        return ['the number says nothing about an image like this one']
    if len(text.split()) < 2:                                                    # it now and then writes "none", and nothing else
        return ['it is one word' if text else 'it is missing']
    if said_over(part, text):
        return ['it is the task said over, not an answer']
    said, known = [], [s['sign'] for s in seen or []]
    said += ['a number that was not measured: %s' % n for n in unmeasured(text, findings, also)]
    said += ['a lesion that was not noted: %s' % name for name in names_in(text, signs) if name not in known]
    said += ['"%s"' % m.group(0) for m in [re.search(NEVER, text, re.I)] if m]
    if part == 'findings':
        said += ['left out: %s' % name for name in known if plain(name) not in plain(text)]
    elif any(f['verdict'] not in ('present', 'absent') for f in findings) and any(SURELY.search(s) and not NO.search(s) and not HARDLY.search(s) for s in sentences(text)):
        said += ['it calls certain what no limit was held against' if any('decided' in f for f in findings) else 'it calls certain what the validated limits do not']            # a narrow interval between the limits is read as an answer
    if part == 'measured':
        said += ['the probability is missing'] * (not any(abs(x - (100 if percent or x > 1 else 1) * f['probability']) <= off for x, off, percent in numbers(text) for f in findings))
    return said


def checked(text, result, signs, mild=()):
    """The report of a case, part by part: the words of the model where nothing is wrong with them, else the program's"""
    seen, findings, who = result.get('seen'), result['findings'], result.get('called', 'The model')
    own = dict(findings=noted(seen, who), measured=measured(findings), assessment=together(seen, findings, result['verdicts'], mild, who))
    said, out = parts_of(text), {}
    also = quoted([answer for name, answer in (result.get('tool_answers') or {}).items() if name in (result.get('marks') or {})])
    for part in PARTS:
        wrong = faults(part, said[part], seen, findings, signs, also)
        out[part] = dict(text=own[part] if wrong else said[part], by='program' if wrong else 'model', faults=wrong)
    return dict(out, next_step=dict(text=next_step(result), by='program', faults=[]))
