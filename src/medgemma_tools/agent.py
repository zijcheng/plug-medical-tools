"""The agent: the language model calls the tools, then hands in ONE decision; the guard has the last word.

    agent = Agent(MedGemma(), [tool, another_tool])
    result = agent.run(image)                       # or agent.run('scan.png'), agent.run(ecg=signal), agent.run({...a case...})
    result['action']                                # 'report': goes out without a doctor;  'refer': a doctor reads

The one road to a report without a doctor: the model called every tool, handed in a well-formed final diagnosis, AND
the rule of the tools reports the same findings. Everything else is referred: no decision, a malformed one, a decision
before the tools were used, a finding outside its limits, a disagreement. So the model can send a case to a doctor that
the rule would have reported, never the other way round; the error limits of the rule (calibration.py) can be lost by
new kinds of cases, not by the model.

A tool without limits has no rule to check the model against. Its findings then go out on the model's word alone, the
result says so ('validated': False), and Agent(..., require_validated=True) refers such cases instead.

With Agent(..., report=True) the model looks at the image itself first, before any tool has spoken, and writes a report at the
end, from what it saw and what the tools measured (report.py).

A tool that marks where lesions are (segment.py: `first` is True) is called before the others. The model is then shown the
image again with the marks drawn in, and no other tool answers before it has been: it is to know where to look. Such a tool has
no finding and gives no verdict; what it marked reaches the decision through what the model sees at the marked places.
"""
import hashlib
import itertools
import json
import os
import warnings

from . import report as R
from .tool import UNLIKE, MedicalTool, upright

# What the model is asked. "refer" is not among its words: asked whether to refer, a model referred every clearly ill
# patient, because the ill need a doctor; the question is only whether the READING is certain enough.
ACTIONS = {'final_diagnosis': 'report', 'doctor_reads': 'refer'}

# Two lists, and every finding in exactly one of them. With a list of the present findings alone, a model named a finding
# there while its own reason said "very low probability": silence about a finding is no statement.
DECISION = {'type': 'function', 'function': {
    'name': 'submit_decision',
    'description': 'Hand in the decision on the case. Call it once, after the other tools.',
    'parameters': {'type': 'object', 'properties': {
        'action': {'type': 'string', 'enum': list(ACTIONS), 'description': 'final_diagnosis: the reading is certain enough to stand as it is, whether a disease is present or absent. doctor_reads: the reading is not certain enough, a doctor must read the image.'},
        'findings_present': {'type': 'array', 'items': {'type': 'string'}, 'description': 'for final_diagnosis: the findings that ARE present, by the names the tool uses; empty if none is'},
        'findings_absent': {'type': 'array', 'items': {'type': 'string'}, 'description': 'for final_diagnosis: the findings that are NOT present, by the same names; empty if all are present'},
        'reason': {'type': 'string', 'description': 'one or two sentences for the doctor, quoting the numbers the decision rests on'}},
        'required': ['action', 'findings_present', 'findings_absent', 'reason']}}}

SYSTEM = """You coordinate the reading of medical images. For every case you decide one thing: is the reading certain enough?
- final_diagnosis: yes. The reading stands without a doctor having looked at the image. This holds for a disease that is clearly present as well as for one that is clearly absent; a patient with a disease is sent to treatment in any case.
- doctor_reads: no. A doctor must look at the image.
Call the examination tools first, then call submit_decision once. For a final diagnosis put every finding the tools report into exactly one of the two lists: findings_present if it is there, findings_absent if it is not. Rest the decision on the tools' output: the probability of each finding and how uncertain it is. The uncertainty is the width of the interval where the tool gives one, and the entropy (0 bits: certain, 1 bit: no better than a coin). Where the tool gives the verdict of its validated rule, follow it unless the image speaks against it.
A missed disease is worse than an unneeded reading: when in doubt, choose doctor_reads. Choose it also when the image is of poor quality, when it shows something the tools do not cover, or when what you see disagrees with the tool. Never invent a number."""


# What the model is told after a turn without a call. A decision written as text is no decision: only a call of submit_decision counts.
NO_CALL = 'Use the tools. The case ends with a call of submit_decision.'

# What it is told with the picture a marking tool has drawn (%s: whose marks, and the colour of each kind), and when it asks another
# tool in the same turn
MARKED = 'The same image with the marks of %s drawn in. A mark shows where to look: look at each place, then go on.'
LOOK_FIRST = 'look at the image with the marks first, then call again'

# What a call is told that cannot be answered: that it names no tool of the run, or not the case of the run, and the call that can be
NO_TOOL = 'no tool %s here; the tools are %s'
OTHER_CASE = 'this is case %s, and the call names %s; call %s again with case_id "%s"'
NO_CASE, ANOTHER = 'no case that could be read', 'another'                       # what the call names, in OTHER_CASE

# What it is told about a decision that is not well formed, where it has a second try: what is wrong, never which list is the right one
AGAIN = 'This is no decision: %s. Put every finding into exactly one of the two lists, findings_present or findings_absent, and call submit_decision again.'
# ... and where a list names something else: a small model that was told only that a marked lesion is no finding handed in the same lists again
# (MedGemma 2 E4B, 2026-12-24)
ONLY = 'the lists take only %s; anything else, such as a marked lesion, goes into the reason and into neither list'


def check_decision(arguments, names):
    """The decision in plain form (action 'report' or 'refer'), or None if it is not well formed. A final diagnosis
    must place EVERY finding of the tools (names) in exactly one of the two lists; a decision for the doctor needs none."""
    if not isinstance(arguments, dict) or arguments.get('action') not in list(ACTIONS):
        return None
    lists = [arguments.get(k) or [] for k in ('findings_present', 'findings_absent')]
    if not all(isinstance(one, list) and all(isinstance(f, str) for f in one) for one in lists):
        return None
    present, absent = (sorted(set(one)) for one in lists)
    action = ACTIONS[arguments['action']]
    if action == 'report' and not (set(present).isdisjoint(absent) and sorted(present + absent) == sorted(set(names))):
        return None
    return dict(action=action, findings_present=present, findings_absent=absent, reason=str(arguments.get('reason', '')))


def fault(arguments, names):
    """what is wrong with a decision that check_decision does not take, in words for the model that handed it in"""
    if not isinstance(arguments, dict) or arguments.get('action') not in list(ACTIONS):
        return 'the action is one of ' + ', '.join(ACTIONS)
    present, absent = (arguments.get(k) if isinstance(arguments.get(k), list) else [] for k in ('findings_present', 'findings_absent'))
    said = ['"%s" stands in both lists' % f for f in names if f in present and f in absent]
    said += ['"%s" stands in neither list' % f for f in names if f not in present and f not in absent]
    others = ['"%s" is no finding of the tools' % (f,) for f in present + absent if f not in names]
    said += others + ([ONLY % R.listed(['"%s"' % f for f in names])] if others else [])
    return '; '.join(said) or 'the lists hold the names of findings'


def guard(decision, verdicts, validated=True, require_validated=False, strange=False, unexplained=()):
    """(final action, findings present, why).

    decision    check_decision's, or None
    verdicts    {finding: 'absent' | 'present' | 'refer' | None} from the tools that were run; None: no limits for it
    validated   whether the limits behind the verdicts were set by `calibrate` (False: by hand)
    strange     a tool says that the case is unlike all it knows (known.py)
    unexplained signs the model saw clearly before the tools spoke, although every tool says absent (report.py)
    A finding with a verdict goes out only as the rule has it; a finding without one goes out on the model's word."""
    if strange:                                                  # said first, whatever the model decided: it is what the doctor should know
        return 'refer', [], 'this case is unlike those the tool knows: the numbers say nothing about it'
    if unexplained:                                              # also where the model gave in to the number: what it saw before it knew one still counts
        return 'refer', [], 'the model saw %s in the image, and the tool says absent' % R.listed(list(unexplained))
    if decision is None:
        return 'refer', [], 'no valid decision from the model'
    if decision['action'] == 'refer':
        return 'refer', [], 'the model refers'
    if not verdicts:
        return 'refer', [], 'no tool was used'
    if 'refer' in verdicts.values():
        return 'refer', [], 'outside the validated limits' if validated else 'outside the limits'
    unchecked = sorted(f for f, v in verdicts.items() if v is None)
    if require_validated and (unchecked or not validated):
        return 'refer', [], 'no validated limits'
    if any((f in decision['findings_present']) != (v == 'present') for f, v in verdicts.items() if v is not None):
        return 'refer', [], 'model and tool disagree'
    if unchecked:
        why = "the model's word alone, no limits to check it: " + ', '.join(unchecked)
    else:
        why = 'model and validated rule agree' if validated else 'model and rule agree (limits set by hand, not validated)'
    return 'report', sorted(decision['findings_present']), why


def own_word(decision, verdicts, strange=False, seen=(), mild=()):
    """(final action, findings present, why) where the model decides (model_decides): no limit is asked. A doctor still reads where there
    is no decision of the model to send out, where the classifier does not know images of this kind, and where the model saw a sign
    clearly in the image and then calls every finding absent: there it contradicts itself."""
    if strange:
        return 'refer', [], 'this case is unlike those the tool knows: the numbers say nothing about it'
    if decision is None:
        return 'refer', [], 'no valid decision from the model'
    if decision['action'] == 'refer':
        return 'refer', [], 'the model refers'
    if not verdicts:
        return 'refer', [], 'no tool was used'
    clearly = [] if decision['findings_present'] else R.unexplained(seen, dict.fromkeys(verdicts, 'absent'), mild)
    if clearly:
        return 'refer', [], 'the model saw %s in the image, and then decided absent' % R.listed(clearly)
    return 'report', sorted(decision['findings_present']), R.OWN_WORD


def as_image(image):
    """a PIL image from a path, an array of 8-bit pixels or a PIL image, turned the way its camera was held"""
    from PIL import Image
    if isinstance(image, Image.Image):
        return upright(image)
    if isinstance(image, (str, os.PathLike)):
        with Image.open(image) as opened:
            turned = upright(opened)
            return opened.copy() if turned is opened else turned
    import numpy as np
    pixels = np.asarray(image)
    if pixels.dtype != np.uint8 or pixels.ndim not in (2, 3):
        raise ValueError('the image of the case is no picture the model can be shown (%s of shape %s): give a path, a PIL image or an array of '
                         '8-bit pixels, or make the agent with see_image=False' % (pixels.dtype, pixels.shape))
    return Image.fromarray(pixels)


def eight_bits(image):
    """The PIL image as it is. ValueError if it holds 16 bits a pixel or numbers with a point: nothing in it says how bright they are
    meant, and `convert('RGB')` would make them all white or all black without a word."""
    if image.mode[0] in 'IF':
        raise ValueError('an image with 16 bits a pixel, or with numbers that are no brightness from 0 to 255 (mode %s): save it with 8 bits a pixel' % image.mode)
    return image


def without_pixels(result):
    """The result of `run` as it can be written down (json): the conversation with a place holder for every image, and without the
    pictures of the marks. The result itself stays as it was."""
    kept = {k: v for k, v in result.items() if k != 'pictures'}
    kept['messages'] = [dict(m, content=[c if c['type'] == 'text' else {'type': 'image'} for c in m['content']]) if isinstance(m['content'], list) else m
                        for m in result['messages']]
    return kept


class Agent:
    """llm: a function (messages, tools) -> answer, see llm.py. tools: one MedicalTool or several. One of them at most marks where
    lesions are (segment.py): the model is shown ONE picture with marks, and the words it is asked with speak of one.

    see_image           False: the model is not shown the image, only the tools' answers. Needed where the tools' input
                        is no picture (a tensor that is already preprocessed, a table of features)
    require_validated   True: a case goes out only on limits set by `calibrate`; without them it is referred
    max_turns           turns the model has for its calls and its decision
    hand_back_reasoning False: what the model reasoned before a call is not given back to it with the call
    second_try          True: a decision that is not well formed is handed back once, with what is wrong with it. False: it is
                        no decision, and the case is referred. The guard has the last word either way. With report=True also:
                        a look that ended without its list of lesions is asked for the list once
    model_decides       True: no limit has the last word. The model's own decision goes out, checked against nothing that was measured on
                        validation cases (`own_word`), and the result says so. The probabilities stay recalibrated as the limits file has it
    system              the instructions
    report              True: the model first looks at the image itself, before any tool has spoken, and at the end writes a report
                        from what it saw and what the tools measured (report.py). Two more turns for every case, and a third
                        where second_try asks for the list"""

    def __init__(self, llm, tools, see_image=True, max_turns=6, require_validated=False, hand_back_reasoning=True, second_try=False,
                 system=SYSTEM, report=False, triage_first=False, model_decides=False):
        self.llm, self.tools = llm, [tools] if isinstance(tools, MedicalTool) else list(tools)
        self.see_image, self.max_turns, self.require_validated, self.system = see_image, max_turns, require_validated, system
        self.hand_back_reasoning, self.second_try, self.report, self.triage_first = hand_back_reasoning, second_try, report, triage_first
        self.model_decides = model_decides
        if model_decides and require_validated:
            raise ValueError('model_decides: no limit has a say then, and require_validated=True asks for limits that have the last one')
        if report and not see_image:
            raise ValueError('report: the model has to look at the image itself, and see_image=False keeps it from it')
        if report and system is SYSTEM:
            self.system = R.WEIGH
        self._count = itertools.count(1)
        if not self.tools or not all(isinstance(t, MedicalTool) for t in self.tools):
            raise ValueError('tools: one MedicalTool or a list of them')
        names, findings = [t.name for t in self.tools], [f for t in self.tools for f in t.findings]
        if len(set(names)) != len(names) or 'submit_decision' in names:
            raise ValueError('every tool needs a name of its own (submit_decision is taken): %s' % ', '.join(names))
        if len(set(findings)) != len(findings):
            raise ValueError('two tools report a finding of the same name; a decision could not say which is meant: %s'
                             % ', '.join(sorted({f for f in findings if findings.count(f) > 1})))
        self.findings = findings
        self.first = [t for t in self.tools if t.first]         # the tool that shows where to look: called before the others
        if len(self.first) > 1:
            raise ValueError('one tool that marks lesions at a time, not %s: the model is shown one picture with marks, and what it is asked speaks of one'
                             % R.listed([t.name for t in self.first]))
        self.signs, self.questions, self.mild = R.to_look_for(self.tools)
        open_ = [t.name for t in self.tools if t.findings and getattr(t, 'limits', True) is None]
        if open_ and not require_validated and not model_decides:
            warnings.warn('no limits for %s: its findings go out on the word of the language model alone. For trying things out only; '
                          'calibrate the tool on validation cases first.' % ', '.join(open_), stacklevel=2)

    @property
    def validated(self):
        """True if every finding stands under limits set by `calibrate`"""
        return all(t.validated for t in self.tools if t.findings)

    def case(self, image=None, case_id=None, **fields):
        """the case as the tools get it: {'id', 'image', ...}. A path is opened and a picture turned upright; everything else is handed on as it is."""
        case = dict(image) if isinstance(image, dict) else dict(fields, **({} if image is None else {'image': image}))
        case['id'] = str(case['id'] if case.get('id') is not None else case_id if case_id is not None else 'case-%04d' % next(self._count))
        if case.get('image') is not None:
            case['image'] = as_image(case['image']) if isinstance(case['image'], (str, os.PathLike)) else upright(case['image'])
        return case

    def run(self, image=None, case_id=None, on_turn=None, **fields):
        """One case through the agent. on_turn: a function called with (messages, raw) each time the conversation has grown,
        for whoever shows a case while it is read. Returns
            action, findings_present, findings_absent    what goes out: 'report' with its findings, or 'refer'
            why                 the guard's reason
            validated           True if every finding stands under limits set by `calibrate`
            model               the model's own decision, or None if it handed in no valid one
            findings            one entry per finding, in numbers: probability, interval, limits, the rule's verdict
            verdicts            the rule's verdict per finding, from the tools the model called
            tool_answers        what each tool told the model
            marks, pictures     with a tool that marks lesions: {tool: its marks} (segment.py says what a mark holds) and {tool: the
                                image with the marks drawn in}
            seen, report        with report=True: what the model noted before any tool had spoken, and the report (report.py);
            called              and the name a reader knows the model by
            messages, raw       the conversation, and the model's turns word for word. With report=True three parts in one list: the
                                look, the tools and the decision, the report. The first and the last are one conversation, which
                                knows of no tool until the report is asked for"""
        case = self.case(image, case_id, **fields)
        if self.triage_first and self.first:
            from .triage import run_triage_first
            return run_triage_first(self, case, on_turn)
        by_name = {t.name: t for t in self.tools}
        schemas = [t.schema() for t in self.tools] + [DECISION]
        modality = ', '.join(sorted({t.modality for t in self.tools}))
        text = 'Case %s: one %s. Examine it and hand in your decision.' % (case['id'], modality)
        shown = self.see_image and case.get('image') is not None
        if self.report and not shown:
            raise ValueError('report: this case has no image the model could look at')
        content = [{'type': 'image', 'image': eight_bits(as_image(case['image'])).convert('RGB')}] if shown else []
        verdicts, answers, decision, done, tried, raw, seen, look = {}, {}, None, False, False, [], None, []
        marks, pictures = {}, {}
        named = lambda c: isinstance(c['arguments'], dict) and str(c['arguments'].get('case_id')) in (case['id'], 'Case ' + case['id'])       # noqa: E731   as the question names it
        if hasattr(self.llm, 'start_case'):
            self.llm.start_case(case['id'])

        def refused(c, names):
            """what a call is told that cannot be answered, with the call that can: it names no tool of this run, or another case
            than this run's, or no case that could be read (none given, or arguments that broke off). From 'no such tool or case' a
            small model did not find out which: it made the same call again until its turns were used up (MedGemma 2 E4B, 2026-12-23,
            a case it knew as 'grade2-IDRiD_008' and called '2-IDRiD_008')"""
            if c['name'] not in names:
                return {'error': NO_TOOL % (c['name'], ', '.join(names))}
            given = c['arguments'].get('case_id') if isinstance(c['arguments'], dict) else None
            return {'error': OTHER_CASE % (case['id'], NO_CASE if given in (None, '') else ANOTHER, c['name'], case['id'])}

        def mark(tool):
            """a marking tool's answer; its marks and its picture are kept for the result"""
            if tool.name not in answers:
                read = tool.read(case)
                answers[tool.name], marks[tool.name] = read['answer'], read['marks']
                if read['picture'] is not None:
                    pictures[tool.name] = read['picture']
            return answers[tool.name]

        def turn_of(conversation, answer, turn, word):
            """the model's turn as it stands in the conversation; returns its calls"""
            raw.append(answer.get('raw', ''))            # word for word: 'messages' keep only what the parser read
            calls = [dict(c, id='%s_%d_%d' % (word, turn, i)) for i, c in enumerate(answer['tool_calls'])]
            # what the model reasoned before a call is handed back with the call, as the chat template of Gemma 4 and MedGemma 2 provides
            # within a chain of tool calls (it drops the reasoning again once a new user message follows)
            conversation.append({'role': 'assistant', 'content': answer['content'], 'reasoning': answer.get('reasoning', '') if self.hand_back_reasoning else '',
                                 'tool_calls': [{'id': c['id'], 'type': 'function', 'function': {'name': c['name'], 'arguments': c['arguments']}} for c in calls]})
            return calls

        def say(asked, before=()):
            """The model writes in words, in the conversation about the image alone (look): it is told of no tool there. before: what
            was said since, for whoever shows the case"""
            look.append({'role': 'user', 'content': asked})
            answer = (getattr(self.llm, 'say', None) or (lambda messages: self.llm(messages, [])))(look)
            raw.append(answer.get('raw', ''))
            look.append({'role': 'assistant', 'content': answer['content'], 'reasoning': '', 'tool_calls': []})
            if on_turn:
                on_turn(look[:-2] + list(before) + look[-2:], raw)
            return answer['content']
        if self.report:
            look.append({'role': 'system', 'content': R.SYSTEM})
            asked = content + [{'type': 'text', 'text': R.look(modality, self.signs, self.questions)}]
            if self.first:                                       # the model calls the marking tools, and looks at the image with their marks
                wanted = [t.name for t in self.first]
                look.append({'role': 'user', 'content': content + [{'type': 'text', 'text': R.MARK_FIRST % dict(case=case['id'], modality=modality, tools=R.listed(wanted))}]})
                for turn in range(2):                            # the second: after it was told once more
                    for c in turn_of(look, self.llm(look, [t.schema() for t in self.first]), turn, 'look'):
                        reply = mark(by_name[c['name']]) if c['name'] in wanted and named(c) else refused(c, wanted)
                        look.append({'role': 'tool', 'tool_call_id': c['id'], 'name': c['name'], 'content': json.dumps(reply)})
                    if on_turn:
                        on_turn(list(look), raw)
                    missing = [name for name in wanted if name not in answers]
                    if not missing or turn:
                        break
                    look.append({'role': 'user', 'content': [{'type': 'text', 'text': R.MARK_AGAIN % R.listed(missing)}]})
                if pictures:                                     # without a mark to show, it looks at the image as it is
                    asked = [{'type': 'image', 'image': picture} for picture in pictures.values()]
                    asked += [{'type': 'text', 'text': R.look(modality, self.signs, self.questions, [by_name[name] for name in pictures])}]
                elif any(m['role'] == 'user' for m in look):     # the image stands in the conversation already
                    asked = asked[len(content):]
            seen = R.notes(say(asked), self.signs)[1]
            if seen is None and self.second_try:                 # it described the image, and its turn was over before the list: asked once, for the list alone
                again = [{'type': 'text', 'text': R.LIST_NOW % R.names_of(self.signs)}]
                if on_turn:
                    on_turn(look + [{'role': 'user', 'content': again}], raw)        # whoever shows the case reads that it is still looking
                seen = R.notes(say(again), self.signs)[1]
            # of the tool that marks: this conversation did not see it answer. It marked nothing, or its picture is shown, or it has
            # marks and no picture (a tool that reads another field of the case than the image the model sees)
            told = [R.NOTHING % name if not marks[name] else R.shown(by_name[name], answers[name]) if name in pictures else R.unshown(by_name[name], answers[name]) for name in marks]
            text = 'Case %s: one %s. %s' % (case['id'], modality, ' '.join(told + [R.again(seen, bool(told))]))
            content = content + [{'type': 'image', 'image': picture} for picture in pictures.values()]
            schemas = [t.schema() for t in self.tools if t.name not in answers] + [DECISION]
        messages = [{'role': 'system', 'content': self.system}, {'role': 'user', 'content': content + [{'type': 'text', 'text': text}]}]
        for turn in range(self.max_turns):
            calls, show = turn_of(messages, self.llm(messages, schemas), turn, 'call'), []
            if on_turn:
                on_turn(look + messages, raw)
            if not calls:
                messages.append({'role': 'user', 'content': [{'type': 'text', 'text': NO_CALL}]})
                continue
            for c in calls:
                tool = by_name.get(c['name'])
                if c['name'] == 'submit_decision' and set(answers) != set(by_name):
                    reply = {'error': 'call first: ' + ', '.join(sorted(set(by_name) - set(answers)))}
                elif c['name'] == 'submit_decision':
                    decision = check_decision(c['arguments'], self.findings)
                    done, tried = decision is not None or tried or not self.second_try, True
                    reply = {'status': 'received'} if done else {'error': AGAIN % fault(c['arguments'], self.findings)}
                elif tool is not None and named(c) and tool.first:
                    show += [tool.name] if tool.name not in answers else []
                    reply = mark(tool)
                elif tool is not None and named(c) and [t.name for t in self.first if t.name not in answers]:
                    reply = {'error': 'call first: ' + ', '.join(t.name for t in self.first if t.name not in answers)}
                elif tool is not None and named(c) and [name for name in show if name in pictures] and self.see_image:
                    reply = {'error': LOOK_FIRST}
                elif tool is not None and named(c):
                    if c['name'] not in answers:                # asked again, a tool gives its first answer again: a new draw of the weights could take a referral back
                        answers[c['name']], v = by_name[c['name']].run(case)
                        verdicts.update(v)
                    reply = answers[c['name']]
                else:
                    reply = refused(c, [s['function']['name'] for s in schemas])         # the tools this conversation is offered
                messages.append({'role': 'tool', 'tool_call_id': c['id'], 'name': c['name'], 'content': json.dumps(reply)})
                if on_turn:
                    on_turn(look + messages, raw)
                if done:
                    break
            if done:
                break
            show = [name for name in show if name in pictures] if self.see_image else []
            if show:                                             # the picture of the marks, before any other tool answers
                messages.append({'role': 'user', 'content': [{'type': 'image', 'image': pictures[name]} for name in show] + [
                    {'type': 'text', 'text': MARKED % '; '.join('%s (%s)' % (name, by_name[name].legend()) for name in show)}]})
        result = self.result(case['id'], decision, answers, verdicts, seen, marks if self.first else None)
        if pictures:
            result['pictures'] = pictures
        if self.report:
            result.update(seen=seen, called=getattr(self.llm, 'called', 'The model'))
            result['report'] = R.checked(say([{'type': 'text', 'text': R.ask(result)}], messages), result, self.signs, self.mild)
            messages = look[:-2] + messages + look[-2:]
        return dict(result, messages=messages, raw=raw)

    def result(self, case_id, decision, answers, verdicts, seen=None, marks=None):
        """What goes out, once the guard has had the last word. decision: check_decision's, or None; answers and verdicts:
        of the tools that were called; seen: what the model noted before they spoke; marks: {tool: its marks} of the tools that
        mark lesions. Whoever asked the model (run above, or the MCP server) ends a case here."""
        strange = any(UNLIKE in a for a in answers.values())
        if self.model_decides:
            action, present, why = own_word(decision, verdicts, strange, seen, self.mild)
            verdicts = dict.fromkeys(verdicts)                   # the rule has no say, so the result names no verdict of it
        else:
            action, present, why = guard(decision, verdicts, self.validated, self.require_validated, strange, R.unexplained(seen, verdicts, self.mild))
        absent = sorted(set(self.findings) - set(present)) if action == 'report' else []
        return dict(case_id=case_id, action=action, findings_present=present, findings_absent=absent, why=why, validated=self.validated and not self.model_decides,
                    model=decision, findings=self.summary(answers, verdicts, 'refer' if action == 'refer' else present), verdicts=verdicts, tool_answers=answers,
                    **({} if marks is None else dict(marks=marks)))

    def summary(self, answers, verdicts, went_out=()):
        """One entry per finding of the tools that answered, in numbers (what a table or a result card needs):
        finding, tool, probability, interval [low, high] or None, level (of the interval, in percent), verdict,
        limits [absent up to, present from] or None, by ('interval' or 'probability'), validated; variance and deviation (its root)
        where the tool tells them, and unlike=True where it says that the case is unlike those it knows: the numbers say nothing then.
        Where the model decides: no limits, and decided = 'present', 'absent' or 'refer', from went_out: 'refer', or the findings that are present."""
        out = []
        for tool in self.tools:
            for f in (answers.get(tool.name) or {}).get('findings', []):
                how = None if self.model_decides else ((getattr(tool, 'limits', None) or {}).get('findings') or {}).get(f['finding'])
                by = tool.by if how else None
                key = next((k for k in f if k.startswith('interval_')), None)
                out.append(dict(finding=f['finding'], tool=tool.name, probability=f['probability'], interval=f[key] if key else None,
                                level=int(key.split('_')[1]) if key else None, verdict=verdicts.get(f['finding']),
                                limits=list(how['limits'][by]) if how else None, by=by, validated=bool(how and tool.validated),
                                **(dict(variance=f['variance'], deviation=f['standard_deviation']) if 'variance' in f else {}),
                                **(dict(decided='refer' if went_out == 'refer' else 'present' if f['finding'] in went_out else 'absent') if self.model_decides else {}),
                                **(dict(unlike=True) if UNLIKE in answers[tool.name] else {})))
        return out

    def version(self):
        """a short name of everything a decision depends on besides the case: instructions, tools, limits, model settings"""
        llm = self.llm.describe() if hasattr(self.llm, 'describe') else type(self.llm).__name__
        what = [self.system, DECISION, NO_CALL, self.see_image, self.require_validated, self.max_turns, self.hand_back_reasoning,
                [t.describe() for t in self.tools], llm] + ([AGAIN, ONLY] if self.second_try else [])       # without them the name stays what it was
        what += [R.SYSTEM, R.LOOK, R.REPORT, R.again([]), R.again(None)] if self.report else []
        what += [R.LIST_NOW] if self.report and self.second_try else []
        what += [NO_TOOL, OTHER_CASE, NO_CASE, ANOTHER]
        what += [self.llm.AFTER_A_TOOL] if self.first and self.report and hasattr(self.llm, 'AFTER_A_TOOL') else []      # its turns in words follow a tool's answer there
        what += [MARKED, LOOK_FIRST] + ([R.MARK_FIRST, R.MARK_AGAIN, R.LOOK_MARKED, R.BROKEN, R.SHOWN, R.NOTHING, R.UNSHOWN, R.again([], True)] if self.report else []) if self.first else []
        what += ['model_decides'] if self.model_decides else []
        if self.triage_first and self.first:
            from .triage import words
            what += ['triage_first_v4'] + words()
        return hashlib.sha1(json.dumps(what, sort_keys=True).encode()).hexdigest()[:10]

    def run_dataset(self, cases, out=None):
        """Every case of an iterable through the agent; returns one record per case (the result without the pixels, plus
        what scoring needs). A case is a dict: 'id', 'image' and whatever the tools read; for scoring also
        'y': {finding: 1 or 0}, 'person', 'site'.
        out: a .jsonl file that gets one line per case as it is finished. A run that was stopped goes on where it
        stopped; a file made with other instructions, tools, limits or model settings is refused."""
        version, done = self.version(), {}
        if out and os.path.exists(out):
            with open(out, encoding='utf-8') as f:
                done = {r['id']: r for r in map(json.loads, f)}
            if any(r['version'] != version for r in done.values()):
                raise ValueError('%s was made with other instructions, tools, limits or model settings: move it away first' % out)
        records, file = [], open(out, 'a', encoding='utf-8') if out else None
        try:
            for case in cases:
                case = self.case(case)
                if case['id'] not in done:
                    done[case['id']] = self.record(case, self.run(case), version)
                    if file:
                        file.write(json.dumps(done[case['id']]) + '\n')
                        file.flush()
                records.append(done[case['id']])
        finally:
            if file:
                file.close()
        return records

    def record(self, case, result, version):
        """the result as a line of the results file: no pixels, and the rule's verdict and the probability of EVERY
        finding, also of a tool the model did not call (the rule alone would have run it)"""
        result = without_pixels(result)
        rule, p = {}, {}
        for tool in self.tools:
            if not tool.findings:
                continue
            answer, verdicts = (result['tool_answers'][tool.name], None) if tool.name in result['tool_answers'] else tool.run(case)
            rule.update(verdicts if verdicts is not None else {f: result['verdicts'].get(f) for f in tool.findings})
            p.update({f['finding']: f['probability'] for f in answer.get('findings', [])})
        y = case.get('y')
        known = lambda v: v is not None and v == v                                    # noqa: E731   (nan: not known)
        return dict(result, id=case['id'], version=version, site=case.get('site'), person=str(case.get('person', case['id'])),
                    y=None if y is None else {f: (int(y[f]) if known(y.get(f)) else None) for f in self.findings}, p=p, rule=rule)
