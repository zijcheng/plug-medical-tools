"""Model-driven triage-first pipeline with isolated visual review and calibrated Bayesian uncertainty referral.

Inspired by tool-using medical agents such as MedRAX (arXiv:2502.02673) and MedAgent-Pro (arXiv:2503.18968): the classifier
runs first, and MedGemma then decides itself whether to invoke lesion localization (no hardcoded localization threshold).
The look at the image is kept apart from the numbers because a result in the prompt pulls what a model sees (measured in
arXiv:2509.13234, which proposes no such pipeline either).

Order of a case:
    1. Classifier FIRST (triage): Bayesian probability mean, 95% credible interval (CI), variance, OOD check.
       In the app and with `--triage-first` the model is told neither the validated limits nor the verdict of their rule (show_limits=False).
    2. Model-decided lesion localization SECOND (NO hardcoded threshold): MedGemma inspects the image and classifier output
       and decides itself whether to call the lesion localizer or skip it.
    3. Visual inspection in an isolated conversation (no classifier numbers shown): annotated image if localized; clean image if skipped.
    4. Final synthesis & decision (`submit_decision`) weighing visual findings against classifier mean & 95% CI.
    5. Calibrated Bayesian safety guard: the validated limits check the model's decision, and can only send a case to a doctor.
       Then the structured clinical report.
"""
import json

from . import report as R

TRIAGE_SYSTEM = """You read medical images for a doctor, together with examination tools. Each classifier reads the image by itself and answers with a probability (the mean over the passes of its network) and with how uncertain it is (their variance and interval).
Call the classifier first to triage the case. After seeing the image and the classifier's answer, decide yourself whether lesion localization is needed: call the localization tool only if you suspect lesions or want guidance on where to look, and skip it if the image looks clearly normal or is unlike what the tool is for. After your visual review of the image, weigh both: what you see in the image and what the tools measured. Neither is right by itself; where they disagree, look at the image again. Then call submit_decision once. It decides one thing: is the reading certain enough?
- final_diagnosis: yes. What you see and what the tools measured support each other, and the tools are certain, whether a disease is present or absent.
- doctor_reads: no, a doctor must look at the image. Choose it when what you see disagrees with a tool, when a tool is not certain enough, when the image is of poor quality or shows something the tools do not cover, and whenever you are in doubt: a missed disease is worse than an unneeded reading.
For a final diagnosis put every finding the tools report into exactly one of the two lists: findings_present if it is there, findings_absent if it is not. Only the findings of the tools belong there, never the lesions you saw; name those in the reason. Never invent a number."""

# What the model is told on the way
TRIAGE = 'Case %s: one %s. Call %s first to triage the case.'
CALL_FIRST = 'Call %s first.'
CHOOSE_LOCALIZE = (
    'The classifier has answered. Look at the image and the classifier result, and decide yourself whether to run %s '
    'to outline suspicious lesion regions. Call %s ONLY if you suspect lesions or want guidance on where to look. '
    'If the image looks clearly normal or is unlike what the tool is for, do NOT call any tool—reply briefly that localization is not needed.'
)
CHOOSE_DECIDE = (
    'Look at the image and the classifier result. You may optionally call %s if you suspect lesions and want localization guidance, '
    'or call submit_decision directly if localization is not needed.'
)
WEIGH_NOW = 'Weigh the tool results and the image, then call submit_decision.'
WEIGH_BOTH = ' Weigh both and call submit_decision.'
ONLY_FINDINGS = ' The two lists of a final diagnosis take only %s. A marked place is no finding: say in the reason what you see there.'


def triage_notes(seen, marked=False):
    """Summary of the model's visual review for the synthesis step in triage-first mode."""
    kind = 'marked image' if marked else 'image'
    if seen is None:
        return 'You reviewed the %s, but left no list of lesions. Weigh the tool results and the image, then call submit_decision.' % kind
    if not seen:
        return 'In your visual review of the %s, you saw no lesion. Weigh the tool results and the image, then call submit_decision.' % kind
    return 'In your visual review of the %s, you noted:\n%s\nWeigh the tool results and the image, then call submit_decision.' % (
        kind, '\n'.join('- %s there: %s%s' % ('clearly' if s['clear'] else 'possibly', s['sign'], ', ' + s['place'] if s['place'] else '') for s in seen))


def words():
    """all that this order tells the model besides what agent.py and report.py say: results made with other words are not the same run"""
    one = [dict(sign='s', place='p', clear=clear) for clear in (True, False)]
    return [TRIAGE_SYSTEM, TRIAGE, CALL_FIRST, CHOOSE_LOCALIZE, CHOOSE_DECIDE, WEIGH_NOW, WEIGH_BOTH, ONLY_FINDINGS] + [
        triage_notes(seen, marked) for seen in (None, [], one) for marked in (False, True)]


def run_triage_first(agent, case, on_turn=None):
    from .agent import (AGAIN, ANOTHER, DECISION, MARKED, NO_CALL, NO_CASE, NO_TOOL, OTHER_CASE,
                        as_image, check_decision, eight_bits, fault)

    classifiers = [t for t in agent.tools if not t.first]
    by_name = {t.name: t for t in agent.tools}
    modality = ', '.join(sorted({t.modality for t in agent.tools}))
    shown = agent.see_image and case.get('image') is not None
    if agent.report and not shown:
        raise ValueError('report: this case has no image the model could look at')
    content = [{'type': 'image', 'image': eight_bits(as_image(case['image'])).convert('RGB')}] if shown else []
    verdicts, answers, decision, done, tried, raw, seen, look = {}, {}, None, False, False, [], None, []
    marks, pictures = {}, {}
    named = lambda c: isinstance(c['arguments'], dict) and str(c['arguments'].get('case_id')) in (case['id'], 'Case ' + case['id'])       # noqa: E731
    if hasattr(agent.llm, 'start_case'):
        agent.llm.start_case(case['id'])

    def refused(c, names):
        if c['name'] not in names:
            return {'error': NO_TOOL % (c['name'], ', '.join(names))}
        given = c['arguments'].get('case_id') if isinstance(c['arguments'], dict) else None
        return {'error': OTHER_CASE % (case['id'], NO_CASE if given in (None, '') else ANOTHER, c['name'], case['id'])}

    def run_classifier(tool):
        if tool.name not in answers:
            answers[tool.name], v = tool.run(case)
            verdicts.update(v)
        return answers[tool.name]

    def run_marker(tool):
        if tool.name not in answers:
            read = tool.read(case)
            answers[tool.name], marks[tool.name] = read['answer'], read['marks']
            if read['picture'] is not None:
                pictures[tool.name] = read['picture']
        return answers[tool.name]

    def turn_of(conversation, answer, turn, word):
        raw.append(answer.get('raw', ''))
        calls = [dict(c, id='%s_%d_%d' % (word, turn, i)) for i, c in enumerate(answer['tool_calls'])]
        conversation.append({'role': 'assistant', 'content': answer['content'], 'reasoning': answer.get('reasoning', '') if agent.hand_back_reasoning else '',
                             'tool_calls': [{'id': c['id'], 'type': 'function', 'function': {'name': c['name'], 'arguments': c['arguments']}} for c in calls]})
        return calls

    def say(asked, before=(), after=()):
        look.append({'role': 'user', 'content': asked})
        answer = (getattr(agent.llm, 'say', None) or (lambda messages: agent.llm(messages, [])))(look)
        raw.append(answer.get('raw', ''))
        look.append({'role': 'assistant', 'content': answer['content'], 'reasoning': '', 'tool_calls': []})
        if on_turn:
            on_turn(list(before) + (look[:-2] + list(after) + look[-2:] if after else look), raw)
        return answer['content']

    # Step 1: Classifier FIRST (triage)
    clf_names = [t.name for t in classifiers]
    clf_schemas = [t.schema() for t in classifiers]
    system_prompt = TRIAGE_SYSTEM if agent.report and agent.system is R.WEIGH else agent.system
    triage_prompt = TRIAGE % (case['id'], modality, R.listed(clf_names))
    messages = [{'role': 'system', 'content': system_prompt}, {'role': 'user', 'content': content + [{'type': 'text', 'text': triage_prompt}]}]
    for turn in range(2):
        calls = turn_of(messages, agent.llm(messages, clf_schemas), turn, 'triage')
        if on_turn:
            on_turn(list(messages), raw)
        for c in calls:
            reply = run_classifier(by_name[c['name']]) if c['name'] in clf_names and named(c) else refused(c, clf_names)
            messages.append({'role': 'tool', 'tool_call_id': c['id'], 'name': c['name'], 'content': json.dumps(reply)})
            if on_turn:
                on_turn(list(messages), raw)
        missing = [n for n in clf_names if n not in answers]
        if not missing or turn:
            break
        messages.append({'role': 'user', 'content': [{'type': 'text', 'text': CALL_FIRST % R.listed(missing)}]})

    # Step 2 (report=True): Model decides itself whether to call the lesion localizer (no hardcoded threshold)
    mark_names = [t.name for t in agent.first]
    if agent.report and verdicts and mark_names:
        mark_schemas = [t.schema() for t in agent.first]
        listed_marks = R.listed(mark_names)
        messages.append({'role': 'user', 'content': [{'type': 'text', 'text': CHOOSE_LOCALIZE % (listed_marks, listed_marks)}]})
        for turn in range(2):
            calls = turn_of(messages, agent.llm(messages, mark_schemas), turn, 'mark')
            if on_turn:
                on_turn(list(messages), raw)
            if not calls:                                        # model chose to skip localization
                break
            for c in calls:
                reply = run_marker(by_name[c['name']]) if c['name'] in mark_names and named(c) else refused(c, mark_names)
                messages.append({'role': 'tool', 'tool_call_id': c['id'], 'name': c['name'], 'content': json.dumps(reply)})
                if on_turn:
                    on_turn(list(messages), raw)
            if any(n in answers for n in mark_names) or turn:
                break

    # Step 3: Isolated visual inspection (annotated image if model localized & marked; clean unmarked image if skipped or nothing marked)
    if agent.report:
        look.append({'role': 'system', 'content': R.SYSTEM})
        if pictures:
            asked = [{'type': 'image', 'image': picture} for picture in pictures.values()]
            asked += [{'type': 'text', 'text': R.look(modality, agent.signs, agent.questions, [by_name[name] for name in pictures])}]
        else:
            asked = content + [{'type': 'text', 'text': R.look(modality, agent.signs, agent.questions)}]
        seen = R.notes(say(asked, messages), agent.signs)[1]
        if seen is None and agent.second_try:
            again = [{'type': 'text', 'text': R.LIST_NOW % R.names_of(agent.signs)}]
            if on_turn:
                on_turn(list(messages) + look + [{'role': 'user', 'content': again}], raw)
            seen = R.notes(say(again, messages), agent.signs)[1]

    # Step 4: Synthesis & Decision (submit_decision). Only classifiers are mandatory; localization is optional (model-decided).
    used_first = [t for t in agent.first if t.name in answers]
    offered_tools = (classifiers + used_first) if agent.report else (classifiers + list(agent.first))
    offered_by_name = {t.name: t for t in offered_tools}
    required_names = set(clf_names)
    schemas = [t.schema() for t in offered_tools] + [DECISION]
    follow_content = [{'type': 'image', 'image': picture} for picture in pictures.values()] if (pictures and shown) else []
    if agent.report:
        told = [R.NOTHING % name if not marks[name] else R.shown(by_name[name], answers[name]) if name in pictures else R.unshown(by_name[name], answers[name]) for name in marks]
        follow_text = ' '.join(told + [triage_notes(seen, bool(pictures))])
        if marks:                                                # it has read of a 'suspicious lesion' from a tool, and would put that into a list
            follow_text += ONLY_FINDINGS % R.listed(['"%s"' % f for f in agent.findings])
    elif mark_names:
        follow_text = CHOOSE_DECIDE % R.listed(mark_names)
    else:
        follow_text = WEIGH_NOW
    messages.append({'role': 'user', 'content': follow_content + [{'type': 'text', 'text': follow_text}]})
    decision_start = len(messages) - 1
    for turn in range(max(2, agent.max_turns - 2)):
        calls = turn_of(messages, agent.llm(messages, schemas), turn, 'decide')
        if on_turn:
            on_turn(messages[:decision_start] + look + messages[decision_start:], raw)
        if not calls:
            messages.append({'role': 'user', 'content': [{'type': 'text', 'text': NO_CALL}]})
            continue
        show_now = []
        for c in calls:
            tool = offered_by_name.get(c['name'])
            if c['name'] == 'submit_decision' and not (required_names <= set(answers)):
                reply = {'error': 'call first: ' + ', '.join(sorted(required_names - set(answers)))}
            elif c['name'] == 'submit_decision':
                decision = check_decision(c['arguments'], agent.findings)
                done, tried = decision is not None or tried or not agent.second_try, True
                reply = {'status': 'received'} if done else {'error': AGAIN % fault(c['arguments'], agent.findings)}
            elif tool is not None and named(c):
                fresh = tool.first and tool.name not in answers
                reply = run_marker(tool) if tool.first else run_classifier(tool)
                if fresh and tool.name in pictures:
                    show_now.append(tool.name)
            else:
                reply = refused(c, [s['function']['name'] for s in schemas])
            messages.append({'role': 'tool', 'tool_call_id': c['id'], 'name': c['name'], 'content': json.dumps(reply)})
            if on_turn:
                on_turn(messages[:decision_start] + look + messages[decision_start:], raw)
            if done:
                break
        if done:
            break
        if show_now and shown:
            messages.append({'role': 'user', 'content': [{'type': 'image', 'image': pictures[name]} for name in show_now] + [
                {'type': 'text', 'text': MARKED % '; '.join('%s (%s)' % (name, by_name[name].legend()) for name in show_now) + WEIGH_BOTH}]})

    # Step 5: Calibrated Bayesian safety guard + structured report
    result = agent.result(case['id'], decision, answers, verdicts, seen, marks if marks else None)
    if pictures:
        result['pictures'] = pictures
    if agent.report:
        result.update(seen=seen, called=getattr(agent.llm, 'called', 'The model'))
        result['report'] = R.checked(say([{'type': 'text', 'text': R.ask(result)}], messages[:decision_start], messages[decision_start:]), result, agent.signs, agent.mild)
        ordered = messages[:decision_start] + look[:-2] + messages[decision_start:] + look[-2:]
    else:
        ordered = messages
    return dict(result, messages=ordered, raw=raw)
