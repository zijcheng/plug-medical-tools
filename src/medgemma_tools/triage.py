"""Uncertainty-guided triage-first pipeline with calibrated Bayesian uncertainty referral.

Inspired by tool-using medical agents such as MedRAX (arXiv:2502.02673) and MedAgent-Pro (arXiv:2503.18968). The fixed order
below is not theirs: in MedRAX the language model chooses its tools itself, and neither runs a classifier first as a triage.

Order of a case:
    1. Classifier FIRST (triage): probability mean, 95% credible interval (CI), variance, OOD check, validated rule verdict.
    2. Selective lesion localization SECOND (ONLY if flagged: present, uncertain/refer, unvalidated, or OOD):
       clearly normal eyes skip localization completely so healthy photographs stay clean with zero false marks.
    3. Visual inspection of the image (annotated with binary lesion regions if flagged; clean unmarked image if normal).
    4. Final decision (`submit_decision`) synthesizing visual findings and classifier mean & 95% CI.
    5. Calibrated Bayesian safety guard (report vs. refer to a doctor) + structured clinical report.
"""
import json

from . import report as R
from .tool import UNLIKE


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

    def turn_of(conversation, answer, turn, word):
        raw.append(answer.get('raw', ''))
        calls = [dict(c, id='%s_%d_%d' % (word, turn, i)) for i, c in enumerate(answer['tool_calls'])]
        conversation.append({'role': 'assistant', 'content': answer['content'], 'reasoning': answer.get('reasoning', '') if agent.hand_back_reasoning else '',
                             'tool_calls': [{'id': c['id'], 'type': 'function', 'function': {'name': c['name'], 'arguments': c['arguments']}} for c in calls]})
        return calls

    def say(asked, before=()):
        look.append({'role': 'user', 'content': asked})
        answer = (getattr(agent.llm, 'say', None) or (lambda messages: agent.llm(messages, [])))(look)
        raw.append(answer.get('raw', ''))
        look.append({'role': 'assistant', 'content': answer['content'], 'reasoning': '', 'tool_calls': []})
        if on_turn:
            on_turn(list(before) + look, raw)
        return answer['content']

    # Step 1: Classifier FIRST (triage)
    clf_names = [t.name for t in classifiers]
    clf_schemas = [t.schema() for t in classifiers]
    triage_prompt = 'Case %s: one %s. Call %s first to triage the case.' % (case['id'], modality, R.listed(clf_names))
    messages = [{'role': 'system', 'content': agent.system}, {'role': 'user', 'content': content + [{'type': 'text', 'text': triage_prompt}]}]
    for turn in range(2):
        calls = turn_of(messages, agent.llm(messages, clf_schemas), turn, 'triage')
        if on_turn:
            on_turn(list(messages), raw)
        for c in calls:
            if c['name'] in clf_names and named(c):
                if c['name'] not in answers:
                    answers[c['name']], v = by_name[c['name']].run(case)
                    verdicts.update(v)
                reply = answers[c['name']]
            else:
                reply = refused(c, clf_names)
            messages.append({'role': 'tool', 'tool_call_id': c['id'], 'name': c['name'], 'content': json.dumps(reply)})
            if on_turn:
                on_turn(list(messages), raw)
        missing = [n for n in clf_names if n not in answers]
        if not missing or turn:
            break
        messages.append({'role': 'user', 'content': [{'type': 'text', 'text': 'Call %s first.' % R.listed(missing)}]})

    # Step 2: Selective binary localization SECOND (ONLY if flagged: positive, uncertain/refer, unvalidated, or OOD)
    flagged = not verdicts or any(v != 'absent' for v in verdicts.values()) or any(UNLIKE in a for a in answers.values())
    active_first = list(agent.first) if flagged else []
    if active_first:
        mark_names = [t.name for t in active_first]
        mark_schemas = [t.schema() for t in active_first]
        messages.append({'role': 'user', 'content': [{'type': 'text', 'text': 'The classifier flagged this case for closer visual review. Call %s to locate suspicious lesion regions.' % R.listed(mark_names)}]})
        for turn in range(2):
            calls = turn_of(messages, agent.llm(messages, mark_schemas), turn, 'mark')
            if on_turn:
                on_turn(list(messages), raw)
            for c in calls:
                if c['name'] in mark_names and named(c):
                    if c['name'] not in answers:
                        read = by_name[c['name']].read(case)
                        answers[c['name']], marks[c['name']] = read['answer'], read['marks']
                        if read['picture'] is not None:
                            pictures[c['name']] = read['picture']
                    reply = answers[c['name']]
                else:
                    reply = refused(c, mark_names)
                messages.append({'role': 'tool', 'tool_call_id': c['id'], 'name': c['name'], 'content': json.dumps(reply)})
                if on_turn:
                    on_turn(list(messages), raw)
            missing = [n for n in mark_names if n not in answers]
            if not missing or turn:
                break
            messages.append({'role': 'user', 'content': [{'type': 'text', 'text': R.MARK_AGAIN % R.listed(missing)}]})

    # Step 3: Visual inspection (annotated image if flagged & marked; clean unmarked image if normal)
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

    # Step 4: Synthesis & Decision (submit_decision)
    active_tools = classifiers + active_first
    active_by_name = {t.name: t for t in active_tools}
    schemas = [t.schema() for t in active_tools] + [DECISION]
    follow_content = [{'type': 'image', 'image': picture} for picture in pictures.values()] if (pictures and shown) else []
    if agent.report:
        told = [R.NOTHING % name if not marks[name] else R.shown(by_name[name], answers[name]) if name in pictures else R.unshown(by_name[name], answers[name]) for name in marks]
        follow_text = ' '.join(told + [R.again(seen, bool(told))])
    elif pictures and shown:
        follow_text = MARKED % '; '.join('%s (%s)' % (name, by_name[name].legend()) for name in pictures) + ' Weigh both and call submit_decision.'
    else:
        follow_text = 'Weigh the tool results and the image, then call submit_decision.'
    messages.append({'role': 'user', 'content': follow_content + [{'type': 'text', 'text': follow_text}]})
    decision_start = len(messages) - 1
    for turn in range(max(2, agent.max_turns - 2)):
        calls = turn_of(messages, agent.llm(messages, schemas), turn, 'decide')
        if on_turn:
            on_turn(messages[:decision_start] + look + messages[decision_start:], raw)
        if not calls:
            messages.append({'role': 'user', 'content': [{'type': 'text', 'text': NO_CALL}]})
            continue
        for c in calls:
            tool = active_by_name.get(c['name'])
            if c['name'] == 'submit_decision' and set(answers) != set(active_by_name):
                reply = {'error': 'call first: ' + ', '.join(sorted(set(active_by_name) - set(answers)))}
            elif c['name'] == 'submit_decision':
                decision = check_decision(c['arguments'], agent.findings)
                done, tried = decision is not None or tried or not agent.second_try, True
                reply = {'status': 'received'} if done else {'error': AGAIN % fault(c['arguments'], agent.findings)}
            elif tool is not None and named(c) and c['name'] in answers:
                reply = answers[c['name']]
            else:
                reply = refused(c, [s['function']['name'] for s in schemas])
            messages.append({'role': 'tool', 'tool_call_id': c['id'], 'name': c['name'], 'content': json.dumps(reply)})
            if on_turn:
                on_turn(messages[:decision_start] + look + messages[decision_start:], raw)
            if done:
                break
        if done:
            break

    # Step 5: Calibrated Bayesian safety guard + structured report
    result = agent.result(case['id'], decision, answers, verdicts, seen, marks if active_first else None)
    if pictures:
        result['pictures'] = pictures
    if agent.report:
        result.update(seen=seen, called=getattr(agent.llm, 'called', 'The model'))
        result['report'] = R.checked(say([{'type': 'text', 'text': R.ask(result)}], messages), result, agent.signs, agent.mild)
        ordered = messages[:decision_start] + look[:-2] + messages[decision_start:] + look[-2:]
    else:
        ordered = messages
    return dict(result, messages=ordered, raw=raw)
