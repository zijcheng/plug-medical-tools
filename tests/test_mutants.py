"""Deliberately wrong versions of the code that keeps a case from going out unread. Each must make the tests fail:
a test that still passes on the wrong version protects nothing.

Every wrong version is the package with one piece of text changed, in a copy; the test file named with it is run on the
copy. A few minutes in all:   pytest -m mutation      (or leave them out:   pytest -m "not mutation")
"""
import os
import re
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ASCII_SYSTEM = 'test_platform.py::test_text_files_are_utf8_whatever_the_systems_own_encoding'

ONE_CONTEXT = ("""        for s in range(samples):
            if seed is not None:
                torch.manual_seed(seed + s)
            if autocast is None:
                z = model(x)
            else:
                with autocast():
                    z = model(x)
            z = z.float()
            out.append(act(z[:, None] if z.dim() == 1 else z))
""", """        with (autocast() if autocast else contextlib.nullcontext()):
            for _ in range(samples):
                z = model(x).float()
                out.append(act(z[:, None] if z.dim() == 1 else z))
""")

# (file, text, wrong text, the test file that must fail, what the wrong version does)
MUTANTS = [
    ('calibration.py', "out[high <= limits[0]] = 'absent'", "out[low <= limits[0]] = 'absent'", 'test_calibration.py', 'rules out by the low end'),
    ('calibration.py', "out[low >= limits[1]] = 'present'", "out[high >= limits[1]] = 'present'", 'test_calibration.py', 'rules in by the high end'),
    ('calibration.py', 'len(below), delta / 2)', 'len(below), 0.5)', 'test_calibration.py', 'limits without a safety margin'),
    ('calibration.py', 'high[y][:, None]', 'high[:, None]', 'test_calibration.py', 'missed counted among all cases, not among those with the finding'),
    ('calibration.py', 'while loss(w + step) > loss(w) and np.abs(step).max() > 1e-10:', 'while False:', 'test_calibration.py', 'recalibration without the check of a step'),
    ('calibration.py', 'delta / len(findings))) for by in modes}', 'delta)) for by in modes}', 'test_calibration.py', 'every finding takes the whole chance of wrong limits'),
    ('calibration.py', 'keep = np.arange(len(y)) if people is None else one_per_person(people)', 'keep = np.arange(len(y))', 'test_calibration.py', 'several cases of one person counted as independent'),
    ('calibration.py', 'known = np.isfinite(y[:, j])', 'known = np.ones(len(y), dtype=bool)', 'test_calibration.py', 'cases with an unknown answer counted as without the finding'),
    ('uncertainty.py', '(1 - level) / 2, (1 + level) / 2], axis=0)', '0.0, 1.0], axis=0)', 'test_uncertainty.py', 'interval = the whole range of the samples'),
    ('uncertainty.py', "out['entropy'] - entropy(s).mean(0)", "out['entropy'] - entropy(s.mean(0))", 'test_uncertainty.py', 'model uncertainty always 0'),
    ('tool.py', 'if theirs != ours:', 'if False:', 'test_tool.py', 'limits of other weights are accepted'),
    ('tool.py', 'self.index = [labels.index(f) for f in self.findings]', 'self.index = list(range(len(self.findings)))', 'test_tool.py', 'after a meta-label is left out, the wrong outputs are read'),
    ('tool.py', "if self.limits and self.by == 'interval' and self.limits.get('samples') not in (None, len(samples)):", 'if False:', 'test_tool.py', 'an interval of other passes is held against the limits'),
    ('tool.py', 'if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:', 'if False:', 'test_tool.py', 'logits are taken for probabilities'),
    ('tool.py', "C.decide(*C.ends(f, self.by), how['limits'][self.by])", "C.decide(*C.ends(f, 'probability'), how['limits'][self.by])", 'test_tool.py', 'limits set by the interval are held against the probability'),
    ('agent.py', "if 'refer' in verdicts.values():", 'if False:', 'test_agent.py', 'the guard does not ask the rule'),
    ('agent.py', "if any((f in decision['findings_present']) != (v == 'present') for f, v in verdicts.items() if v is not None):", 'if False:', 'test_agent.py', 'the guard accepts a disagreement'),
    ('agent.py', "if action == 'report' and not (", 'if False and not (', 'test_agent.py', 'a finding placed in no list or in both is accepted'),
    ('agent.py', 'sorted(present + absent) == sorted(set(names))', 'set(present + absent) <= set(names)', 'test_agent.py', 'a finding that was not placed at all is accepted'),
    ('agent.py', "str(c['arguments'].get('case_id')) in (case['id'], 'Case ' + case['id'])", "str(c['arguments'].get('case_id')) != ''", 'test_agent.py', "another case's result is accepted"),
    ('agent.py', "if c['name'] == 'submit_decision' and set(answers) != set(by_name):", 'if False:', 'test_agent.py', 'a decision before the tools is taken'),
    ('agent.py', 'if require_validated and (unchecked or not validated):', 'if False:', 'test_agent.py', 'require_validated lets unvalidated cases out'),
    ('agent.py', "'reasoning': answer.get('reasoning', '')", "'reasoning': ''", 'test_agent.py', 'the reasoning before a call is not handed back'),
    ('agent.py', "if any(r['version'] != version for r in done.values()):", 'if False:', 'test_agent.py', 'results of other limits are mixed into one file'),
    ('agent.py', "messages.append({'role': 'user', 'content': [{'type': 'text', 'text': NO_CALL}]})\n                continue", "break",
     'test_agent.py', 'a turn without a call ends the case: no reminder, no second chance'),
    ('agent.py', "NO_CALL = 'Use the tools. The case ends with a call of submit_decision.'", "NO_CALL = 'Use the tools.'", 'test_regression.py', 'other words after a turn without a call'),
    ('agent.py', "what = [self.system, DECISION, NO_CALL,", "what = [self.system, DECISION,", 'test_agent.py', 'other words to the model, the same name for the results'),
    ('agent.py', "self.max_turns, self.hand_back_reasoning,", "self.max_turns,", 'test_agent.py', 'runs with and without the reasoning handed back under one name'),
    ('agent.py', "if self.hand_back_reasoning else ''", "", 'test_agent.py', 'the reasoning is handed back although switched off'),
    ('llm.py', "(\\{.*?\\})<tool_call\\|>', said, re.S)", "(\\{.*?\\})<tool_call\\|>', text, re.S)", 'test_llm.py', 'a call inside the reasoning is carried out'),
    ('llm.py', 'return zlib.crc32(str(case_id).encode()) + run', 'return run', 'test_llm.py', 'every case draws with the same seed'),
    ('llm.py', 'image_tokens=1120, max_new_tokens=1024, sample=False', 'image_tokens=280, max_new_tokens=1024, sample=False', 'test_llm.py', "the image at a quarter of MedGemma 2's own size"),
    ('llm.py', 'image_tokens=1120, max_new_tokens=1024, sample=False', 'image_tokens=1120, max_new_tokens=1024, sample=True', 'test_llm.py', 'words drawn by default'),
    ('torch_tools.py', ONE_CONTEXT[0], ONE_CONTEXT[1], 'test_torch.py', 'one autocast context around all passes'),
    ('torch_tools.py', '                    p.copy_(mean)', '                    pass', 'test_torch.py', 'the trained weights are not put back after a pass'),
    ('torch_tools.py', '            if mc_dropout:\n                enable_dropout(m)', '            if False:\n                enable_dropout(m)', 'test_torch.py', 'dropout stays off: every pass the same'),
    ('evaluate.py', "pairs = [(c, other[c['id']]) for c in a]", 'pairs = list(zip(a, b))', 'test_evaluate.py', 'two runs compared by the place in the file, not by the case'),
    ('evaluate.py', "sorted(other) != sorted(c['id'] for c in a)", 'False', 'test_evaluate.py', 'runs on other cases are compared'),
    ('evaluate.py', "rule[finding] if all(v in ('absent', 'present') for v in rule.values()) else 'refer'", "rule[finding] or 'refer'", 'test_evaluate.py', 'a case counted as reported though another finding is referred'),
    ('cards.py', 'dict(checkpoint=checksum(checkpoint), samples=samples', "dict(checkpoint='x', samples=samples", 'test_cards.py', 'limits outlive the weights they were made for'),
    # every machine: device, number format, mixed precision
    ('devices.py', "    if mps_available():\n        return torch.device('mps')\n", '', 'test_devices.py', "a Mac's GPU is never used"),
    ('devices.py', "    if str(wanted) != 'auto':\n        return torch.device(wanted)\n", '', 'test_devices.py', 'the device asked for is ignored'),
    ('devices.py', "            return torch.bfloat16\n        warnings.warn('this Mac", "            return torch.float16\n        warnings.warn('this Mac", 'test_devices.py', 'float16 on a Mac'),
    ('devices.py', '        usable = not said\n', '        usable = True\n', 'test_devices.py', 'mixed precision is taken for working where torch switched it off'),
    ('llm.py', "if self.device.type == 'cuda' and self.device.index is None:", 'if True:', 'test_devices.py', 'a device map for NVIDIA cards on every machine'),
    ('llm.py', '                self.model = self.model.to(self.device)', '                pass', 'test_devices.py', 'the model is never moved to the device'),
    ('torch_tools.py', 'self.autocast = autocast_for(autocast, self.device)', "self.autocast = autocast_for(autocast, 'cuda')", 'test_devices.py', 'mixed precision of an NVIDIA card on every device'),
    # every system: text files are UTF-8 whatever the system's own encoding. Run against the test that makes a process whose own encoding is ASCII.
    ('cards.py', "    with open(path, encoding='utf-8') as f:", '    with open(path) as f:', ASCII_SYSTEM, "a card read in the system's own encoding"),
    ('cli.py', "    with open(path, newline='', encoding='utf-8-sig') as f:", "    with open(path, newline='') as f:", ASCII_SYSTEM, "a table of cases read in the system's own encoding"),
    ('evaluate.py', "        with open(path, 'w', newline='', encoding='utf-8') as f:", "        with open(path, 'w', newline='') as f:", ASCII_SYSTEM, "the scores written in the system's own encoding"),
    ('tool.py', "        with open(path, encoding='utf-8') as f:", '        with open(path) as f:', ASCII_SYSTEM, "limits read in the system's own encoding"),
    ('cli.py', "            stream.reconfigure(errors='backslashreplace')", '            pass', ASCII_SYSTEM, 'a name the console cannot show stops the command'),
    # the result card
    ('display.py', "e(f['finding']), e(WORDS.get(f.get('verdict'), 'No limits')), f['probability']", "f['finding'], e(WORDS.get(f.get('verdict'), 'No limits')), f['probability']", 'test_display.py', 'a name is written into the page as it comes'),
    ('display.py', "<p>The model: %s</p>' % e(result['model']['reason'])", "<p>The model: %s</p>' % result['model']['reason']", 'test_display.py', "the model's words are written into the page as they come"),
    ('display.py', "'light': {'bg': '#ffffff', 'label': '#000000', 'label2': 'rgba(60, 60, 67, 0.73)'", "'light': {'bg': '#ffffff', 'label': '#000000', 'label2': 'rgba(60, 60, 67, 0.5)'", 'test_display.py', 'secondary text too faint to read'),
    ('display.py', "parts.append('<div class=\"mgt-dot\" style=\"left: %s\"></div>' % percent(f['probability']))", "parts.append('<div class=\"mgt-dot\" style=\"left: %s\"></div>' % percent(1 - f['probability']))", 'test_display.py', 'the probability drawn at the wrong end'),
    ('agent.py', "limits=list(how['limits'][by]) if how else None", "limits=None", 'test_display.py', 'the card shows no limits though the tool has them'),
    ('display.py', "    except UnicodeEncodeError:", "    except ZeroDivisionError:", 'test_display.py', 'a name the console cannot show stops the printing of a result'),
    # the tools over MCP: the same guard, and a model that can ask as often as it likes
    ('mcp_server.py', "            if case['result'] is not None:                                       # decided", "            if False:                                       # decided",
     'test_mcp_server.py', 'a second decision takes the place of the first'),
    ('mcp_server.py', "if set(case['answers']) != set(self.by_name):", 'if False:', 'test_mcp_server.py', 'a decision before the tools is taken over MCP'),
    ('mcp_server.py', "if name not in case['answers']:", 'if True:', 'test_mcp_server.py', 'a tool asked again draws its passes again'),
    ('mcp_server.py', "check_decision(arguments, self.agent.findings), case['answers'], case['verdicts'],", "check_decision(arguments, self.agent.findings), case['answers'], {},",
     'test_mcp_server.py', 'the guard is not given the verdicts of the tools'),
    ('mcp_server.py', "if case['answers'] or case['result']:", 'if False:', 'test_mcp_server.py', 'another image is put under a reading that was made'),
    ('mcp_server.py', '            if ahead and name not in self.first:', '            if False:', 'test_mcp_server.py', 'over MCP the classifier answers before the marks'),
    ('mcp_server.py', '(marked if self.show_image else None) or', 'marked or', 'test_mcp_server.py', 'the picture with the marks is sent to Claude without being asked to'),
    ('mcp_server.py', "marks=case['marks'] if self.first else None)", 'marks=None)', 'test_mcp_server.py', 'the result of a case over MCP lacks the marks'),
    ('mcp_server.py', "result_card(dict(case['result'], pictures=pictures) if pictures else case['result'], image=case['thumb'])", "result_card(case['result'], image=case['thumb'])",
     'test_mcp_server.py', 'the page of a case lacks the picture with the marks'),
    ('mcp_server.py', "MARKS_SHOWN if self.show_image else ''", 'MARKS_SHOWN', 'test_mcp_server.py', 'Claude is told of a picture with marks that it is not sent'),
    ('install.py', "            with suppress(OSError):                              # and those of the tool that marks lesions\n                os.link(folder / MARKER[0], new / MARKER[0])\n", '',
     'test_install.py', 'the marks that are there are fetched again'),
    ('install.py', "            if not (new / '.cache' / 'huggingface' / 'download' / (MARKER[0] + '.metadata')).is_file():", '            if False:', 'test_install.py',
     'limits of marks from elsewhere vouch for the marks that are there'),
    ('install.py', '        if not (new / MARKER[0]).is_file():                      # limits of marks', '        if False:                      # limits of marks', 'test_install.py',
     'limits of marks are taken without their weights'),
    ('install.py', '        if other_marks:', '        if False:', 'test_install.py', 'new marks are held to the limits of the old ones'),
    ('install.py', """        other_marks = (new / MARKER[0]).is_file() and not (marks.is_file() and checksum(marks) == checksum(new / MARKER[0]))
        if others:
            for name in WEIGHTS[1:]:                             # what was made for other weights
                (folder / name).unlink(missing_ok=True)
""", """        if others:
            for name in WEIGHTS[1:]:
                (folder / name).unlink(missing_ok=True)
        other_marks = (new / MARKER[0]).is_file() and not (marks.is_file() and checksum(marks) == checksum(new / MARKER[0]))
""", 'test_install.py', 'an update stopped while the marks are compared has taken away what the old classifier knows'),
    ('install.py', '        for name in WEIGHTS + MARKER:\n', '        for name in WEIGHTS:\n', 'test_install.py', 'the marks never reach the folder of the app'),
    ('app.py', "    if marks.get('checkpoint') and not Path(within(marks, marks['checkpoint'])).is_file():\n        return None, True\n", '', 'test_app.py',
     'a card of marks without its weights stops the app'),
    ('app.py', '[tool] if marker is None else [marker, tool]', '[tool]', 'test_app.py', 'the app leaves out the tool that marks lesions'),
    ('app.py', 'foot_of(home, tool, settings, marker, brought and marker is None)', 'foot_of(home, tool, settings, marker, False)', 'test_app.py',
     'the page does not say that it reads without marks'),
    ('app.py', "for one in (card, card.parent / MARKS) if one.is_file()]", 'for one in (card,)]', 'test_app.py', 'what the card of the marks names is forgotten at the next click'),
    ('app.py', "            tools_of(card)                                       # before it is kept", "            __import__('medgemma_tools.cards').cards.tool_from_card(card)       # before it is kept",
     'test_app.py', 'a classifier is taken whose marks cannot be loaded'),
    ('app.py', "    if getattr(tool, 'first', False):", '    if False:', 'test_app.py', 'the app takes the card of a tool that marks lesions for its classifier'),
    ('app.py', "    if not marks.get('kinds'):", '    if False:', 'test_app.py', 'a classifier under the name lesions.yaml is asked as a second classifier that nobody named'),
    ('app.py', "    Agent(None, tools, require_validated=True, second_try=True, report=True)", '    pass', 'test_app.py', 'a pair of tools that an agent refuses is kept as the app\'s'),
    ('mcp_server.py', "show = self.show_image and not case['shown']", "show = not case['shown']", 'test_mcp_server.py', 'the image is sent to Claude without being asked to'),
    ('mcp_server.py', "case['image'] = None                                             # the picture", "pass                                             # the picture",
     'test_mcp_server.py', 'the image is kept after the decision'),
    ('pages.py', 'return upright(image)', 'return image', 'test_mcp_server.py', 'a photograph is shown lying on its side'),
    ('mcp_server.py', "if now - c['began'] > self.keep]", 'if False]', 'test_mcp_server.py', 'cases are never forgotten'),
    ('mcp_server.py', "case = self.cases.get(str(arguments.get('case_id')))", 'case = next(iter(self.cases.values()), None)', 'test_mcp_server.py', 'a call is answered with whatever case there is'),
    ('mcp_server.py', "streamable_http_path='/%s/mcp' % check_key(key)", "streamable_http_path='/mcp'", 'test_mcp_server.py', 'the connector answers without its key'),
    ('pages.py', "e(case), e(headline), e(text), more, ", "e(case), e(headline), text, more, ", 'test_mcp_server.py', 'a name is written into the page of a case as it comes'),
    ('mcp_server.py', "image=case['thumb'] if self.show_image else None", "image=case['thumb']", 'test_mcp_server.py', 'a copy of the image goes through Claude on the card, unasked'),
    ('mcp_view.py', ".replace('<', '\\\\u003c')", '', 'test_mcp_server.py', 'a name ends the script of the page in the conversation'),
    ('mcp_server.py', "anywhere = dict(HEADERS, **{'Access-Control-Allow-Origin': '*'})", 'anywhere = dict(HEADERS)', 'test_mcp_server.py', 'the button in the conversation may not send its image'),
    ('mcp_server.py', 'threading.Thread(target=desk.tidy, args=(stop,), daemon=True).start()', 'pass', 'test_mcp_server.py',
     'an image stays with the connector until somebody calls again'),
    # the page for a phone
    ('phone.py', "case['result'], case['error'], case['image'] = result, error, None", "case['result'], case['error'], case['image'] = result, error, image",
     'test_phone.py', 'the image is kept after it has been read'),
    ('phone.py', "if k not in ('messages', 'raw')}", 'if k not in ()}', 'test_phone.py', 'the conversation, which holds the image, is kept'),
    ('phone.py', '    httpd.service_actions = cases.tidy ', '    cases.tidy ', 'test_phone.py', 'a case stays until somebody opens the page again, whatever the page promises'),
    ('phone.py', "            except Exception as failed:", "            except ZeroDivisionError as failed:", 'test_phone.py', 'a case the agent fails on stops the reading of all that follow'),
    ('phone.py', "            if self.where() != home + '/':\n                return self.answer(404, 'Not found.')\n", '', 'test_phone.py', 'an image is taken in without the key'),
    ('phone.py', "elif path.startswith(home + '/case/'):", "elif '/case/' in path:", 'test_phone.py', 'a result is shown without the key'),
    ('phone.py', 'check_key(key, 16 if through else 8)', 'key', 'test_phone.py', 'a key that can be guessed is accepted'),
    ('phone.py', "'The image could not be read', case['error'], label", "'The image could not be read', '', label", 'test_phone.py', 'a failed case does not say why'),
    # what the model wrote, under the result card
    ('phone.py', "+ conversation_card(case['said'], called=self.called) + another), True", "+ another), True", 'test_phone.py', 'the page does not show what the model wrote'),
    ('display.py', "c['text'] if c['type'] == 'text' else IMAGE_SHOWN for c in m['content']", "c.get('text', c.get('image')) for c in m['content']",
     'test_display.py', 'the image is kept with the conversation'),
    ('display.py', "' mgt-code' if code else '', e(text))", "' mgt-code' if code else '', text)", 'test_display.py', "what the model wrote in its turns is written into the page as it comes"),
    ('display.py', "%s</details>' % (e(label), words(text, code))", "%s</details>' % (label, words(text, code))", 'test_display.py', 'the name a model gave a call is written into the page as it comes'),
    ('display.py', "raw=raw[turn - 1] if turn <= len(raw) else ''", "raw=raw[0] if raw else ''", 'test_display.py', 'every turn shows the words of the first'),
    ('display.py', "+ str(a.get('reason', '')), False)", "+ '', False)", 'test_display.py', 'the reason of the decision is left out'),
    ('display.py', "said += [fold('Its reasoning', s['reasoning'])] if s['reasoning'] else []", 'said += []', 'test_display.py', 'the reasoning of the model is left out'),
    ('display.py', "steps.append(dict(who='tool', name=m['name'], answer=json.loads(m['content'])))", "pass", 'test_display.py', 'what the tools answered is left out'),
    # the app that runs on the phone itself
    ('offline.py', "setattr(parent, name, Mask(layer.p, not isinstance(layer, dropout.Dropout)))", 'pass', 'test_offline.py',
     'dropout is exported as the layer, which the runtime switches off: every pass agrees'),
    ('offline.py', "named[name] + torch.randn_like(named[name]) * getattr(self, 'std_%d' % i)", 'named[name]', 'test_offline.py', 'the weights are exported at their trained values, without their spread'),
    ('offline.py', 'entry[1] if len(entry) == 2 else entry[-1].rsqrt()', 'entry[1]', 'test_offline.py', "a posterior's h is taken for the spread of its weights"),
    ('offline.py', 'narrow, wide = (sd[1] < 0.7 * sd[0] - 1e-4).any(), (sd[1] > sd[0] / 0.7 + 1e-4).any()', 'narrow, wide = False, False', 'test_offline.py',
     'a file whose passes all agree is taken for the network'),
    ('offline.py', '        if np.abs(there - here).max() > 1e-3:', '        if False:', 'test_offline.py', 'the file of another network is taken for this one'),
    ('offline.py', 'if own.shape != x.shape or np.abs(own - x).max() > 1e-3:', 'if False:', 'test_offline.py', 'the phone prepares images otherwise than the tool was validated on'),
    ('offline.py', "action = 'refer' if 'refer' in verdicts.values() else 'report'", "action = 'report'", 'test_offline.py', 'the rule alone reports a case outside its limits'),
    ('offline.py', '    if not tool.validated:\n        raise', '    if False:\n        raise', 'test_offline.py', 'limits set by hand decide alone'),
    ('agent.py', 'return upright(image)', 'return image', 'test_offline.py', "validated on photographs lying on their side, which the phone turns upright"),
    ('offline.py', "if hashlib.sha512(data).hexdigest() != RUNTIME['sha512']:", 'if False:', 'test_offline.py', 'any archive is taken for the runtime'),
    ('offline.py', "twin.predict, twin.limits, twin.known = runner, None, None", "twin, twin.predict = tool, runner", 'test_offline.py', "the export replaces the tool's own limits and network"),
    ('phone.py', 'check_key(key, 16 if through else 8)', 'check_key(key, 8)', 'test_phone.py', 'a page on the internet has a short lock'),
    ('phone.py', "'127.0.0.1' if online or public_url else '0.0.0.0'", "'0.0.0.0'", 'test_phone.py', 'a page on the internet is open to the network beside it too, without https'),
    ('phone.py', 'elsewhere = agent.see_image and host is not None and host not in THIS_MACHINE', 'elsewhere = False', 'test_phone.py',
     'the page keeps quiet about a language model on another machine that is shown the image'),
    ('phone.py', '(FAR % (through, round(keep / 60)) if through else NEAR)', 'NEAR', 'test_phone.py', 'the page says that an image stays near by when it goes over the internet'),
    ('phone.py', "if public_url and not public_url.startswith('https://'):", 'if False:', 'test_phone.py', 'a page on the internet without https'),
    ('phone.py', 'signal.signal(signal.SIGTERM, interrupted) if in_charge else None', 'signal.getsignal(signal.SIGTERM) if in_charge else None', 'test_tunnel.py',
     'a page stopped from outside leaves its tunnel open'),
    ('phone.py', '        httpd.shutdown()', '        pass', 'test_phone.py', 'the page runs on after its tunnel has closed, and nobody is told'),
    ('phone.py', "                    case['said'] = said                                          # its page shows it", "                    said                                                         # its page shows it",
     'test_phone.py', 'the page keeps quiet while the model is at work'),
    ('agent.py', """                if on_turn:
                    on_turn(look + messages, raw)
                if done:""", """                if done:""", 'test_agent.py', 'what a tool answered is not told to whoever shows the case'),
    ('agent.py', "done, tried = decision is not None or tried or not self.second_try, True", "done = decision is not None or not self.second_try", 'test_agent.py',
     'the model is handed back its decision for as long as it likes'),
    ('agent.py', "+ ([AGAIN] if self.second_try else [])", "", 'test_agent.py', 'results with and without a second try are mixed into one file'),
    ('llm.py', "m['reasoning_content'] = m['reasoning'] ", "pass ", 'test_llm.py', 'llama.cpp is not given back what the model reasoned before a call'),
    ('llm.py', "error.read(500).decode('utf-8', 'replace')", "''", 'test_llm.py', 'the server of the language model refuses and nobody learns why'),
    ('cli.py', "            server.there()  ", "            pass  ", 'test_llm.py', 'a language model that is not there is noticed at the first case only'),
    ('tunnel.py', 'self.news.wait_for(lambda: self.ended or (self.address and self.connected), self.wait)', 'self.news.wait_for(lambda: self.ended or self.address, self.wait)', 'test_tunnel.py',
     'an address is given that cannot be reached yet'),
    ('tunnel.py', "r'https://[a-z0-9]+(?:-[a-z0-9]+)+", "r'https://[a-z0-9-]+", 'test_tunnel.py', "Cloudflare's own service is taken for the address of the page"),
    ('tunnel.py', """            self.close()
            raise
""", """            raise
""", 'test_tunnel.py', 'a tunnel that did not come about is left behind'),
    ('offline.py', "png=base64.b64encode(buffer.getvalue()).decode('ascii')", "png=base64.b64encode(buffer.getvalue()).decode('ascii'), id='v0.png'", 'test_offline.py',
     'more than the made-up images goes into the examples of the app'),
    ('offline.py', "whole['parts'].append('%s.part%03d' % (path.name, len(whole['parts'])))", "whole['parts'].insert(0, '%s.part%03d' % (path.name, len(whole['parts'])))", 'test_offline.py',
     'the parts of a large network are named in another order than they are cut'),
    ('web/core.js', "if (limits[0] !== null && high <= limits[0]) out = 'absent';", "if (limits[0] !== null && low <= limits[0]) out = 'absent';", 'test_offline.py', 'the phone rules out by the low end'),
    ('web/core.js', "const refer = Object.values(verdicts).includes('refer');", 'const refer = false;', 'test_offline.py', 'the phone reports a case outside its limits'),
    ('web/core.js', 'const ends = by === \'interval\' ? [low, high] : [p, p];', 'const ends = [p, p];', 'test_offline.py', 'the phone holds the probability against limits set by the interval'),
    ('web/core.js', "const p = recalibrate(raw.p, how.recalibration), low = recalibrate(raw.low, how.recalibration), high = recalibrate(raw.high, how.recalibration);",
     'const p = raw.p, low = raw.low, high = raw.high;', 'test_offline.py', 'the phone leaves the recalibration out'),
    ('web/core.js', "if (by === 'interval' && limits.samples !== samples.length) {", 'if (false) {', 'test_offline.py', 'the phone holds an interval of other passes against the limits'),
    ('web/core.js', "row.some(v => !(v >= 0 && v <= 1))", 'false', 'test_offline.py', 'the phone takes logits for probabilities'),
    ('web/core.js', 'Math.max(0, 1 - Math.abs((j - centre + 0.5) / support))', 'Math.max(0, 1 - Math.abs((j - centre) / support))', 'test_offline.py', 'the phone resizes half a pixel off'),
    ('web/core.js', "(rgba[at] * 19595 + rgba[at + 1] * 38470 + rgba[at + 2] * 7471 + 32768) >>> 16", 'rgba[at + 1]', 'test_offline.py', 'the phone takes the green channel for grey'),
    ('web/core.js', "if (agree && n > 1 && Math.pow(one.mode, n - 1) < 1e-6) return", 'if (false) return', 'test_offline.py', 'a phone whose runtime froze the randomness reads on'),
    ('web/core.js', "if (agree && n > 1 && Math.pow(one.mode, n - 1) < 1e-6) return", 'if (agree && n > 1) return', 'test_offline.py',
     'a phone is refused for passes that agree by chance'),
    ('web/core.js', "if (Math.abs(sum - one.sum) > 1e-4 * x.length) return", 'if (false) return', 'test_offline.py', 'a phone that changes pixels between the ones looked at reads on'),
    ('web/core.js', "if (!same(result, expected, 1e-9)) return", 'if (false) return', 'test_offline.py', "a phone with another rule than the export's reads on"),
    ('web/core.js', "if (Math.abs(x[one.at[i]] - one.values[i]) > 1e-4) return", 'if (false) return', 'test_offline.py', 'a phone that prepares images differently reads on'),
    # the same draws for every case, and the images a tool knows
    ('offline.py', "twin.predict, twin.limits, twin.known = runner, None, None", "twin.predict, twin.limits = runner, None", 'test_offline.py', 'the export stops at a tool with known images'),
    ('torch_tools.py', 'torch.manual_seed(seed + s)', 'torch.manual_seed(seed)', 'test_torch.py', 'with a seed every pass draws the same weights'),
    ('torch_tools.py', 'if seed is None else random_numbers_put_back():', 'if True else random_numbers_put_back():', 'test_torch.py', "a seed changes the program's other random numbers"),
    ('torch_tools.py', 'None if self.seed is None else self.seed + i * self.samples)', 'self.seed)', 'test_torch.py', 'the members of an ensemble draw the same random numbers'),
    ('torch_tools.py', 'None if self.seed is None else self.seed + i * self.samples)', 'None)', 'test_torch.py', 'the seed is not used: a case read twice gets two answers'),
    ('torch_tools.py', '                for hook in hooks:\n                    hook.remove()\n        if not seen', '                pass\n        if not seen', 'test_torch.py', 'every look leaves a hook on the network'),
    ('torch_tools.py', 'seen[:] = inputs[:1] ', 'seen[:] = seen or inputs[:1] ', 'test_torch.py', 'the features are what the first layer reads'),
    ('torch_tools.py', 'hooks = [m.register_forward_pre_hook(note) for m in layers]', 'hooks = [layers[-1].register_forward_pre_hook(note)]', 'test_torch.py',
     'the features are those of the layer the network defines last, whichever runs last'),
    ('torch_tools.py', '                GaussianWeights.drawing = False\n', '', 'test_torch.py', 'the features are those of weights drawn at random'),
    ('torch_tools.py', 'with AT_WORK, reading(network):', 'with AT_WORK:', 'test_torch.py', 'features are dropped at random before the case is compared'),
    ('torch_tools.py', 'size = size if self.seed is None or self.alike(x[::max(1, len(x) // 8)][:8]) else 1', 'pass', 'test_torch.py', 'limits are set on other draws than the cases meet'),
    ('torch_tools.py', 'x[::max(1, len(x) // 8)][:8]', 'x[:8]', 'test_torch.py', 'the clear cases at the head of a table speak for all of them'),
    ('torch_tools.py', '        if self.mc_dropout:\n            return False\n', '', 'test_torch.py', 'dropout is tried on a few cases, and on clear ones it looks as if nothing were drawn'),
    ('tool.py', '    except Exception:                                            # damaged notes', '    except KeyError:  # damaged notes', 'test_agent.py',
     'a photograph with a damaged note of its camera ends the run'),
    ('torch_tools.py', '.std(1).mean()', '.std((0, 1)).mean()', 'test_torch.py', 'members that disagree hide that each case meets other draws'),
    ('tool.py', 'self.predict.look(upright(case[self.input]))', 'self.predict.look(case[self.input])', 'test_known.py', 'a photograph is read lying on its side where known images are asked for'),
    ('tool.py', 'self.predict(upright(case[self.input]))', 'self.predict(case[self.input])', 'test_agent.py', 'limits are set on photographs lying on their side, which the agent turns upright'),
    ('tool.py', 'self.predict.features(upright(case[self.input]))', 'self.predict.features(case[self.input])', 'test_known.py', 'the known photographs lie on their side'),
    ('agent.py', "else upright(case['image'])", "else case['image']", 'test_agent.py', 'a tool of another make gets a photograph lying on its side'),
    ('tool.py', "if seed is None or not hasattr(device, 'type') else", 'if seed is None else', 'test_tool.py', "a predictor of one's own with a seed cannot get limits"),
    ('cli.py', '        if theirs != tool.draws:', '        if False:', 'test_cli.py', 'limits set on other draws are given out as those of the card'),
    ('cli.py', '    if path == Path(results) or first and not first.startswith(', '    if False and not first.startswith(', 'test_cli.py', 'the scores are written over the table of the cases'),
    ('cli.py', '    scores_of(a.out) ', '    pass ', 'test_cli.py', 'after hours of reading: the scores have no place'),
    ('torch_tools.py', 'AT_WORK = threading.RLock()', 'AT_WORK = contextlib.nullcontext()', 'test_torch.py', 'two cases at once: drawn weights stay as the trained ones'),
    ('torch_tools.py', 'with AT_WORK, torch.no_grad(), ', 'with torch.no_grad(), ', 'test_torch.py', 'two calls of mc_passes at once: drawn weights stay as the trained ones'),
    ('torch_tools.py', "eight_bits(image).convert('RGB')", "image.convert('RGB')", 'test_torch.py', 'an image of 16 bits is read as a white one'),
    ('torch_tools.py', "mc_passes(network, x, 1, self.autocast, 'none', seed=0)", "mc_passes(network, x, 1, self.autocast, 'none')", 'test_torch.py',
     'the features of a network that draws in its own way change from one reading to the next'),
    ('cards.py', "card.get('device'), card.get('seed'))", "card.get('device'))", 'test_cards.py', "the card's seed is not used"),
    ('tool.py', 'version=self.version, **(self.draws if draws else {}))', 'version=self.version)', 'test_tool.py',
     'limits of other draws are accepted'),
    ('cards.py', "if card.get('refused', known.refused) != known.refused:", 'if False:', 'test_cards.py', 'another share on the card changes nothing, and nobody is told'),
    ('cards.py', "    elif load_limits and card.get('known'):", '    elif False:', 'test_cards.py', 'the check for strange images is off, and nobody is told'),
    ('cards.py', 'if load_limits and Path(known_path(card)).exists():', 'if False:', 'test_cards.py', 'the known images next to the card are not used'),
    ('known.py', 'alike[who[at][:, None] == who[None]] = -1', 'pass', 'test_known.py', 'every known image vouches for itself: the limit is 0'),
    ('known.py', 'alike[who[at][:, None] == who[None]] = -1', 'alike[np.arange(len(at)), at] = -1', 'test_known.py', 'two images of one person vouch for each other'),
    ('known.py', 'far.append(1 - alike.max(1))', 'far.append(1 - alike.mean(1))', 'test_known.py', 'the limit is set on another distance than cases are measured by'),
    ('known.py', 'np.ceil((n + 1) * (1 - refused) - 1e-9)', 'np.ceil(n * (1 - refused) - 1e-9)', 'test_known.py', 'the new image is not counted: more of the usual ones are refused than was said'),
    ('known.py', 'return not self.distance(features) <= self.limit', 'return self.distance(features) > self.limit', 'test_known.py', 'an image whose features are no numbers is a known one'),
    ('known.py', 'return v / np.linalg.norm(v, axis=1, keepdims=True)', 'return v', 'test_known.py', 'the length of the features counts'),
    ('tool.py', "verdicts[finding] = 'refer' if strange else None", 'verdicts[finding] = None', 'test_known.py', 'a case unlike all known images goes out by its probability'),
    ('tool.py', 'if known.made_from != self.made_from(draws=False):', 'if False:', 'test_known.py', 'known images read by other weights are accepted'),
    ('tool.py', 'return self.look(case, check=False)[0]', 'return self.look(case)[0]', 'test_known.py', 'new limits need features that nobody looks at'),
    ('tool.py', 'elif check and features is None:', 'elif False:', 'test_known.py', 'samples without features pass unchecked, or fail without a word of why'),
    ('tool.py', "people.append(case.get('person'))", 'people.append(None)', 'test_known.py', 'who an image is from is not asked'),
    ('tool.py', '{} if self.known is None else dict(known=self.known.describe())', '{}', 'test_known.py', 'results with and without the check are mixed into one file'),
    ('agent.py', '    if strange:  ', '    if False:  ', 'test_agent.py', 'the guard does not say that the case is a strange one'),
    ('agent.py', 'any(UNLIKE in a for a in answers.values())', 'False', 'test_known.py', "the guard is not told of the tool's doubt"),
    ('calibration.py', "decide(*ends(case, by), limits[by]) != 'refer'", "decide(*ends(case, 'probability'), limits[by]) != 'refer'", 'test_calibration.py', 'the share of the interval is that of the probability'),
    ('calibration.py', 'every = {by: every[by] & decided[by] for by in modes}', 'every = decided', 'test_calibration.py', 'a case counts as decided when its last finding is'),
    ('cli.py', "and not path.name.startswith('.')", '', 'test_cli.py', 'hidden files are read as images'),
    ('cli.py', "tool.card.get('refused', REFUSED) if a.refused is None else a.refused", 'REFUSED', 'test_cli.py', 'the share on the card and on the command line is not used'),
    ('cli.py', "100 * one['decided'][by], ", "one['decided'][by], ", 'test_cli.py', 'a share is printed as if it were per cent'),
    ('cli.py', "tool = tool_from_card(a.card, load_limits=False)             # known images", "tool = tool_from_card(a.card)             # known images", 'test_cli.py',
     'known images of older weights cannot be made again'),
    ('known.py', 'one = one_per_person(who)', 'one = np.arange(len(who))', 'test_known.py', 'the series of one unusual person sets the limit for everybody'),
    ('tool.py', "(self.samples(case), None) if self.known is None else self.look(case)", "self.look(case, check=self.known is not None)", 'test_tool.py', "a tool's own way to its samples is passed by"),
    ('tool.py', "if k != 'decided'} for finding, one in", "} for finding, one in", 'test_tool.py', 'a share that decides nothing gives a run another name'),
    ('tool.py', "        self.need_version('limits')\n        with open(path, encoding", "        with open(path, encoding", 'test_tool.py', 'limits of other weights are taken, and nobody is told'),
    ('agent.py', "if c['name'] not in answers: ", "if True: ", 'test_agent.py', 'a model that asks again gets a referral out of the way'),
    ('llm.py', '        if UNLIKE in answer:', '        if False:', 'test_llm.py', 'the stand-in gives a wrong reason for a strange case'),
    # what is sent, and by which way
    ('llm.py', "here = urlsplit(getattr(request, 'full_url', request)).hostname in THIS_MACHINE", 'here = False', 'test_llm.py', 'the image for a model on this machine goes to the proxy of the network'),
    ('agent.py', "eight_bits(as_image(case['image'])).convert('RGB')", "as_image(case['image']).convert('RGB')", 'test_agent.py', 'the model is shown a white image in the place of one of 16 bits'),
    ('agent.py', 'turned = upright(opened)', 'turned = opened', 'test_agent.py', 'a file is read lying on its side, and the page reads it upright'),
    ('display.py', "    if image.mode[0] in 'IF':", '    if False:', 'test_display.py', 'the small copy of an image of 16 bits is all white'),
    ('pages.py', ', formats=FORMATS)', ')', 'test_phone.py', 'another program is started on what a stranger sent'),
    ('pages.py', "  file.value = ''; ", '  ', 'test_phone.py', 'an image that could not be sent cannot be chosen again'),
    ('pages.py', "throw answer.status < 500 && ", 'throw ', 'test_phone.py', "the words of a tunnel are shown as the page's own"),
    ('phone.py', '            eight_bits(image)', '            pass', 'test_phone.py', 'an image the model cannot be shown is refused only after the wait'),
    ('phone.py', "for one in [host] + ['127.0.0.1'] * (host == '0.0.0.0' and bool(online or public_url)):", 'for one in [host]:', 'test_phone.py',
     'the internet is led to another program of this machine'),
    ('cli.py', '            check(a.host, a.port, a.key, a.online, a.public_url)', '            pass', 'test_phone.py', 'a wrong address is noticed when the model is loaded'),
    ('phone.py', 'def log_message(self, *args):', 'def log_nothing(self, *args):', 'test_phone.py', 'every address is written to the terminal, with its key and its case'),
    ('phone.py', '        with self.opening:', '        with threading.Lock():', 'test_phone.py', 'photographs that arrive together are unfolded together, and fill the memory'),
    ('phone.py', 'max_cases=100, clock=time.time', 'max_cases=100, clock=time.monotonic', 'test_phone.py', 'a case outlives its hour by the night in which the machine slept'),
    ('mcp_server.py', 'max_cases=100, clock=time.time', 'max_cases=100, clock=time.monotonic', 'test_mcp_server.py', "a case of Claude's outlives its hour by the night in which the machine slept"),
    ('phone.py', "if public_url and re.search('[/?#].', public_url[len('https://'):]):", 'if False:', 'test_phone.py', 'an address with a path is taken, and no result is found behind it'),
    ('pages.py', '.status < 500) return location.reload();', '.status) return location.reload();', 'test_phone.py', 'a page that waits ends on the error page of a tunnel that was away for a moment'),
    ('pages.py', "This page keeps asking.';\n  again();", "This page keeps asking.';", 'test_phone.py', 'a page that waits says that it keeps asking, and does not'),
    ('torch_tools.py', 'with AT_WORK, reading(m, self.mc_dropout):', 'with AT_WORK:', 'test_torch.py', 'a second tool on the same network takes the intervals of the first away'),
    ('torch_tools.py', '            m.training = training', '            pass', 'test_torch.py', 'a reading in the middle of a training switches its dropout off'),
    ('torch_tools.py', "getattr(self.models[0], '_orig_mod', self.models[0])", 'self.models[0]', 'test_torch.py', 'a compiled network cannot tell which images it knows'),
    ('tool.py', "(case.get('features') or {}).get(self.name) if check and given is not None else None", "(case.get('features') or {}).get(self.name)", 'test_tool.py',
     'a field that is called features breaks a tool'),
    ('tool.py', 'dict(seed=seed, device=device.type)', 'dict(seed=seed)', 'test_tool.py', 'limits of a seed are taken where the same seed draws other weights'),
    ('tool.py', 'refused, self.made_from(draws=False))', 'refused, self.made_from())', 'test_known.py', 'known images are refused where the seed draws other weights, which they do not depend on'),
    ('calibration.py', '    people = named(people)\n', '', 'test_calibration.py', 'a case without a name stops the calibration'),
    ('cli.py', 'np.array(y), named(people)', 'np.array(y), None if None in people else people', 'test_cli.py', 'one empty cell makes the calibration forget who the others are'),
    ('offline.py', '        if predict.mc_dropout:\n', '        if False:\n', 'test_offline.py', 'the phone draws nothing because a second tool uses the network'),
    ('cli.py', 'require_validated=a.require_validated, second_try=a.second_try,', 'require_validated=False, second_try=a.second_try,', 'test_phone.py', '--require-validated does nothing'),
    ('cli.py', 'a.key, a.online, a.public_url)\n    except NoTunnel', 'a.key, a.online)\n    except NoTunnel', 'test_phone.py', '--public-url does nothing'),
    ('../../examples/fundus/fundus.py', "    square.save(buffer, 'JPEG', quality=95)", "    square.save(buffer, 'PNG')", 'test_fundus.py', 'photographs are read that were not stored as those of the validation'),
    ('../../examples/fundus/fundus.py', '.resize((256, 256), Image.LANCZOS)', '.resize((256, 256), Image.BILINEAR)', 'test_fundus.py', 'photographs are made smaller by another filter than those of the validation'),
    ('agent.py', '                                     R.unexplained(seen, verdicts, self.mild))', '                                     ())', 'test_report.py', 'what the model saw before the number does not count once it gives in to the number'),
    ('report.py', "return [s['sign'] for s in seen if s['clear'] and s['sign'] not in mild]", "return [s['sign'] for s in seen if s['sign'] not in mild]", 'test_report.py', 'a lesion it was not sure of sends a case to a doctor'),
    ('report.py', "return [s['sign'] for s in seen if s['clear'] and s['sign'] not in mild]", "return [s['sign'] for s in seen if s['clear']]", 'test_report.py', 'a few microaneurysms send every case to a doctor'),
    ('agent.py', "modality, ' '.join(told + [R.again(seen, bool(told))]))", "modality, ' '.join(told + [R.again([], bool(told))]))", 'test_report.py', 'the model decides without its own notes'),
    ('report.py', "    said += ['a number that was not measured: %s' % n for n in unmeasured(text, findings, also)]\n", '', 'test_report.py', 'a report quotes numbers nobody measured'),
    ('report.py', "    said += ['a lesion that was not noted: %s' % name for name in names_in(text, signs) if name not in known]\n", '', 'test_report.py', 'a report names lesions the model never noted'),
    ('report.py', "        return ['the number says nothing about an image like this one']\n", '        pass\n', 'test_report.py', 'a number that means nothing may be called sure'),
    ('report.py', "    elif any(f['verdict'] not in ('present', 'absent') for f in findings) and any(", '    elif False and any(', 'test_report.py', 'a report calls certain what the limits do not'),
    ('agent.py', '(dict(unlike=True) if UNLIKE in answers[tool.name] else {})', '{}', 'test_report.py', 'the report does not know that the image is of another kind'),
    ('uncertainty.py', 's.var(0, ddof=1)', 's.var(0)', 'test_report.py', 'the variance is too small'),
    ('llm.py', 'chat_template_kwargs=dict(enable_thinking=False), reasoning_budget_tokens=0)', 'chat_template_kwargs=dict(enable_thinking=False))', 'test_report.py', 'the look is lost in reasoning'),
    ('display.py', "        if one['faults']:\n", '        if False:\n', 'test_report.py', 'a part the program wrote passes for the words of the model'),
    ('display.py', "and result['findings_present'] and result['seen'] == []:", 'and False:', 'test_report.py', 'a model that saw nothing is said to agree with the number'),
    ('install.py', 'if part.stat().st_size != size or checksum(part) != sha256:', 'if part.stat().st_size != size:', 'test_install.py', 'a file with another checksum is installed'),
    ('install.py', 'if have and answer.status != 206:', 'if False:', 'test_install.py', 'a whole file is appended to the half that was there'),
    ('install.py', 'if now and have and now[0] == have[0]:', 'if False:', 'test_install.py', 'Update installs the version that is there already'),
    ('install.py', "t.extractall(folder, filter='data')", "t.extractall(folder, filter='fully_trusted')", 'test_install.py', 'an archive may write outside its folder'),
    ('install.py', 'os.O_TRUNC, 0o600)', 'os.O_TRUNC, 0o644)', 'test_install.py', 'other users of the laptop can read the key of the page'),
    ('install.py', '    if one is None:\n        raise Busy(', '    if False:\n        raise Busy(', 'test_install.py', 'two installs work in one folder'),
    ('install.py', '        with take_over(home):\n', '        with one:\n', 'test_install.py', 'a click starts the app while its files are replaced'),
    ('install.py', 'if a.from_page and not isinstance(problem, Busy) and', 'if False and', 'test_install.py', 'an update that fails leaves no app running'),
    ('install.py', '        if own.is_file():                                        # a classifier of their own, named with `app --tool`: it is kept\n            return python, own\n', '', 'test_install.py', "an update takes one's own classifier out"),
    ('app.py', "'--host', '127.0.0.1'", "'--host', '0.0.0.0'", 'test_app.py', 'MedGemma answers the whole network'),
    ('app.py', "'--no-ui', '--offline'", "'--no-ui'", 'test_app.py', 'llama.cpp may go to the internet'),
    ('app.py', "server(agent, '127.0.0.1', port,", "server(agent, '0.0.0.0', port,", 'test_app.py', 'the page answers the whole network'),
    ('app.py', 'if owner and not alive(owner):', 'if False:', 'test_app.py', 'the app goes on after its icon has ended'),
    ('app.py', '        medgemma.close()\n', '', 'test_app.py', 'MedGemma stays in the memory after the end'),
    ('app.py', 'return [e(line) for line in lines]', 'return [line for line in lines]', 'test_app.py', 'a note of a card can bring its own HTML'),
    ('app.py', 'if not updating or updating[-1].poll() is not None:', 'if True:', 'test_app.py', 'Update pressed twice installs twice at once'),
    ('app.py', '            tools_of(card)                                       # before it is kept: one that cannot be used would stop every later start\n', '            pass\n', 'test_app.py', 'a card that cannot be used is kept'),
    ('app.py', "    if other:\n        raise ValueError('a case of the app is an image;", "    if False:\n        raise ValueError('a case of the app is an image;", 'test_app.py', 'the app keeps a card whose tool reads no image'),
    ('install.py', 'if not ((new if where else folder) / name).is_file()]', 'if not (folder / name).is_file() and not (new / name).is_file()]', 'test_install.py', 'new weights go by old limits'),
    ('install.py', "            for name in WEIGHTS[1:]:                             # what was made for other weights\n                (folder / name).unlink(missing_ok=True)\n", '            pass\n', 'test_install.py', 'new weights are held to what the old ones know'),
    ('install.py', '        if eye or of_ours(home, own) is not None:\n', '        if eye or home in own.parents:\n', 'test_install.py', "one's own classifier goes because of the folder it is in"),
    ('install.py', '    end_left_behind(home)\n    if ended:\n', '    if ended:\n', 'test_install.py', 'a number stays that --stop would end, whoever has it by now'),
    ('install.py', 'if app is not None and app.exists():', 'if app is not None:', 'test_install.py', 'an app whose icon was moved is not started'),
    ('app.py', 'if (a.stop or a.tool) and busy():', 'if False:', 'test_app.py', 'a classifier named during an update is lost'),
    ('app.py', 'dict(settings, tool=str(card), environment=environment)', 'dict(settings, tool=str(card))', 'test_app.py', 'a card needs what was set in the terminal'),
    ('llm.py', 'timeout=self.patience', 'timeout=600', 'test_llm.py', 'an answer that takes a slow laptop longer than ten minutes ends the case'),
    ('phone.py', "self.since = 'began' if through else 'read'", "self.since = 'began'", 'test_phone.py', 'an image is forgotten while a slow laptop reads it'),
    ('phone.py', "self.since = 'began' if through else 'read'", "self.since = 'read'", 'test_phone.py', 'online an image that waits is kept for longer than the page promises'),
    ('phone.py', "case['said'], case['read'] = said, self.clock()", "case['said'] = said", 'test_phone.py', 'a report is never forgotten'),
    ('phone.py', '    def server_bind(self):', '    def another(self):', 'test_phone.py', 'the page opens only after the network has been asked for a name'),
    ('offline.py', '    return Server((host, port), ', '    return http.server.ThreadingHTTPServer((host, port), ', 'test_phone.py', 'the page of the folder opens only after the network has been asked for a name'),
    ('app.py', '            if cases.unread():', '            if False:', 'test_app.py', 'Update ends the app while an image is being read'),
    ('app.py', "'-lv', '1'", "'-lv', '2'", 'test_app.py', 'words about an image stay in a file'),
    ('app.py', '            lock = take_over(home) ', '            lock = None ', 'test_app.py', 'an app that is still loading keeps the classifier before'),
    ('app.py', "home / ('eye' if has_weights(home) else 'practice') / 'tool.yaml'", "home / 'eye' / 'tool.yaml'", 'test_app.py', 'the way back leads to a classifier that is not there'),
    ('install.py', 'shutil.copyfile(Path(where) / name, new / name)', 'os.link(Path(where) / name, new / name)', 'test_install.py', 'weights that are trained on change the app'),
    ('install.py', '                os.link(folder / WEIGHTS[0], new / WEIGHTS[0])', '                pass', 'test_install.py', 'the same line again fetches 1 GB again'),
    ('install.py', "            if not (new / '.cache' / 'huggingface' / 'download' / (WEIGHTS[0] + '.metadata')).is_file():", '            if False:', 'test_install.py', 'limits of other weights vouch for those that are there'),
    ('report.py', "        if not short or short not in known and re.match(r'(none|no|not|nothing)\\b|(normal|healthy|n a)$', short):", "        if not short or short == 'none':", 'test_report.py', '"no lesions" is taken for a lesion'),
    ('segment.py', 'labels[k], n = ndimage.label(mean[k] >= cut, structure=np.ones((3, 3)))', 'labels[k], n = ndimage.label(mean[k] >= cut)', 'test_segment.py', 'pixels that touch by a corner are two marks'),
    ('segment.py', 'ndimage.label(mean[k] >= cut,', 'ndimage.label(mean[k] > cut,', 'test_segment.py', 'a pixel at the cut is not marked'),
    ('segment.py', 'keep = index[pixels >= smallest]', 'keep = index', 'test_segment.py', 'marks smaller than the smallest are kept'),
    ('segment.py', 'low, high = np.quantile(each, [(1 - level) / 2, (1 + level) / 2], axis=0)', 'low, high = np.quantile(each, [0.0, 1.0], axis=0)', 'test_segment.py', 'the interval of a mark is the whole range of its passes'),
    ('segment.py', "p=float(each[:, j].mean())", "p=float(each[:, j].max())", 'test_segment.py', 'the probability of a mark is that of its surest pass'),
    ('segment.py', "truth[m['kind']][labels[m['kind']] == m['label']].any()", "truth[:, labels[m['kind']] == m['label']].any()", 'test_segment.py', 'a mark on a lesion of another kind counts as right'),
    ('segment.py', "    return mark['p'] if mark['low'] is None else mark['low']", "    return mark['p']", 'test_segment.py', 'certain goes by the probability of a mark, not by the low end of its interval'),
    ('segment.py', 'delta / worst.shape[1]) <= false_mark]', 'delta) <= false_mark]', 'test_segment.py', 'every kind of lesion takes the whole chance of wrong limits'),
    ('segment.py', 'wrong = (worst[:, k][:, None] >= GRID).sum(0)', 'wrong = (worst[:, k][:, None] > GRID).sum(0)', 'test_segment.py', 'a wrong mark at the limit itself is not counted'),
    ('segment.py', 'fine = GRID[C.upper_bound(wrong, len(worst), delta / worst.shape[1]) <= false_mark]', 'fine = GRID[wrong / len(worst) <= false_mark]', 'test_segment.py', 'limits of certain marks without a safety margin'),
    ('segment.py', '        if not ok:\n', '        if True:\n', 'test_segment.py', 'marks on a lesion count as wrong'),
    ('segment.py', 'bool(limit is not None and low_end(m) >= limit)', 'bool(limit is None or low_end(m) >= limit)', 'test_segment.py', 'a kind of lesion without a limit is certain'),
    ('segment.py', "        if self.limits and self.limits.get('samples') not in (None, len(maps)):", '        if False:', 'test_segment.py', 'the interval of a mark from other passes is held against the limits'),
    ('segment.py', '        if theirs != self.made_from(draws=False):', '        if False:', 'test_segment.py', 'limits of certain marks from other weights are accepted'),
    ('segment.py', 'left, top, width, height = box if box is not None else (0, 0) + size', 'left, top, width, height = (0, 0) + size', 'test_segment.py', 'the marks of a network that reads a part of the image are told as if it read all of it'),
    ('segment.py', 'pixels[around & (broken | certain)] = colours[k]', 'pixels[around] = colours[k]', 'test_segment.py', 'a mark that is not certain gets a whole line'),
    ('segment.py', 'return first, np.maximum(first + 1, -(-(np.arange(1, m + 1) * n) // m))', 'return first, first + 1', 'test_segment.py', 'a small mark is lost in a smaller picture'),
    ('segment.py', 'return (away > gap) & (away <= gap + width)', 'return (away > 0) & (away <= width)', 'test_segment.py', 'the line lies on the edge of the mark and hides what is beside it'),
    ('segment.py', '    first = True\n', '    first = False\n', 'test_segment.py', 'the classifier answers before the model was shown the marks'),
    ('segment.py', 'for m in mine[:self.told]]', 'for m in mine]', 'test_segment.py', 'the model is told every mark one by one'),
    ('segment.py', 'torch.sigmoid(z.float() - self.offset)', 'torch.sigmoid(z.float())', 'test_segment.py', 'the weight of lesion pixels in training stays in the probabilities'),
    ('segment.py', 'torch.manual_seed(self.seed + s)', 'torch.manual_seed(self.seed)', 'test_segment.py', 'every pass of the marking network draws the same weights'),
    ('segment.py', "cut=self.cut, smallest=self.smallest, **(self.draws if draws else {}))", 'cut=self.cut, smallest=self.smallest)', 'test_segment.py',
     "limits of the marks of one seed's networks are taken for those of another seed"),
    ('segment.py', 'if with_seed and with_seed != self.draws:', 'if with_seed and not self.draws:', 'test_segment.py',
     'limits of marks set with a seed are taken where the same seed draws other weights'),
    ('segment.py', "return {} if seed is None or not hasattr(device, 'type') else dict(seed=seed, device=device.type)", 'return {} if seed is None else dict(seed=seed)',
     'test_segment.py', 'limits of marks set on one kind of device are taken on another'),
    ('segment.py', "with_seed = {name: theirs.pop(name) for name in ('seed', 'device') if name in theirs}", 'with_seed = {}', 'test_segment.py',
     'limits of marks set with a seed are refused by the very tool that set them'),
    ('segment.py', "    if not np.isfinite(maps).all() or maps.min() < 0 or maps.max() > 1:", '    if False:', 'test_segment.py', 'logits are taken for probability maps'),
    ('agent.py', "                elif tool is not None and named(c) and [t.name for t in self.first if t.name not in answers]:", '                elif False:', 'test_segment.py', 'the classifier answers before the marks were asked for'),
    ('agent.py', "                elif tool is not None and named(c) and [name for name in show if name in pictures] and self.see_image:", '                elif False:', 'test_segment.py', 'the classifier answers in the turn of the marks, before the model saw them'),
    ('agent.py', "show += [tool.name] if tool.name not in answers else []", 'show += [tool.name]', 'test_segment.py', 'the picture is shown again each time the marks are asked for'),
    ('agent.py', "            schemas = [t.schema() for t in self.tools if t.name not in answers] + [DECISION]", '            pass', 'test_segment.py', 'the marking tool is offered again after its marks were looked at'),
    ('agent.py', "asked = [{'type': 'image', 'image': picture} for picture in pictures.values()]", 'asked = []', 'test_segment.py', 'the model is asked about the marks and not shown them'),
    ('agent.py', "                    look.append({'role': 'user', 'content': [{'type': 'text', 'text': R.MARK_AGAIN % R.listed(missing)}]})", '                    pass', 'test_segment.py', 'a model that forgot the marks is not told'),
    ('agent.py', "    kept = {k: v for k, v in result.items() if k != 'pictures'}", '    kept = dict(result)', 'test_segment.py', 'the picture of the marks is written into the results file'),
    ('agent.py', "    kept = {k: v for k, v in result.items() if k != 'pictures'}", '    kept = dict(result)', 'test_cli.py::test_the_whole_result_is_printed_with_the_marks_and_without_their_picture',
     'run --json ends in an error once something was marked'),
    ('cli.py', 'print(json.dumps(without_pixels(result), indent=1))', 'print(json.dumps(result, indent=1))', 'test_cli.py', 'the whole result is printed with its images, which are no text'),
    ('agent.py', '            if tool.name not in answers:\n                read = tool.read(case)', '            if True:\n                read = tool.read(case)', 'test_segment.py',
     'a marking tool that is asked again reads again, and may give other marks than the model was shown'),
    ('agent.py', "if c['name'] in wanted and named(c) else {", "if c['name'] in wanted else {", 'test_segment.py', 'marks asked for under the name of another case are given (report)'),
    ('agent.py', 'elif tool is not None and named(c) and tool.first:', 'elif tool is not None and tool.first:', 'test_segment.py', 'marks asked for under the name of another case are given'),
    ('agent.py', '        if len(self.first) > 1:', '        if False:', 'test_segment.py', 'two tools that mark are taken, and each picture is called the second image'),
    ('agent.py', "[R.again(seen, bool(told))]", "[R.again(seen)]", 'test_segment.py', 'the model is told that no tool had spoken when it noted the marks'),
    ('agent.py', "told = [R.NOTHING % name if not marks[name] else R.shown(", "told = [R.shown(", 'test_segment.py', 'the model that decides does not hear that a tool marked nothing'),
    ('agent.py', "if name in pictures else R.unshown(by_name[name], answers[name]) for name in marks]", "if name in pictures else R.NOTHING % name for name in marks]", 'test_segment.py',
     'a tool with marks and no picture is said to have marked nothing'),
    ('segment.py', '    if isinstance(value, np.ndarray) and value.dtype == np.uint8 and', '    if False and', 'test_segment.py', 'an image given as an array of pixels gets no picture of its marks'),
    ('segment.py', '            box = None                                           # a part of an image of unknown size', '            pass                                           # a part of an image of unknown size',
     'test_segment.py', 'the places of marks without a picture are worked out against the size of the map'),
    ('segment.py', '    picture = for_the_eye(image)', "    picture = image.convert('RGB')", 'test_segment.py', 'the picture of the marks in an image of 16 bits is all white'),
    ('segment.py', 'signs=self.signs, level=self.level, **self.draws)', 'signs=self.signs, level=self.level)', 'test_segment.py', 'a results file is gone on with under other draws of the marking network'),
    ('segment.py', "        if limits.get('level') not in (None, self.level):", '        if False:', 'test_segment.py', 'limits set on intervals of one level are held against those of another'),
    ('report.py', '                shares.append(value / 100)', '                shares.append(value)', 'test_segment.py', 'a share of the image that is a percentage already is taken for a fraction'),
    ('report.py', '            and (percent or x not in counts)]', '            and x not in counts]', 'test_segment.py', 'a count of marks may be quoted as a percentage'),
    ('segment.py', "        if None not in (limits.get('samples'), self.own_passes) and limits['samples'] != self.own_passes:", '        if False:', 'test_segment.py', 'limits set with other passes are taken'),
    ('segment.py', 'samples=passes if passes is not None else self.own_passes, level=self.level,', 'samples=passes, level=self.level,', 'test_segment.py', 'limits set without naming the passes do not say those of the network'),
    ('report.py', '            if not ((percent or off < 0.5) and any(', '            if not (any(', 'test_segment.py', 'a whole number that is a share in per cent passes for a count of marks'),
    ('report.py', '        percent = bool(sign) or (percent and bool(re.fullmatch(', '        percent = bool(sign) or (False and bool(re.fullmatch(', 'test_segment.py', 'the per cent sign of a range counts for its last number only'),
    ('report.py', "re.fullmatch(r'(?:-|–|—|to|and|or)\\s*', text[", "re.fullmatch(r'(?s).*', text[", 'test_segment.py', 'a per cent sign counts for every number before it'),
    ('report.py', '        elif isinstance(value, str):', '        elif False:', 'test_segment.py', 'a percentage the marking tool said in words may not be quoted'),
    ('display.py', "e('%s %% interval' % level if level else 'Interval')", "'95 % interval'", 'test_segment.py', 'the card calls every interval of the marks a 95 % interval'),
    ('display.py', "asked = ('look' if marked or parts[-1]", "asked = ('look' if m['content'] == R.SYSTEM or asked == 'look' and turn == 0 or marked or parts[-1]", 'test_segment.py',
     'a model that answers the request for the marks in words is shown as having looked'),
    ('display.py', "and not (isinstance(s['answer'], dict) and 'error' in s['answer'])}", '}', 'test_segment.py', 'an error of a tool counts as the answer of the classifier in the progress line'),
    ('segment.py', 'picture = None if image is None or not found else', 'picture = None if image is None else', 'test_segment.py', 'an image without a mark is shown again as one with marks'),
    ('report.py', "        wrong = faults(part, said[part], seen, findings, signs, also)", "        wrong = faults(part, said[part], seen, findings, signs)", 'test_segment.py', 'a report that quotes what the marking tool told is thrown away'),
    ('report.py', "            signs[name] = how or signs.get(name, '')", '            signs[name] = how', 'test_segment.py', 'a tool that marks lesions takes away how the classifier says they look'),
    ('display.py', "            marked = parts[-1].startswith(R.LOOK_MARKED.split('%')[0])", '            marked = False', 'test_segment.py', 'the look at the marks is shown as a look before any tool'),
    ('display.py', "e(R.capital(kind)), e(counted(mine))", "R.capital(kind), e(counted(mine))", 'test_segment.py', 'the name of a kind of lesion is written into the page as it comes'),
    ('display.py', "    n = n + 1 if marking and (n or marks) else n\n", '', 'test_segment.py', 'the page of an agent that marks first is one step behind'),
    ('llm.py', "first = not any(m['role'] == 'assistant' and not m.get('tool_calls') for m in messages)", "first = not any(m['role'] == 'assistant' for m in messages)", 'test_segment.py', 'the stand-in writes a report where it is to look at the marks'),
    ('cards.py', "        if limits.get('validated') and 'false_mark' in card and limits['allowed']['false_mark'] != card['false_mark']:", '        if False:', 'test_segment.py', 'limits for another share of false marks than the card names are used'),
    ('cards.py', "        how.update({k: made_from[k] for k in ('cut', 'smallest') if k in made_from and k not in card})", '        pass', 'test_segment.py',
     'a card cannot take the limits that were set with a cut chosen on validation images'),
    ('cards.py', "if k in made_from and k not in card})", "if k in made_from})", 'test_segment.py', 'the cut a card names gives way to that of the limits without a word'),
]


def copy_with(tmp_path, file=None, old=None, new=None):
    for folder in ('src', 'tests', 'examples', 'notebooks'):         # the package, its tests, and what the tests read
        shutil.copytree(os.path.join(ROOT, folder), tmp_path / folder, ignore=shutil.ignore_patterns('__pycache__', '*.egg-info', 'cases', '.ipynb_checkpoints', '*.npz'))
    for name in ('README.md', 'pyproject.toml', 'LICENSE', 'install.sh', 'install.ps1', 'laptop.txt'):
        shutil.copy(os.path.join(ROOT, name), tmp_path / name)
    if file:
        path = tmp_path / 'src' / 'medgemma_tools' / file
        text = path.read_text(encoding='utf-8')
        assert text.count(old) == 1, 'the text to change is not there (once): %s' % old
        path.write_text(text.replace(old, new), encoding='utf-8')


def suite_says(tmp_path, test_file):
    """('failed', 'passed' or 'lacking', what pytest wrote). lacking: nothing failed, but a test was skipped (for want of a package or a
    program, or on this system), and it may be the one that notices"""
    env = dict(os.environ, PYTHONPATH=str(tmp_path / 'src'), PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1')
    where = subprocess.run([sys.executable, '-c', 'import medgemma_tools; print(medgemma_tools.__file__)'], capture_output=True, text=True, encoding='utf-8', env=env)
    assert where.stdout.strip().startswith(str(tmp_path)), 'the copy is not the package that is imported: %s' % where.stdout
    done = subprocess.run([sys.executable, '-m', 'pytest', str(tmp_path / 'tests' / test_file), '-x', '-q', '-rs', '-p', 'no:cacheprovider'],
                          capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=900, env=env, cwd=str(tmp_path))
    lacking = re.search('^SKIPPED', done.stdout, re.M)
    if done.returncode == 0 or done.returncode == 5 and lacking:         # 5: every test of the file was skipped
        return 'lacking' if lacking else 'passed', done.stdout[-2000:]
    return 'failed', done.stdout[-2000:]


@pytest.mark.mutation
@pytest.mark.parametrize('test_file', sorted({m[3] for m in MUTANTS}))
def test_the_unchanged_copy_passes(tmp_path, test_file):
    # otherwise "the wrong version fails" could be the fault of the copying
    copy_with(tmp_path)
    said, output = suite_says(tmp_path, test_file)
    assert said != 'failed', output


@pytest.mark.mutation
@pytest.mark.parametrize('file, old, new, test_file, what', MUTANTS, ids=[m[4] for m in MUTANTS])
def test_a_wrong_version_is_caught(tmp_path, file, old, new, test_file, what):
    copy_with(tmp_path, file, old, new)
    said, output = suite_says(tmp_path, test_file)
    if said == 'lacking':
        pytest.skip('not all tests could run here, and those that did pass:\n' + output)
    assert said == 'failed', 'SURVIVED: %s. The tests pass on a version that %s.' % (what, what)
