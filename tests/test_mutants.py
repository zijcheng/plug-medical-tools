"""Deliberately wrong versions of the code that keeps a case from going out unread. Each must make the tests fail:
a test that still passes on the wrong version protects nothing.

Every wrong version is the package with one piece of text changed, in a copy; the test file named with it is run on the
copy. A few minutes in all:   pytest -m mutation      (or leave them out:   pytest -m "not mutation")
"""
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ASCII_SYSTEM = 'test_platform.py::test_text_files_are_utf8_whatever_the_systems_own_encoding'

ONE_CONTEXT = ("""        for _ in range(samples):
            if autocast is None:
                z = model(x)
            else:
                with autocast():
                    z = model(x)
            z = z.float()
            out.append(act(z[:, None] if z.dim() == 1 else z))
""", """        import contextlib
        with (autocast() if autocast else contextlib.nullcontext()):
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
    ('tool.py', "if limits.get('made_from') != self.made_from():", 'if False:', 'test_tool.py', 'limits of other weights are accepted'),
    ('tool.py', 'self.index = [labels.index(f) for f in self.findings]', 'self.index = list(range(len(self.findings)))', 'test_tool.py', 'after a meta-label is left out, the wrong outputs are read'),
    ('tool.py', "if self.limits and self.by == 'interval' and self.limits.get('samples') not in (None, len(samples)):", 'if False:', 'test_tool.py', 'an interval of other passes is held against the limits'),
    ('tool.py', 'if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:', 'if False:', 'test_tool.py', 'logits are taken for probabilities'),
    ('tool.py', "C.decide(*C.ends(f, self.by), how['limits'][self.by])", "C.decide(*C.ends(f, 'probability'), how['limits'][self.by])", 'test_tool.py', 'limits set by the interval are held against the probability'),
    ('agent.py', "if 'refer' in verdicts.values():", 'if False:', 'test_agent.py', 'the guard does not ask the rule'),
    ('agent.py', "if any((f in decision['findings_present']) != (v == 'present') for f, v in verdicts.items() if v is not None):", 'if False:', 'test_agent.py', 'the guard accepts a disagreement'),
    ('agent.py', "if action == 'report' and not (", 'if False and not (', 'test_agent.py', 'a finding placed in no list or in both is accepted'),
    ('agent.py', 'sorted(present + absent) == sorted(set(names))', 'set(present + absent) <= set(names)', 'test_agent.py', 'a finding that was not placed at all is accepted'),
    ('agent.py', "== case['id']:", "!= '':", 'test_agent.py', "another case's result is accepted"),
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
    ('cards.py', 'dict(checkpoint=checksum(checkpoint), samples=samples)', "dict(checkpoint='x', samples=samples)", 'test_cards.py', 'limits outlive the weights they were made for'),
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
    ('mcp_server.py', "check_decision(arguments, self.agent.findings), case['answers'], case['verdicts'])", "check_decision(arguments, self.agent.findings), case['answers'], {})",
     'test_mcp_server.py', 'the guard is not given the verdicts of the tools'),
    ('mcp_server.py', "if case['answers'] or case['result']:", 'if False:', 'test_mcp_server.py', 'another image is put under a reading that was made'),
    ('mcp_server.py', "show = self.show_image and not case['shown']", "show = not case['shown']", 'test_mcp_server.py', 'the image is sent to Claude without being asked to'),
    ('mcp_server.py', "case['image'] = None                                             # the picture", "pass                                             # the picture",
     'test_mcp_server.py', 'the image is kept after the decision'),
    ('pages.py', 'return ImageOps.exif_transpose(image)', 'return image', 'test_mcp_server.py', 'a photograph is read lying on its side'),
    ('mcp_server.py', "if now - c['began'] > self.keep]", 'if False]', 'test_mcp_server.py', 'cases are never forgotten'),
    ('mcp_server.py', "case = self.cases.get(str(arguments.get('case_id')))", 'case = next(iter(self.cases.values()), None)', 'test_mcp_server.py', 'a call is answered with whatever case there is'),
    ('mcp_server.py', "streamable_http_path='/%s/mcp' % check_key(key)", "streamable_http_path='/mcp'", 'test_mcp_server.py', 'the connector answers without its key'),
    ('pages.py', "e(case), e(headline), e(text), more)", "e(case), e(headline), text, more)", 'test_mcp_server.py', 'a name is written into the page of a case as it comes'),
    ('mcp_server.py', "image=case['thumb'] if self.show_image else None", "image=case['thumb']", 'test_mcp_server.py', 'a copy of the image goes through Claude on the card, unasked'),
    ('mcp_view.py', ".replace('<', '\\\\u003c')", '', 'test_mcp_server.py', 'a name ends the script of the page in the conversation'),
    ('mcp_server.py', "anywhere = dict(HEADERS, **{'Access-Control-Allow-Origin': '*'})", 'anywhere = dict(HEADERS)', 'test_mcp_server.py', 'the button in the conversation may not send its image'),
    # the page for a phone
    ('phone.py', "case['result'], case['error'], case['image'] = result, error, None", "case['result'], case['error'], case['image'] = result, error, image",
     'test_phone.py', 'the image is kept after it has been read'),
    ('phone.py', "if k not in ('messages', 'raw')}", 'if k not in ()}', 'test_phone.py', 'the conversation, which holds the image, is kept'),
    ('phone.py', "            except Exception as failed:", "            except ZeroDivisionError as failed:", 'test_phone.py', 'a case the agent fails on stops the reading of all that follow'),
    ('phone.py', "            if self.where() != home + '/':\n                return self.answer(404, 'Not found.')\n", '', 'test_phone.py', 'an image is taken in without the key'),
    ('phone.py', "elif path.startswith(home + '/case/'):", "elif '/case/' in path:", 'test_phone.py', 'a result is shown without the key'),
    ('phone.py', 'check_key(key, 8)', 'key', 'test_phone.py', 'a key that can be guessed is accepted'),
    ('phone.py', "'The image could not be read', case['error'], label", "'The image could not be read', '', label", 'test_phone.py', 'a failed case does not say why'),
    # what the model wrote, under the result card
    ('phone.py', "+ conversation_card(case['said']) + another), True", "+ another), True", 'test_phone.py', 'the page does not show what the model wrote'),
    ('display.py', "c['text'] if c['type'] == 'text' else IMAGE_SHOWN for c in m['content']", "c.get('text', c.get('image')) for c in m['content']",
     'test_display.py', 'the image is kept with the conversation'),
    ('display.py', "' mgt-code' if code else '', e(text))", "' mgt-code' if code else '', text)", 'test_display.py', "what the model wrote in its turns is written into the page as it comes"),
    ('display.py', "inner = '<div class=\"mgt-name\">%s answered</div>' % e(s['name'])", "inner = '<div class=\"mgt-name\">%s answered</div>' % s['name']",
     'test_display.py', 'the name a model gave a call is written into the page as it comes'),
    ('display.py', "raw=raw[turn - 1] if turn <= len(raw) else ''", "raw=raw[0] if raw else ''", 'test_display.py', 'every turn shows the words of the first'),
    ('display.py', "said += [part('Calls %s' % c['name'], as_json(c['arguments']), True) for c in s['calls']]", 'said += []', 'test_display.py', 'the calls of the model are left out'),
    ('display.py', "said = [part('Reasoning', s['reasoning'])] if s['reasoning'] else []", 'said = []', 'test_display.py', 'the reasoning of the model is left out'),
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
    ('offline.py', 'image = ImageOps.exif_transpose(as_image(image))', 'image = as_image(image)', 'test_offline.py', "validated on photographs lying on their side, which the phone turns upright"),
    ('offline.py', "if hashlib.sha512(data).hexdigest() != RUNTIME['sha512']:", 'if False:', 'test_offline.py', 'any archive is taken for the runtime'),
    ('offline.py', "twin.predict, twin.limits = runner, None", "twin, twin.predict = tool, runner", 'test_offline.py', "the export replaces the tool's own limits and network"),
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
]


def copy_with(tmp_path, file=None, old=None, new=None):
    for folder in ('src', 'tests', 'examples', 'notebooks'):         # the package, its tests, and what the tests read
        shutil.copytree(os.path.join(ROOT, folder), tmp_path / folder, ignore=shutil.ignore_patterns('__pycache__', '*.egg-info', 'cases', '.ipynb_checkpoints'))
    for name in ('README.md', 'pyproject.toml'):
        shutil.copy(os.path.join(ROOT, name), tmp_path / name)
    if file:
        path = tmp_path / 'src' / 'medgemma_tools' / file
        text = path.read_text(encoding='utf-8')
        assert text.count(old) == 1, 'the text to change is not there (once): %s' % old
        path.write_text(text.replace(old, new), encoding='utf-8')


def suite_passes(tmp_path, test_file):
    env = dict(os.environ, PYTHONPATH=str(tmp_path / 'src'), PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1')
    where = subprocess.run([sys.executable, '-c', 'import medgemma_tools; print(medgemma_tools.__file__)'], capture_output=True, text=True, encoding='utf-8', env=env)
    assert where.stdout.strip().startswith(str(tmp_path)), 'the copy is not the package that is imported: %s' % where.stdout
    done = subprocess.run([sys.executable, '-m', 'pytest', str(tmp_path / 'tests' / test_file), '-x', '-q', '-p', 'no:cacheprovider'],
                          capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=900, env=env, cwd=str(tmp_path))
    return done.returncode == 0, done.stdout[-2000:]


def needs_torch(test_file):
    if test_file.split('::')[0] in ('test_torch.py', 'test_devices.py', 'test_offline.py'):
        pytest.importorskip('torch')
    if test_file == 'test_offline.py':                           # skipped tests catch nothing: the wrong versions would all seem to survive
        pytest.importorskip('onnxruntime')
        pytest.importorskip('onnxscript')
        if shutil.which('node') is None:
            pytest.skip('node is not installed: the arithmetic of the phone is not run')


@pytest.mark.mutation
@pytest.mark.parametrize('test_file', sorted({m[3] for m in MUTANTS}))
def test_the_unchanged_copy_passes(tmp_path, test_file):
    # otherwise "the wrong version fails" could be the fault of the copying
    needs_torch(test_file)
    copy_with(tmp_path)
    passed, output = suite_passes(tmp_path, test_file)
    assert passed, output


@pytest.mark.mutation
@pytest.mark.parametrize('file, old, new, test_file, what', MUTANTS, ids=[m[4] for m in MUTANTS])
def test_a_wrong_version_is_caught(tmp_path, file, old, new, test_file, what):
    needs_torch(test_file)
    copy_with(tmp_path, file, old, new)
    passed, output = suite_passes(tmp_path, test_file)
    assert not passed, 'SURVIVED: %s. The tests pass on a version that %s.' % (what, what)
