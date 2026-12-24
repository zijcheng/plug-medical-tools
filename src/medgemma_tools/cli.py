"""The command line.

    medgemma-tools run --tool card.yaml --image scan.png               one case through the agent
    medgemma-tools calibrate card.yaml --cases validation.csv          set a tool's limits on validation cases
    medgemma-tools known card.yaml --images folder                     show a tool the images it knows: it then refers whatever is unlike them (known.py)
    medgemma-tools evaluate --tool card.yaml --cases test.csv --out results.jsonl      a set of cases through the agent, scored
    medgemma-tools score results.jsonl                                 the scores of a finished run again
    medgemma-tools compare a.jsonl b.jsonl                             two runs on the same cases: where the decisions differ
    medgemma-tools phone --tool card.yaml                              a page for a phone in the same network: the agent reads on this machine (phone.py)
    medgemma-tools serve --tool card.yaml --public-url https://...     the tools as an MCP server, for Claude to call (mcp_server.py)
    medgemma-tools offline card.yaml --cases validation.csv --out app  the tool as a web app that runs on the phone itself, without a network (offline.py)
    medgemma-tools app --tool card.yaml                                the app of the one-line install, with a classifier of your own (app.py)

--tool can be given several times: the model then has several tools for a case.
--llm medgemma (default; runs on an NVIDIA card, the GPU of a Mac, or slowly on the CPU), mock (no model: for trying the
pipeline), server (--url of your own).

A file of cases (.csv), one line per case:
    image               path of the image, taken from the folder of the file
    id, person, site    optional: the name of the case; who it is from (one person's cases stay together); where it is from
    <label>             one column per label of the tool: 1, 0, or empty where not known
    input:<field>       optional: path of a .npy array for tools that read another field of the case than the image (an ECG)
For `calibrate`, --data validation.npz takes probabilities worked out before instead: p [passes, n, labels] or [n, labels],
y [n, labels], optionally person [n]; for a card with a seed also seed and device ('cuda', 'mps' or 'cpu'), with which they
were worked out.
"""
import argparse
import csv
import errno
import json
import sys
from pathlib import Path

import numpy as np

from . import evaluate as E
from .agent import Agent, as_image, without_pixels
from .calibration import named
from .cards import known_path, limits_path, tool_from_card
from .display import result_text
from .known import REFUSED, ROUNDING
from .tool import drawn

IMAGES = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.webp')
EVERY = 100                     # cases between two lines that say how far it is: a large network takes a second for each of thousands


def read_cases(path, tools=()):
    """the cases of a .csv file, one at a time: an image is opened when its case is asked for"""
    labels = [f for t in tools for f in getattr(t, 'labels', t.findings)]
    path = Path(path).absolute()
    folder = path.parent
    with open(path, newline='', encoding='utf-8-sig') as f:        # utf-8, with or without the mark a spreadsheet program puts first
        for n, row in enumerate(csv.DictReader(f)):
            case = {'id': row.get('id') or '%s-%d' % (path.stem, n)}
            if row.get('image'):
                case['image'] = as_image(folder / row['image'])
            for key in ('person', 'site'):
                if row.get(key):
                    case[key] = row[key]
            for key, value in row.items():
                if key and key.startswith('input:') and value:
                    case[key[len('input:'):]] = np.load(folder / value)
            if any(label in row for label in labels):
                case['y'] = {label: (float(row[label]) if row.get(label) not in (None, '') else None) for label in labels}
            yield case


def images_in(folder):
    """every image of a folder and the folders in it as a case, one at a time; the hidden files of a system (._scan.png) are none"""
    for path in sorted(Path(folder).rglob('*')):
        if path.suffix.lower() in IMAGES and not path.name.startswith('.'):
            yield {'id': str(path), 'image': as_image(path)}


def counted(cases):
    """the cases as they are, with a line on the way after every hundred"""
    for n, case in enumerate(cases, 1):
        yield case
        if n % EVERY == 0:
            print('%d cases read' % n, file=sys.stderr, flush=True)


def make_llm(a):
    from . import llm as L
    if a.llm == 'mock':
        return L.MockLLM()
    if a.llm == 'server':
        if not a.url:
            raise SystemExit('--llm server needs --url, e.g. http://localhost:8080/v1')
        server = L.OpenAIServer(a.url, a.model)
        try:
            server.there()                                       # said now, not on the page of the first case
        except OSError as problem:
            raise SystemExit('No language model answers at %s (%s). Start its server first.' % (a.url, problem))
        return server
    return L.MedGemma(a.model, image_tokens=a.image_tokens, sample=a.sample, device=a.device, local_files_only=a.offline)


def make_agent(a, report=False):
    """report: whether it writes reports where the command line does not say"""
    if a.report and a.blind:
        raise SystemExit('--report: the model has to look at the image itself, and --blind keeps it from it')
    triage = getattr(a, 'triage_first', False)                   # there the model decides without the limits, and the guard checks its decision against them
    tools = [tool_from_card(path, show_limits=not (a.hide_limits or triage)) for path in a.tool]
    return Agent(make_llm(a), tools, see_image=not a.blind, require_validated=a.require_validated, second_try=a.second_try,
                 report=(report and not a.blind) if a.report is None else a.report, triage_first=triage)


def run(a):
    result = make_agent(a).run(a.image, case_id=a.case_id)
    if a.json:
        print(json.dumps(without_pixels(result), indent=1))     # the marks are in it, their picture is not
        return
    print(result_text(result))


def a_classifier(tool, command):
    """these commands are for classifiers: a tool that marks lesions has neither labels nor known images, and its limits are set on drawn lesions"""
    if getattr(tool, 'first', False):
        raise SystemExit('%s marks lesions: `%s` is for a classifier. The limits of its marks are set from Python, on validation images with the lesions '
                         'drawn in: SegmentationTool.worst for every image, then calibrate and save_limits (segment.py).' % (tool.name, command))


def calibrate(a):
    tool = tool_from_card(a.card, load_limits=False)             # limits of an earlier version of the network would be refused, and are about to be replaced
    a_classifier(tool, 'calibrate')
    card = tool.card
    if a.data:
        with np.load(a.data) as z:                               # closed again at once: an open file cannot be replaced on Windows
            p, y, people = z['p'], z['y'], z['person'] if 'person' in z.files else None
            theirs = {name: z[name].item() for name in ('seed', 'device') if name in z.files} if 'seed' in z.files else {}
        if theirs != tool.draws:
            raise SystemExit('%s: its probabilities were worked out with %s, and the tool reads with %s: limits set on them are not those of this tool. Work them out with the '
                             'seed of the card on the kind of device that will read the cases, and name both in the file (seed=0, device="cuda"). Or leave the seed out, there and '
                             'here.' % (a.data, drawn(theirs) if theirs else 'random numbers it does not name', drawn(tool.draws)))
    else:
        p, y, people = [], [], []
        for case in counted(read_cases(a.cases, [tool])):        # one case at a time: the images are not all held at once
            if 'y' not in case:
                raise SystemExit('%s has no columns for the labels: %s' % (a.cases, ', '.join(tool.labels)))
            p.append(tool.samples(case))
            y.append([np.nan if case['y'][label] is None else case['y'][label] for label in tool.labels])
            people.append(case.get('person'))
        p, y, people = np.stack(p, 1), np.array(y), named(people)
    missed = card.get('missed', 0.05) if a.missed is None else a.missed
    false_alarm = card.get('false_alarm', 0.05) if a.false_alarm is None else a.false_alarm
    limits = tool.calibrate(p, y, people, missed, false_alarm, a.delta)
    out = a.out or limits_path(card)
    tool.save_limits(out)
    print('%s: %d validation cases%s, %d pass%s per case; allowed: missed %g, false alarm %g' % (
        tool.name, limits['cases'], '' if people is None else ' (one per person)', limits['samples'], '' if limits['samples'] == 1 else 'es', missed, false_alarm))
    for finding, one in limits['findings'].items():
        for by, (t_out, t_in) in one['limits'].items():
            print('  %-32s %4d with, %5d without   by %-11s absent up to %s, present from %s: %.1f %% without a doctor%s' % (
                finding[:32], one['ill'], one['healthy'], by, 'never' if t_out is None else '%.3f' % t_out, 'never' if t_in is None else '%.3f' % t_in,
                100 * one['decided'][by], '   (%s)' % one['problem'] if 'problem' in one else ''))
    if len(limits['findings']) > 1:                              # a case goes out as a whole
        print('  %-32s %s' % ('all of them in one case', ', '.join('by %s %.1f %% without a doctor' % (by, 100 * share) for by, share in limits['decided'].items())))
    print('written to %s' % out)


def known(a):
    tool = tool_from_card(a.card, load_limits=False)             # known images of an earlier version of the network would be refused, and are about to be replaced
    a_classifier(tool, 'known')
    refused = tool.card.get('refused', REFUSED) if a.refused is None else a.refused
    try:
        made = tool.learn_known(counted(images_in(a.images) if a.images else read_cases(a.cases)), refused)
    except ValueError as problem:
        raise SystemExit(str(problem))
    out = a.out or known_path(tool.card)
    made.save(out)
    print('%s knows %d images of %d people. A case further than %.3g from the nearest of them goes to a doctor: about %g %% of the usual cases, and most of what is no such image.'
          % (tool.name, len(made.points), made.people, made.limit, 100 * refused))
    if a.images:
        print('Every image of the folder counts as one of a person of its own. Where a person has several, name the people in a table (--cases, with a column person), '
              'or far more of the usual cases go to a doctor.')
    if made.limit <= ROUNDING:
        print('Nearly every image has a copy among the others, so almost any new one will go to a doctor. Leave the copies out, or name the people.')
    print('written to %s' % out)
    if Path(out).absolute() != Path(known_path(tool.card)):
        print('The card does not look there. Add to it:  known: %s' % Path(out).absolute().as_posix())


def phone(a):
    from .phone import check
    from .phone import serve as serve_page
    from .tunnel import NoTunnel, need_cloudflared
    try:
        if a.online:
            need_cloudflared()                                   # all this before the model is loaded, which takes its time
        try:
            check(a.host, a.port, a.key, a.online, a.public_url)
        except ValueError as problem:
            raise SystemExit(str(problem))
        serve_page(make_agent(a, report=True), a.host, a.port, a.key, a.online, a.public_url)
    except NoTunnel as problem:                                  # said in words, not as a trace
        raise SystemExit(str(problem))
    except OSError as problem:
        if problem.errno != errno.EADDRINUSE:
            raise
        raise SystemExit('Port %d is taken by another program on this machine. Another one: --port %d' % (a.port or 8000, (a.port or 8000) + 1))


def serve(a):
    from .mcp_server import serve as serve_tools
    tools = [tool_from_card(path, show_limits=not a.hide_limits) for path in a.tool]
    serve_tools(tools, a.host, a.port, a.public_url, a.key, show_image=a.show_image, require_validated=a.require_validated)


def offline(a):
    from . import offline as O
    if a.card:
        if not a.cases:
            raise SystemExit('offline: --cases, the validation cases the limits of the app are set on')
        tool = tool_from_card(a.card, load_limits=False)         # the app's limits are set anew, on what the phone runs
        a_classifier(tool, 'offline')
        card = tool.card
        if not card.get('offline'):
            raise SystemExit('%s: add `offline:` with the preprocessing as the phone can do it, e.g.\n  offline:\n    size: 224\n    colour: rgb\n'
                             '    mean: [0.485, 0.456, 0.406]\n    std: [0.229, 0.224, 0.225]' % card['file'])
        try:
            made = O.export(tool, read_cases(a.cases, [tool]), a.out, card['offline'], runtime=a.runtime,
                            missed=card.get('missed', 0.05) if a.missed is None else a.missed,
                            false_alarm=card.get('false_alarm', 0.05) if a.false_alarm is None else a.false_alarm, delta=a.delta)
        except ValueError as problem:
            raise SystemExit(str(problem))
        for finding, one in made['limits']['findings'].items():
            t_out, t_in = one['limits'][made['tool'].by]
            print('  %-28s absent up to %s, present from %s%s' % (finding, 'never' if t_out is None else '%.3f' % t_out, 'never' if t_in is None else '%.3f' % t_in,
                                                                 '   (%s)' % one['problem'] if one.get('problem') else ''))
        if Path(known_path(card)).exists():
            print('The tool refers images of another kind than those it knows. The app does not: the phone has no such check.')
        print('Show it with: medgemma-tools offline --out %s --serve' % a.out)
    elif not a.serve:
        raise SystemExit('offline: a card to make the app from, or --serve to show the one in --out')
    if a.serve:
        try:
            O.serve(a.out, a.host, a.port)
        except ValueError as problem:
            raise SystemExit(str(problem))


def scores_of(results):
    """where the scores of a file of results go: into a table beside it. One that lies there and holds something else, the cases say, stays as it is"""
    path, first = Path(results).with_suffix('.csv'), ''
    if path.exists():
        with open(path, encoding='utf-8', errors='replace') as f:
            first = f.readline()
    if path == Path(results) or first and not first.startswith('arm,site,finding,'):
        raise SystemExit('The scores of %s would be written to %s, which is no table of scores. Give the results another name, one that ends in .jsonl.' % (results, path))
    return path


def evaluate(a):
    scores_of(a.out)                                             # said now, not after hours of reading
    agent = make_agent(a)
    records = agent.run_dataset(read_cases(a.cases, agent.tools), out=a.out)
    report(records, a.out)


def report(records, path=None):
    path = path and scores_of(path)
    rows = E.score(records)
    E.show(rows, path)
    if not rows:
        print('no truth given for the cases: nothing to score')
    print('\n'.join(E.summary(records)))


def main(argv=None):
    ap = argparse.ArgumentParser(prog='medgemma-tools', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='what', required=True)

    def agent_options(p):
        p.add_argument('--tool', action='append', required=True, metavar='CARD', help='a tool card (.yaml or .json); give it again for further tools')
        p.add_argument('--llm', choices=('medgemma', 'mock', 'server'), default='medgemma')
        p.add_argument('--model', default='google/medgemma-2-E4B-it')
        p.add_argument('--url', default='', help='with --llm server: the address of an OpenAI-style server of your own, up to /v1')
        p.add_argument('--image-tokens', type=int, default=1120, help='tokens per image; 1120 is what MedGemma 2 uses for a single image')
        p.add_argument('--sample', action='store_true', help='draw the words with the settings of the model card instead of taking the most likely one')
        p.add_argument('--device', help='where MedGemma runs: cuda, mps or cpu (default: the best this machine has)')
        p.add_argument('--offline', action='store_true', help='load the model from the local copy only; nothing is fetched')
        p.add_argument('--blind', action='store_true', help='the model does not see the image, only the tools')
        p.add_argument('--hide-limits', action='store_true', help='the tools do not tell the model their limits and verdicts (the guard still uses them)')
        p.add_argument('--require-validated', action='store_true', help='refer every case whose tools have no validated limits')
        p.add_argument('--report', action=argparse.BooleanOptionalAction, help='the model first looks at the image itself, and writes a report at the end from what it '
                                                                               'saw and what the tools measured (default: only for `phone`)')
        p.add_argument('--second-try', action='store_true', help='tell the model once what is wrong with a decision that is not well formed, instead of referring the case; '
                                                                     'with a report, also ask once for the list of lesions that its look ended without')
        p.add_argument('--triage-first', action='store_true', help='MedRAX-style triage-first mode: run the classifier first and let the model decide whether '
                                                                   'to invoke lesion localization (no hardcoded localization threshold). As with --hide-limits, it is not told the limits; the guard still uses them')

    p = sub.add_parser('run', help='one case through the agent')
    agent_options(p)
    p.add_argument('--image', required=True)
    p.add_argument('--case-id')
    p.add_argument('--json', action='store_true', help='print the whole result, with the conversation')
    p.set_defaults(do=run)

    p = sub.add_parser('calibrate', help="set a tool's limits on validation cases")
    p.add_argument('card')
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--cases', help='a .csv file of validation cases; the network is run on them')
    source.add_argument('--data', help='a .npz file with p, y and optionally person, worked out before (for a card with a seed: and seed and device)')
    p.add_argument('--missed', type=float, help='allowed share of the cases with a finding that are reported as absent (default: the card, else 0.05)')
    p.add_argument('--false-alarm', type=float, help='allowed share of the cases without it that are reported as present (default: the card, else 0.05)')
    p.add_argument('--delta', type=float, default=0.05, help='allowed chance that the limits do not hold')
    p.add_argument('--out', help='where to write the limits (default: the place the card names, else next to the card)')
    p.set_defaults(do=calibrate)

    p = sub.add_parser('known', help='show a tool the images it knows: it then refers whatever is unlike them')
    p.add_argument('card')
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--images', metavar='FOLDER', help='images of the kind the tool is for, 100 or more and none the network was trained on; nobody has to say what is on them')
    source.add_argument('--cases', help='a .csv file of them instead, where one person has several: with a column person')
    p.add_argument('--refused', type=float, help='share of the usual cases that may go to a doctor for nothing (default: the card, else 0.01)')
    p.add_argument('--out', help='where to write them (default: the place the card names, else next to the card)')
    p.set_defaults(do=known)

    p = sub.add_parser('offline', help='the tool as a web app that runs on the phone itself, without a network')
    p.add_argument('card', nargs='?', help='the tool card; without it, --serve shows the app that is in --out already')
    p.add_argument('--cases', help='a .csv file of validation cases: the limits of the app are set on them, run through what the phone runs')
    p.add_argument('--out', required=True, help='the folder of the app')
    p.add_argument('--missed', type=float, help='allowed share of the cases with a finding that are reported as absent (default: the card, else 0.05)')
    p.add_argument('--false-alarm', type=float, help='allowed share of the cases without it that are reported as present (default: the card, else 0.05)')
    p.add_argument('--delta', type=float, default=0.05, help='allowed chance that the limits do not hold')
    p.add_argument('--runtime', help='a copy of the archive of onnxruntime-web, where this machine cannot fetch it from the npm registry')
    p.add_argument('--serve', action='store_true', help='show the app on this machine, to try it and to hand it to a phone')
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8000)
    p.set_defaults(do=offline)

    p = sub.add_parser('evaluate', help='a set of cases through the agent, scored')
    agent_options(p)
    p.add_argument('--cases', required=True, help='a .csv file of cases')
    p.add_argument('--out', required=True, help='a .jsonl file, one line per case; a stopped run goes on where it stopped. The scores go into a .csv of the same name')
    p.set_defaults(do=evaluate)

    p = sub.add_parser('score', help='the scores of a finished run')
    p.add_argument('results')
    p.set_defaults(do=lambda a: report(E.read(a.results), a.results))

    p = sub.add_parser('compare', help='two runs on the same cases: where the decisions differ')
    p.add_argument('first')
    p.add_argument('second')
    p.set_defaults(do=lambda a: print('\n'.join(E.compare(E.read(a.first), E.read(a.second)))))

    p = sub.add_parser('phone', help='a page for a phone, in the same network or online: the agent reads its images on this machine')
    agent_options(p)
    way = p.add_mutually_exclusive_group()
    way.add_argument('--online', action='store_true', help='an address on the internet for the page, by a tunnel of Cloudflare; needs the program cloudflared')
    way.add_argument('--public-url', help='the address the internet reaches the page at, over https, where you have a tunnel or a host of your own')
    p.add_argument('--host', help='where to listen: 0.0.0.0 is every network this machine is in, 127.0.0.1 this machine alone '
                                  '(default: 0.0.0.0; with --online or --public-url 127.0.0.1)')
    p.add_argument('--port', type=int, help='default: 8000; with --online any that is free')
    p.add_argument('--key', help='the lock in the address of the page, 8 characters or more, online 16 (default: a new one at every start)')
    p.set_defaults(do=phone)

    p = sub.add_parser('serve', help='the tools as an MCP server, for Claude to call')
    p.add_argument('--tool', action='append', required=True, metavar='CARD', help='a tool card (.yaml or .json); give it again for further tools')
    p.add_argument('--host', default='127.0.0.1', help='where to listen on this machine (default: 127.0.0.1, for a tunnel on the same machine)')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--public-url', help='the address the internet reaches this server at, over https: a tunnel to it, or its host')
    p.add_argument('--key', help="the lock in the connector's address (default: MEDGEMMA_TOOLS_MCP_KEY from the environment, else a new one at every start)")
    p.add_argument('--show-image', action='store_true', help='send Claude a copy of the image to look at; without it Claude is told the numbers only')
    p.add_argument('--hide-limits', action='store_true', help='the tools do not tell the model their limits and verdicts (the guard still uses them)')
    p.add_argument('--require-validated', action='store_true', help='refer every case whose tools have no validated limits')
    p.set_defaults(do=serve)

    sub.add_parser('app', help='the app of the one-line install: MedGemma 2 and a classifier on this laptop, in the browser')
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ['app']:                                      # its options are its own
        from .app import main as app
        return app(argv[1:])
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):                      # a name the console cannot show is written in escaped form, not an error
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(errors='backslashreplace')
    a.do(a)


if __name__ == '__main__':
    sys.exit(main())
