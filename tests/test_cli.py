"""The command line, from validation cases to scores, with the stand-in model."""
import csv
import json
import shutil
import textwrap
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from medgemma_tools import tool_from_card
from medgemma_tools.cli import main


@pytest.fixture
def project(tmp_path):
    """A card whose 'network' is the brightness of the image (two passes, 0.01 below and above it), and cases as images on disk.
    The 95 % interval of two passes 0.02 apart reaches 0.0095 to each side of their mean.

    Validation: 70 images of brightness 26 / 255 = 0.102 (17 with the finding) and 98 of 153 / 255 = 0.6 (73 with it): the two groups of
    tests/test_calibration.py. Recalibration maps the two values to the groups' shares 17 / 70 = 0.2429 and 73 / 98 = 0.7449, which on the logit
    is slope 0.8557 and offset 0.7246. Limits by the probability: 0.242 and 0.745. By the interval: the high end of the dark group, 0.1115, is mapped
    to 0.2589, so ruling out holds up to 0.258; the low end of the bright group, 0.5905, to 0.7384, so ruling in holds from 0.739.

    Test: brightness 20 (interval mapped to [0.182, 0.218]: absent), 100 ([0.578, 0.595]: a doctor reads), 250 ([0.977, 0.990]: present)."""
    module = 'brightness_' + tmp_path.name.replace('-', '_')
    (tmp_path / (module + '.py')).write_text(textwrap.dedent("""
        import numpy as np

        def load(spread):
            return lambda image: [[np.asarray(image).mean() / 255 - spread], [np.asarray(image).mean() / 255 + spread]]
    """), encoding='utf-8')
    (tmp_path / 'card.yaml').write_text(textwrap.dedent("""
        name: classify_lesion
        description: Reads one photograph of the skin.
        modality: photograph of the skin
        labels: [lesion]
        loader: %s:load
        loader_args: {spread: 0.01}
        samples: 2
        missed: 0.05
        false_alarm: 0.05
    """ % module), encoding='utf-8')
    (tmp_path / 'images').mkdir()

    def cases(name, rows):
        with open(tmp_path / name, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['id', 'image', 'person', 'site', 'lesion'])
            for i, (brightness, y) in enumerate(rows):
                Image.new('L', (4, 4), brightness).save(tmp_path / 'images' / ('%s_%d.png' % (name[:-4], i)))
                w.writerow(['%s-%d' % (name[:-4], i), 'images/%s_%d.png' % (name[:-4], i), 'person %d' % i, 'A' if i % 2 else 'B', y])
        return str(tmp_path / name)

    validation = cases('validation.csv', [(26, 1)] * 17 + [(26, 0)] * 53 + [(153, 1)] * 73 + [(153, 0)] * 25)
    test = cases('test.csv', [(20, 0), (20, 0), (20, 1), (100, 1), (100, 0), (250, 1), (250, 1), (250, 0)])
    return dict(folder=tmp_path, card=str(tmp_path / 'card.yaml'), validation=validation, test=test)


def test_calibrate_run_evaluate_score_compare(project, capsys):
    folder = project['folder']
    main(['calibrate', project['card'], '--cases', project['validation']])
    limits = json.loads((folder / 'card.limits.json').read_text(encoding='utf-8'))
    assert limits['findings']['lesion']['limits'] == {'interval': [0.258, 0.739], 'probability': [0.242, 0.745]}
    assert limits['cases'] == 168 and limits['samples'] == 2 and limits['validated']
    out = capsys.readouterr().out
    assert '168 validation cases (one per person), 2 passes per case' in out
    # no case of these lies beyond its own limit: 0 % of them are decided without a doctor
    assert 'by interval    absent up to 0.258, present from 0.739: 0.0 % without a doctor' in out
    assert 'by probability absent up to 0.242, present from 0.745: 0.0 % without a doctor' in out

    # one case: a bright image is ruled in; one of middle brightness goes to a doctor
    main(['run', '--tool', project['card'], '--llm', 'mock', '--image', str(folder / 'images' / 'test_5.png'), '--case-id', 'bright'])
    out = capsys.readouterr().out
    assert 'Case bright: Reported: lesion' in out and 'Model and validated rule agree.' in out
    assert 'lesion: Present. Probability 0.983, 95 % interval 0.97' in out
    assert 'Validated limits: absent if the interval stays at or below 0.258, present at or above 0.739.' in out
    main(['run', '--tool', project['card'], '--llm', 'mock', '--image', str(folder / 'images' / 'test_3.png'), '--json'])
    result = json.loads(capsys.readouterr().out)
    assert (result['action'], result['why'], result['verdicts']) == ('refer', 'the model refers', {'lesion': 'refer'})
    assert result['tool_answers']['classify_lesion']['findings'][0]['interval_95'] == [0.578, 0.595] and result['messages'][1]['content'][0] == {'type': 'image'}

    # A set of cases. The 3 dark ones go out as absent (one of them has the finding), the 3 bright ones as present (one of them has not), the 2 in
    # the middle are referred. 4 with the finding, 4 without: missed 1 of 4, false alarm 1 of 4.
    results = str(folder / 'results.jsonl')
    main(['evaluate', '--tool', project['card'], '--llm', 'mock', '--cases', project['test'], '--out', results])
    out = capsys.readouterr().out
    assert '8 cases: 6 reported without a doctor, 2 referred' in out and 'the model decides otherwise than the rule in 0 of 8 cases' in out
    rows = {(r['arm'], r['site']): r for r in csv.DictReader((folder / 'results.csv').read_text(encoding='utf-8').splitlines())}
    guarded = rows['guarded', 'all']
    assert (guarded['cases'], guarded['ill']) == ('8', '4') and [float(guarded[c]) for c in ('automatic', 'missed', 'false_alarm')] == [6 / 8, 1 / 4, 1 / 4]
    # the network alone at 0.5: the middle brightness is mapped to 0.587, so both middle cases are called present; 2 of the 4 without the finding
    assert [float(rows['network', 'all'][c]) for c in ('automatic', 'missed', 'false_alarm')] == [1, 1 / 4, 2 / 4]
    assert set(site for _, site in rows) == {'A', 'B', 'all'}

    main(['score', results])
    assert '8 cases: 6 reported without a doctor, 2 referred' in capsys.readouterr().out

    # The same cases with the limits hidden from the stand-in model: it now calls present from 0.5, so it reports the 2 middle cases as present
    # where it referred them before. The guard refers them as before: what goes out is the same.
    hidden = str(folder / 'hidden.jsonl')
    main(['evaluate', '--tool', project['card'], '--llm', 'mock', '--hide-limits', '--blind', '--cases', project['test'], '--out', hidden])
    assert 'the model decides otherwise than the rule in 2 of 8 cases' in capsys.readouterr().out
    main(['compare', results, hidden])
    out = capsys.readouterr().out.splitlines()
    assert 'model    differs in   2 of 8 cases (1 of them with the finding)' in out[1] and 'refer -> present: 2' in out[1]
    assert 'guarded  differs in   0 of 8 cases' in out[2] and 'rule     differs in   0 of 8 cases' in out[0]


def test_the_model_decides_without_the_limits_in_the_triage_first_order(project):
    from types import SimpleNamespace

    from medgemma_tools.cli import make_agent
    how = dict(tool=[project['card']], llm='mock', blind=False, report=None, require_validated=False, second_try=False, hide_limits=False)
    assert [make_agent(SimpleNamespace(**how, triage_first=one)).tools[0].show_limits for one in (True, False)] == [False, True]


def test_one_empty_cell_does_not_make_the_table_forget_who_the_others_are(project, capsys):
    with open(project['validation'], newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    twice = [dict(row) for row in rows + rows]                               # two images of each of the 168 people; of one image nobody knows whose it is
    twice[0]['person'] = ''
    with open(project['folder'] / 'twice.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(twice)
    main(['calibrate', project['card'], '--cases', str(project['folder'] / 'twice.csv')])
    assert '169 validation cases (one per person)' in capsys.readouterr().out


def test_calibrate_from_probabilities_worked_out_before(project, capsys):
    folder = project['folder']
    p = np.repeat([0.10, 0.60], [70, 98])
    y = np.concatenate([np.repeat([1, 0], [17, 53]), np.repeat([1, 0], [73, 25])])
    np.savez(folder / 'validation.npz', p=np.stack([p - 0.01, p + 0.01])[:, :, None], y=y[:, None])
    main(['calibrate', project['card'], '--data', str(folder / 'validation.npz'), '--out', str(folder / 'other.json'), '--missed', '0.3'])
    limits = json.loads((folder / 'other.json').read_text(encoding='utf-8'))
    # with 30 % allowed the 17 of 90 below 0.243 may be missed (their upper bound is 28.5 %): ruling out is open up to the end of its grid
    assert limits['findings']['lesion']['limits']['probability'] == [0.499, 0.745] and limits['allowed']['missed'] == 0.3
    assert 'missed 0.3' in capsys.readouterr().out


def test_calibrate_says_what_each_rule_decides_without_a_doctor(project, capsys):
    # the 420 cases of tests/test_calibration.py: 400 are decided by the averaged probability, 350 by the interval
    p = np.tile(np.repeat([0.1, 0.5, 0.9], [200, 20, 200]), (20, 1))
    p[:19, 100:150], p[19, 100:150] = 0.055, 0.955
    y = np.concatenate([np.repeat([1, 0], [2, 198]), np.repeat([1, 0], [10, 10]), np.repeat([1, 0], [198, 2])])
    np.savez(project['folder'] / 'validation.npz', p=p[:, :, None], y=y[:, None])
    main(['calibrate', project['card'], '--data', str(project['folder'] / 'validation.npz')])
    out = capsys.readouterr().out
    assert [line.split(': ')[-1] for line in out.splitlines() if ' by ' in line] == ['83.3 % without a doctor', '95.2 % without a doctor'] and 'all of them in one case' not in out
    # with a second finding that is as sure, but in doubt in 50 other cases: 300 of 420 have both decided by the interval
    q = np.tile(np.repeat([0.1, 0.5, 0.9], [200, 20, 200]), (20, 1))
    q[:19, 50:100], q[19, 50:100] = 0.055, 0.955
    card = Path(project['card'])
    card.write_text(card.read_text(encoding='utf-8').replace('labels: [lesion]', 'labels: [lesion, mole]'), encoding='utf-8')
    np.savez(project['folder'] / 'validation.npz', p=np.stack([p, q], 2), y=np.stack([y, y], 1))
    main(['calibrate', str(card), '--data', str(project['folder'] / 'validation.npz'), '--missed', '0.06', '--false-alarm', '0.06'])
    assert 'all of them in one case by interval 71.4 % without a doctor, by probability 95.2 % without a doctor' in ' '.join(capsys.readouterr().out.split())


def test_probabilities_worked_out_before_belong_to_the_draws_they_were_worked_out_with(tmp_path):
    pytest.importorskip('torch')
    from test_cards import torch_card
    card, data, limits = torch_card(tmp_path, seed=0), str(tmp_path / 'validation.npz'), tmp_path / 'card.limits.json'
    here = tool_from_card(card).draws['device']
    numbers = dict(p=np.random.default_rng(0).random((5, 40, 1)), y=np.arange(40)[:, None] % 2)
    for theirs, words in (({}, 'random numbers it does not name'), (dict(seed=1, device=here), 'the random numbers of seed 1 on ' + here),
                          (dict(seed=0), 'the random numbers of seed 0 on a kind of device that is not named'), (dict(seed=0, device='another'), 'the random numbers of seed 0 on another')):
        np.savez(data, **numbers, **theirs)
        with pytest.raises(SystemExit, match='worked out with %s, and the tool reads with the random numbers of seed 0 on %s: limits set on them are not those of this tool' % (words, here)):
            main(['calibrate', card, '--data', data])
    assert not limits.exists()
    np.savez(data, seed=0, device=here, **numbers)
    main(['calibrate', card, '--data', data])
    made_from = json.loads(limits.read_text(encoding='utf-8'))['made_from']
    assert (made_from['seed'], made_from['device']) == (0, here)
    # and a card without a seed reads with new ones for every case
    torch_card(tmp_path)
    with pytest.raises(SystemExit, match='seed 0 on %s, and the tool reads with new random numbers for every case' % here):
        main(['calibrate', card, '--data', data])
    for theirs in ({}, dict(device=here)):
        np.savez(data, **numbers, **theirs)
        main(['calibrate', card, '--data', data])
        assert 'seed' not in json.loads(limits.read_text(encoding='utf-8'))['made_from']


def test_the_scores_do_not_go_over_a_table_that_holds_something_else(project):
    cases, held = Path(project['test']), Path(project['test']).read_bytes()
    evaluate = lambda out: main(['evaluate', '--tool', project['card'], '--llm', 'mock', '--cases', str(cases), '--out', str(out)])  # noqa: E731
    main(['calibrate', project['card'], '--cases', project['validation']])
    for out in (cases.with_suffix('.jsonl'), cases, cases.with_name('results.csv')):                       # test.jsonl, test.csv: the scores would go into test.csv
        with pytest.raises(SystemExit, match='no table of scores.*one that ends in .jsonl'):
            evaluate(out)
    assert cases.read_bytes() == held and not cases.with_suffix('.jsonl').exists() and not cases.with_name('results.csv').exists()        # said before a case is read
    evaluate(cases.with_name('run.jsonl'))
    scores = cases.with_name('run.csv').read_bytes()
    main(['score', str(cases.with_name('run.jsonl'))])                                                     # scores may take the place of scores
    assert cases.with_name('run.csv').read_bytes() == scores
    cases.with_name('run.csv').write_bytes(held)
    with pytest.raises(SystemExit, match='no table of scores'):
        main(['score', str(cases.with_name('run.jsonl'))])
    assert cases.with_name('run.csv').read_bytes() == held


def test_calibrate_replaces_limits_of_older_weights(project, capsys):
    # limits of an earlier version lie next to the card: `run` refuses them, `calibrate` replaces them
    folder = project['folder']
    main(['calibrate', project['card'], '--cases', project['validation']])
    limits = json.loads((folder / 'card.limits.json').read_text(encoding='utf-8'))
    limits['made_from']['version'] = 'weights of the stage before'
    (folder / 'card.limits.json').write_text(json.dumps(limits), encoding='utf-8')
    with pytest.raises(ValueError, match='calibrate again'):
        main(['run', '--tool', project['card'], '--llm', 'mock', '--image', str(folder / 'images' / 'test_5.png')])
    main(['calibrate', project['card'], '--cases', project['validation']])
    main(['run', '--tool', project['card'], '--llm', 'mock', '--image', str(folder / 'images' / 'test_5.png')])
    assert 'Reported: lesion' in capsys.readouterr().out


def test_cases_need_their_labels_for_calibrate(project):
    rows = list(csv.reader(open(project['validation'], newline='', encoding='utf-8').read().splitlines()))
    with open(project['folder'] / 'unlabelled.csv', 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows([r[:4] for r in rows])
    with pytest.raises(SystemExit, match='no columns for the labels: lesion'):
        main(['calibrate', project['card'], '--cases', str(project['folder'] / 'unlabelled.csv')])


# ------------------------------------------------------------------ the images a tool knows
def test_known_images_from_a_folder_or_a_table(tmp_path, capsys, monkeypatch):
    pytest.importorskip('torch')
    from test_cards import torch_card
    monkeypatch.setattr('medgemma_tools.cli.EVERY', 10)
    card = torch_card(tmp_path, seed=0, refused=0.05)
    images = tmp_path / 'photos' / 'more'
    images.mkdir(parents=True)
    for i, brightness in enumerate(range(100, 160, 3)):                      # twenty of them, from 35.3 to 55.4 degrees
        Image.new('L', (4, 4), brightness).save((images if i % 2 else images.parent) / ('photo_%02d.%s' % (i, ('png', 'JPG', 'tif')[i % 3])))
    (images / 'notes.txt').write_text('no image', encoding='utf-8')
    (images / '._photo_01.png').write_bytes(b'what a system leaves behind')
    main(['known', card, '--images', str(images.parent)])
    out, on_the_way = capsys.readouterr()
    assert on_the_way.splitlines() == ['10 cases read', '20 cases read']
    # neighbours are 3 / 255 x 90 = 1.06 degrees apart, 1 - cos 1.06 = 0.000171; a share of 0.05 of twenty and the new one: the twentieth distance
    assert 'read_brightness knows 20 images of 20 people. A case further than 0.000171 from the nearest of them goes to a doctor: about 5 % of the usual cases, and most' in out
    assert 'Every image of the folder counts as one of a person of its own.' in out and 'copy' not in out and 'does not look there' not in out
    with np.load(tmp_path / 'card.known.npz') as z:
        assert np.isclose(z['limit'], 1 - np.cos(np.radians(3 / 255 * 90)), atol=1e-6)
    run = lambda brightness: main(['run', '--tool', card, '--llm', 'mock', '--image', str(images.parent / 'photo_00.png'), '--case-id', 'a']) or capsys.readouterr().out  # noqa: E731
    with pytest.warns(UserWarning, match='no limits'):
        assert 'unlike' not in run(100)
    Image.new('L', (4, 4), 255).save(images.parent / 'photo_00.png')
    with pytest.warns(UserWarning, match='no limits'):
        out = run(255)
    assert 'Case a: Referred to a doctor' in out and 'This case is unlike those the tool knows: the numbers say nothing about it.' in out

    # other weights: `run` refuses the known images, and the command makes them again instead of failing in the same way
    torch_card(tmp_path, seed=0, refused=0.05, weights='stage 4')
    with pytest.raises(ValueError, match='make them again'):
        run(100)
    main(['known', card, '--images', str(images.parent)])
    with pytest.warns(UserWarning, match='no limits'):
        run(100)
    capsys.readouterr()

    # from a table: the last two are of one person, 10 degrees from the others, and nobody vouches for himself
    with open(tmp_path / 'photos.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['image', 'person'])
        for i, brightness in enumerate(list(range(100, 157, 3)) + [184, 184]):
            Image.new('L', (4, 4), brightness).save(tmp_path / ('table_%d.png' % i))
            w.writerow(['table_%d.png' % i, 'person %d' % min(i, 19)])
    main(['known', card, '--cases', str(tmp_path / 'photos.csv'), '--out', str(tmp_path / 'other.npz')])
    out = capsys.readouterr().out
    assert 'knows 21 images of 20 people' in out and 'of the folder' not in out
    assert 'The card does not look there. Add to it:  known: %s' % (tmp_path / 'other.npz').as_posix() in out
    with np.load(tmp_path / 'other.npz') as z:
        assert z['points'].shape == (21, 2) and np.isclose(z['limit'], 1 - np.cos(np.radians(30 / 255 * 90)), atol=1e-6)
    with pytest.raises(SystemExit, match='known images of 20 people are too few'):
        main(['known', card, '--images', str(images.parent), '--refused', '0.01'])
    # the same images twice: each has its copy at a distance of 0, and any new one is further away than that
    for path in [p for p in images.parent.rglob('photo_*')]:
        shutil.copyfile(path, path.with_name('copy_of_' + path.name))
    main(['known', card, '--images', str(images.parent)])
    assert 'Nearly every image has a copy among the others' in capsys.readouterr().out
    (tmp_path / 'empty').mkdir()
    with pytest.raises(SystemExit, match='there is no known image'):
        main(['known', card, '--images', str(tmp_path / 'empty')])


def test_the_whole_result_is_printed_with_the_marks_and_without_their_picture(project, tmp_path, capsys):
    from test_cards import write
    from test_segment import LOADER, MARKS
    main(['calibrate', project['card'], '--cases', project['validation']])
    marks = tmp_path / ('marks_' + tmp_path.name)                            # a folder of its own: the module of its loader is named after it
    marks.mkdir()
    capsys.readouterr()
    main(['run', '--tool', write(marks, MARKS, LOADER), '--tool', project['card'], '--llm', 'mock', '--image', str(tmp_path / 'images' / 'test_5.png'), '--json'])
    result = json.loads(capsys.readouterr().out)                             # the picture of the marks is an image: it cannot be printed, and is left out
    assert 'pictures' not in result and [(m['kind'], m['place']) for m in result['marks']['mark_lesions']] == [('haemorrhages', 'above the centre')]
    shown = [c for m in result['messages'] if isinstance(m['content'], list) for c in m['content'] if c['type'] == 'image']
    assert shown == [{'type': 'image'}] * 2 and result['action'] == 'report'  # in the conversation: the image, and the image with the marks


def test_the_commands_for_classifiers_say_so_to_a_card_that_marks_lesions(tmp_path):
    from test_cards import write
    from test_segment import LOADER, MARKS
    card = write(tmp_path, MARKS, LOADER)
    for command in (['calibrate', card, '--cases', 'none.csv'], ['known', card, '--images', str(tmp_path)], ['offline', card, '--cases', 'none.csv', '--out', str(tmp_path / 'app')]):
        with pytest.raises(SystemExit, match='mark_lesions marks lesions: `%s` is for a classifier' % command[0]):
            main(command)
    written = sorted(p.suffix for p in tmp_path.iterdir() if p.name != '__pycache__')        # Python may keep the loader's bytecode there
    assert not (tmp_path / 'app').exists() and written == ['.py', '.yaml']                   # nothing was written
