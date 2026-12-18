"""The command line, from validation cases to scores, with the stand-in model."""
import csv
import json
import textwrap

import numpy as np
import pytest
from PIL import Image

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
    assert 'by interval    absent up to 0.258, present from 0.739' in out and 'by probability absent up to 0.242, present from 0.745' in out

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
