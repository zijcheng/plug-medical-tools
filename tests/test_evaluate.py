"""Scores: what goes out, and how much of it is wrong."""
import numpy as np
import pytest

from helpers import near
from medgemma_tools import evaluate as E


def test_measure_of_a_worked_example():
    # 10 cases, one per person: 5 reported absent (1 of them ill), 3 present (1 healthy), 2 referred (both ill). 5 ill, 5 healthy:
    # automatic 80 %, missed 1 of 5 ill, false alarm 1 of 5 healthy, wrong 2 of 8 reports
    m = E.measure(['absent'] * 5 + ['present'] * 3 + ['refer'] * 2, [1, 0, 0, 0, 0, 1, 1, 0, 1, 1], np.arange(10))
    assert near([m[c] for c in E.COLUMNS], [0.8, 0.2, 0.2, 0.25]) and m['ill'] == 5 and m['cases'] == 10


def test_intervals_draw_people_not_cases():
    # one person with every case: drawing people gives the same table each time, so the interval has no width
    m = E.measure(['absent', 'absent', 'present'], [1, 0, 1], ['a'] * 3)               # 1 of 2 ill missed
    assert near(m['missed_low'], 0.5) and near(m['missed_high'], 0.5)


def record(i, y, rule, model, final, p=0.5, site=None):
    """one case with the findings f and g. rule: verdict per finding; model / final: None (referred) or the list of present findings"""
    said = None if model == 'invalid' else dict(action='refer' if model is None else 'report', findings_present=model or [])
    return dict(id='c%d' % i, y=dict(zip('fg', y)), p=dict(f=p, g=p), rule=dict(zip('fg', rule)), verdicts=dict(zip('fg', rule)), model=said,
                action='refer' if final is None else 'report', findings_present=final or [], person='p%d' % i, site=site, why='w')


def test_words_of_every_arm():
    cases = [record(0, (1, 0), ('present', 'absent'), ['f'], ['f'], p=0.9),
             record(1, (1, 0), ('present', 'refer'), ['f'], None, p=0.4),          # g outside its limits: the case does not go out, whatever f says
             record(2, (0, 0), ('absent', 'absent'), None, None, p=0.1),           # the model refers
             record(3, (0, 1), ('absent', None), 'invalid', None, p=0.6)]          # no limits for g; no valid decision
    f = E.words(cases, 'f')
    assert f['network'] == ['present', 'absent', 'absent', 'present']
    assert f['rule'] == ['present', 'refer', 'absent', 'refer'] and f[E.ALONE] == ['present', 'present', 'absent', 'absent']
    assert f['model'] == ['present', 'present', 'refer', 'refer'] and f['guarded'] == ['present', 'refer', 'refer', 'refer']
    g = E.words(cases, 'g')
    assert g['rule'] == ['absent', 'refer', 'absent', 'refer'] and g[E.ALONE] == ['absent', 'refer', 'absent', 'refer'] and g['model'] == ['absent', 'absent', 'refer', 'refer']


def test_score_rows():
    cases = [record(0, (1, 0), ('present', 'absent'), ['f'], ['f'], site='X'), record(1, (1, 0), ('absent', 'absent'), [], [], site='X'),
             record(2, (0, 0), ('absent', 'refer'), [], None, site='Y'), record(3, (0, None), ('absent', 'absent'), [], [], site='Y')]
    rows = E.score(cases)
    row = lambda arm, site, finding: next(r for r in rows if (r['arm'], r['site'], r['finding']) == (arm, site, finding))  # noqa: E731
    # f, rule: cases 0, 1 and 3 go out (2 does not: g is referred). Of the 2 ill one is reported absent; no healthy one is reported present.
    r = row('rule', 'all', 'f')
    assert (r['cases'], r['ill']) == (4, 2) and near([r[c] for c in E.COLUMNS], [0.75, 0.5, 0.0, 1 / 3])
    assert near(row(E.ALONE, 'all', 'f')['automatic'], 1.0) and near(row('rule', 'Y', 'f')['automatic'], 0.5) and near(row('rule', 'X', 'f')['missed'], 0.5)
    assert row('guarded', 'all', 'g')['cases'] == 3                                     # the case without a truth for g is left out for g
    assert {r['arm'] for r in rows} == set(E.ARMS) | {E.ALONE} and {r['site'] for r in rows} == {'X', 'Y', 'all'}
    # case 2: the model reports (nothing present) what the rule refers; in the other three they say the same
    assert E.summary(cases) == ['4 cases: 3 reported without a doctor, 1 referred', 'w: 4', 'the model decides otherwise than the rule in 1 of 4 cases']


def test_one_finding_has_no_arm_for_the_finding_alone():
    cases = [dict(record(0, (1, 0), ('present',), ['f'], ['f']), y={'f': 1}, p={'f': 0.9}, rule={'f': 'present'})]
    assert {r['arm'] for r in E.score(cases)} == set(E.ARMS)


def test_two_runs_are_compared_case_by_case():
    # Two runs on the same five cases, the second file in the opposite order. The model's words, first run: absent, absent, present, refer, refer;
    # second run: absent, refer, present, present, refer. Cases 1 and 3 differ, both ill. Taken by their place in the file instead of their name,
    # the pairs would be (absent, refer), (absent, present), (present, present), (refer, refer), (refer, absent): three differ.
    def case(i, y, word):
        return dict(record(i, (y, 0), ('refer', 'refer'), None if word == 'refer' else ['f'] if word == 'present' else [], None), y={'f': y, 'g': 0})
    truth = [0, 1, 1, 1, 0]
    first = [case(i, y, w) for i, (y, w) in enumerate(zip(truth, ['absent', 'absent', 'present', 'refer', 'refer']))]
    second = [case(i, y, w) for i, (y, w) in enumerate(zip(truth, ['absent', 'refer', 'present', 'present', 'refer']))][::-1]
    r = E.paired(first, second, finding='f')
    assert (r['cases'], r['differ'], r['ill_differ']) == (5, 2, 2)
    assert r['table'] == {('absent', 'absent'): 1, ('absent', 'refer'): 1, ('present', 'present'): 1, ('refer', 'present'): 1, ('refer', 'refer'): 1}
    assert E.paired(first, second, 'guarded', 'f')['differ'] == 0                        # the guard referred all of them in both runs
    assert len(E.compare(first, second)) == 6 and 'differs in   2 of 5 cases (2 of them with the finding)' in E.compare(first, second)[1]
    with pytest.raises(SystemExit, match='not on the same cases'):
        E.paired(first, second[1:] + [case(9, 0, 'absent')])
    with pytest.raises(SystemExit, match='truth'):
        E.paired(first, [dict(c, y={'f': 1 - c['y']['f'], 'g': 0}) for c in second])
