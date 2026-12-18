"""The referral rule: limits and recalibration worked out by hand."""
import numpy as np
import pytest

from helpers import near
from medgemma_tools import calibration as C


def test_upper_bound_closed_form():
    assert near(C.upper_bound(0, 100, 0.05), 1 - 0.05 ** (1 / 100))               # no error in n cases
    assert near(C.upper_bound(5, 5, 0.05), 1) and near(C.upper_bound(0, 0, 0.05), 1)


def test_limits_of_a_worked_example():
    # 1000 ill: 20 at 0.055, 80 at 0.205, the rest at 0.905. 1000 healthy: 900 at 0.055, 80 at 0.705, 20 at 0.905.
    # Up to 0.204, 2 % of the ill are missed (upper bound 3.1 %); from 0.205 on, 10 %.
    # Down to 0.706, 2 % of the healthy are false alarms; from 0.705 on, 10 %. Allowed: 5 % each.
    p = np.repeat([0.055, 0.205, 0.905, 0.055, 0.705, 0.905], [20, 80, 900, 900, 80, 20])
    y = np.repeat([1, 0], 1000)
    assert C.set_limits(p, p, y, 0.05, 0.05) == (0.204, 0.706)
    # ten times as many healthy people: the same limits, because each error is a share of the people it can happen to
    rare = np.concatenate([np.arange(1000), np.tile(np.arange(1000, 2000), 10)])
    assert C.set_limits(p[rare], p[rare], y[rare], 0.05, 0.05) == (0.204, 0.706)


def test_too_few_cases_leave_both_sides_closed():
    # 50 ill and 50 healthy and not one error: the bound is 1 - 0.025 ^ (1 / 50) = 7.1 %, above the 5 % allowed
    p = np.repeat([0.995, 0.005], 50)
    assert C.set_limits(p, p, np.repeat([1, 0], 50), 0.05, 0.05) == (None, None)


def test_the_high_end_rules_out_and_the_low_end_rules_in():
    v = C.decide([0.01, 0.15, 0.80, 0.60], [0.10, 0.30, 0.95, 0.75], (0.20, 0.71))
    assert v.tolist() == ['absent', 'refer', 'present', 'refer']
    assert C.decide([0.0, 1.0], [0.0, 1.0], (None, None)).tolist() == ['refer', 'refer']
    assert C.decide(0.2, 0.2, (0.2, 0.71)).tolist() == ['absent']                 # the limit itself is within


def test_the_limit_is_passed_no_more_often_than_promised():
    # 2000 ill people with p even on [0, 1]: a limit t misses the share t, so with 10.5 % allowed the last good limit is 0.105.
    # The rule may pass it in at most 2.5 % of the studies; a limit chosen by the observed share passes it in about half.
    rng, over, naive = np.random.RandomState(0), 0, 0
    for _ in range(400):
        p = rng.rand(2000)
        t = C.set_limits(p, p, np.ones(2000), 0.105, 0.105)[0]
        over += t is not None and t > 0.105 + 1e-9
        naive += max(t for t in C.OUT_GRID if (p <= t).mean() <= 0.105) > 0.105 + 1e-9
    assert over <= 0.05 * 400 and naive > 0.35 * 400, (over, naive)


def test_one_case_per_person():
    people = np.array(['a', 'a', 'b', 'c', 'c', 'c'])
    keep = C.one_per_person(people)
    assert sorted(people[keep]) == ['a', 'b', 'c'] and (C.one_per_person(people) == keep).all()


def test_recalibration_finds_slope_and_offset():
    p = np.linspace(0.02, 0.98, 50)
    assert near(C.fit_recalibration(p, 1 / (1 + np.exp(-(2 * C.logit(p) + 1)))), (2, 1), 1e-5)
    # an overconfident network: logits from -15 to 15 where a tenth of them is right. A full Newton step from slope 1 overshoots.
    p = 1 / (1 + np.exp(-np.linspace(-15, 15, 50)))
    assert near(C.fit_recalibration(p, 1 / (1 + np.exp(-(0.1 * C.logit(p) + 0.5)))), (0.1, 0.5), 1e-5)
    assert near(C.recalibrate(0.5, (2, 1)), 0.7310586)                            # sigmoid(1)
    assert C.recalibrate(None, (2, 1)) is None


def test_a_network_that_ranks_the_wrong_way_round_is_refused():
    p = np.linspace(0.02, 0.98, 50)
    with pytest.raises(ValueError, match='turns the order'):
        C.fit_recalibration(p, 1 - p)


def test_the_interval_needs_sampled_passes():
    with pytest.raises(ValueError, match='Bayesian'):
        C.ends(dict(p=np.array([0.5]), low=None, high=None), 'interval')


# ------------------------------------------------------------------ calibrate: recalibration and limits together, several findings
def two_groups():
    """168 cases with two values of p. 70 at the lower one: 17 with the finding, 53 without. 98 at the higher one: 73 with, 25 without.
    Two values and two numbers to fit: the recalibrated values are the shares of the groups, 17 / 70 = 0.2429 and 73 / 98 = 0.7449,
    whatever the network said. 90 cases with the finding, 78 without."""
    p = np.repeat([0.10, 0.60], [70, 98])
    y = np.concatenate([np.repeat([1, 0], [17, 53]), np.repeat([1, 0], [73, 25])])
    return p, y


def test_calibrate_one_finding():
    # Ruling out: up to 0.242 none of the 90 with the finding is below (bound 1 - 0.025 ^ (1 / 90) = 4.0 %); from 0.243 on 17 of 90 are.
    # Ruling in: from 0.745 none of the 78 without it is above (bound 1 - 0.025 ^ (1 / 78) = 4.6 %); down to 0.744 25 of 78 are.
    p, y = two_groups()
    out = C.calibrate(p[None, :, None], y[:, None], ['A'])
    a = out['findings']['A']
    assert a['limits'] == {'probability': [0.242, 0.745]} and (a['ill'], a['healthy']) == (90, 78) and out['cases'] == 168 and out['samples'] == 1
    assert near(C.recalibrate(np.array([0.10, 0.60]), a['recalibration']), [17 / 70, 73 / 98], 1e-7)


def test_the_chance_of_wrong_limits_is_shared_between_the_findings():
    # The same finding twice. Each gets half the chance: ruling in now needs 1 - 0.0125 ^ (1 / 78) = 5.5 % <= 5 %, which fails, so that side
    # closes; ruling out needs 1 - 0.0125 ^ (1 / 90) = 4.8 %, which holds.
    p, y = two_groups()
    out = C.calibrate(np.stack([p, p], 1)[None], np.stack([y, y], 1), ['A', 'B'])
    assert out['findings']['A']['limits'] == out['findings']['B']['limits'] == {'probability': [0.242, None]}


def test_one_case_per_person_in_calibrate():
    # every case twice, from the same person: counted as they come, 156 cases without the finding would open the side that 78 keep closed
    p, y = two_groups()
    twice = lambda a: np.concatenate([a, a])  # noqa: E731
    out = C.calibrate(np.stack([twice(p), twice(p)], 1)[None], np.stack([twice(y), twice(y)], 1), ['A', 'B'], people=twice(np.arange(168)))
    assert out['cases'] == 168 and out['findings']['A']['limits'] == {'probability': [0.242, None]}


def test_cases_with_an_unknown_answer_are_left_out_for_that_finding():
    # 40 more cases at the higher value whose answer for A is not known: A's limits stay; counted as without the finding they would move them
    p, y = two_groups()
    p2, y2 = np.concatenate([p, np.full(40, 0.60)]), np.concatenate([y, np.full(40, np.nan)])
    out = C.calibrate(p2[None, :, None], y2[:, None], ['A'])
    assert out['findings']['A']['limits'] == {'probability': [0.242, 0.745]} and out['findings']['A']['healthy'] == 78 and out['cases'] == 208


def test_a_bayesian_network_gets_limits_by_interval_and_by_probability():
    # two passes per case, 0.02 below and above the two values: the recalibrated means are the shares again
    p, y = two_groups()
    out = C.calibrate(np.stack([p - 0.02, p + 0.02])[:, :, None], y[:, None], ['A'])
    limits = out['findings']['A']['limits']
    assert set(limits) == {'interval', 'probability'} and limits['probability'] == [0.242, 0.745] and out['samples'] == 2
    # by the interval the high end must be below the limit for ruling out, so that limit lies above the one by the probability, and the other one below
    assert limits['interval'][0] > 0.242 and limits['interval'][1] < 0.745


def test_a_finding_that_cannot_be_calibrated_stays_closed_and_says_why():
    # Three findings, so each has a third of the chance: for A, no error among 90 gives the bound 1 - (0.05 / 6) ^ (1 / 90) = 5.2 %.
    # With 10 % allowed A's limit for ruling out stands at 0.242 as before: the two findings that fail do not close it.
    p, y = two_groups()
    out = C.calibrate(np.stack([p, p, p], 1)[None], np.stack([y, np.zeros(168), 1 - y], 1), ['A', 'never seen', 'upside down'], missed=0.10)
    assert out['findings']['never seen']['limits'] == {'probability': [None, None]} and 'only one answer' in out['findings']['never seen']['problem']
    assert out['findings']['upside down']['limits'] == {'probability': [None, None]} and 'turns the order' in out['findings']['upside down']['problem']
    assert out['findings']['A']['limits']['probability'][0] == 0.242 and 'problem' not in out['findings']['A']
    assert C.calibrate(np.stack([p, p, p], 1)[None], np.stack([y, np.zeros(168), 1 - y], 1), ['A', 'b', 'c'])['findings']['A']['limits']['probability'][0] is None


def test_calibrate_refuses_wrong_shapes_and_values():
    p, y = two_groups()
    with pytest.raises(ValueError, match='expected samples'):
        C.calibrate(p[None, :, None], y, ['A'])
    with pytest.raises(ValueError, match='y must be'):
        C.calibrate(p[None, :, None], (y * 2)[:, None], ['A'])
