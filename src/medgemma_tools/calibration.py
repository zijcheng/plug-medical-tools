"""The referral rule: which cases a tool may report by itself. Set on validation cases, with a limit on the error.

One finding, two limits t_out < t_in:
    'absent'   when even the high end of the case is at most t_out      (ruled out)
    'present'  when even the low end of the case is at least t_in       (ruled in)
    'refer'    otherwise: a doctor reads the case
The ends are those of the interval of the sampled passes (by='interval', Bayesian networks only) or both the probability
(by='probability', any network). So deterministic and Bayesian tools follow ONE rule and can be compared: at the same
allowed error, which of them reports more cases by itself?

What is limited. Two errors, each as a share of the people it can happen to:
    missed         of the cases WITH the finding, the share reported as absent
    false_alarm    of the cases WITHOUT it, the share reported as present
A referred case counts as right (the doctor is taken to be right). Both shares are free of how common the finding is,
which differs between hospitals. "At most 5 % of the cases reported as absent are ill" is not: where few are ill, it
lets a large share of them go out unseen.

How. t_out is the largest value of a fixed grid at which `missed` is SHOWN to be at most the allowed share, t_in the
smallest at which `false_alarm` is. "Shown": the one-sided Clopper-Pearson upper bound at delta / 2 a side is below it,
so a limit that merely looks good on few cases is not taken. Each error only grows as its limit is loosened, so no
correction for having tried many limits is due (risk-controlling prediction sets, Bates et al. 2021). A tool with several
findings shares delta between them.

What follows. With probability 1 - delta both hold for new cases OF THE SAME KIND AS THE VALIDATION CASES, one per
person (people must be independent: one_per_person). For pooled hospitals: for their mixture, not for each of them.
NOTHING is promised for another hospital, scanner or population; measure there (evaluate.py).
A side on which no limit can be shown to hold stays closed (None): every such case is referred.

Interval or probability? For each, `calibrate` writes down the share of the validation cases it decides without a doctor
('decided'): of every finding, and of all findings at once, because a case goes out as a whole. Both keep the same allowed
errors, so the larger share is the mark of the better measure of uncertainty. `by` chooses. If the averaged probability is
right, no rule decides more cases than two limits on it (Sadinle et al., JASA 2019): what the weights do not know is in it
already, because passes that disagree draw the average towards the middle. Each of the two holds with probability
1 - delta; the one picked for its share on these same cases, with 1 - 2 delta.

Before the limits are set, the probabilities are recalibrated on the same cases (two numbers per finding: slope and
offset on the logit). The map rises with p, so it moves the ends of an interval as it moves the probability.
"""
import numpy as np
from scipy.special import betaincinv, expit

from . import uncertainty as U

OUT_GRID = np.round(np.arange(0.001, 0.500, 0.001), 3)       # limits for ruling out: the useful ones lie at a few per cent, so the steps are fine
IN_GRID = np.round(np.arange(0.501, 1.000, 0.001), 3)        # for ruling in: a finding reported as present is more likely than not


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def fit_recalibration(p, y, steps=100):
    """(a, b) of sigmoid(a logit(p) + b) with the highest likelihood on validation cases. Newton's method; a step that
    does not raise the likelihood is halved (a full step can overshoot and run away)."""
    x, y, w = np.stack([logit(p), np.ones(len(p))], 1), np.asarray(y, dtype=np.float64), np.array([1.0, 0.0])
    loss = lambda w: np.sum(np.logaddexp(0, x @ w) - y * (x @ w))  # noqa: E731
    for _ in range(steps):
        q = expit(x @ w)
        step = np.linalg.solve((x * (q * (1 - q))[:, None]).T @ x + 1e-9 * np.eye(2), x.T @ (y - q))
        while loss(w + step) > loss(w) and np.abs(step).max() > 1e-10:
            step = step / 2
        w = w + step
        if np.abs(step).max() < 1e-9:
            break
    else:
        raise ValueError('recalibration did not settle')
    if w[0] <= 0:
        raise ValueError('recalibration turns the order of the cases round (slope %.3f): the network does not rank them' % w[0])
    return float(w[0]), float(w[1])


def recalibrate(p, ab):
    """rising in p, so the ends of an interval are mapped as the probability is"""
    return None if p is None else expit(ab[0] * logit(p) + ab[1])


def upper_bound(errors, n, delta):
    """one-sided Clopper-Pearson upper bound of an error share at confidence 1 - delta (1 where there is no case, or only errors)"""
    errors, n = np.asarray(errors, dtype=float), np.asarray(n, dtype=float)
    some = errors < n
    return np.where(some, betaincinv(errors + 1, np.where(some, n - errors, 1.0), 1 - delta), 1.0)


def named(people):
    """who each case is from: a case without a name (None) is from somebody of its own. None if no case has one"""
    if people is None or all(who is None for who in people):
        return None
    return ['case %d, nobody named' % n if who is None else str(who) for n, who in enumerate(people)]


def one_per_person(people, seed=0):
    """index of one case per person, a fixed draw"""
    order = np.random.RandomState(seed).permutation(len(people))
    return np.sort(order[np.unique(np.asarray(people)[order], return_index=True)[1]])


def ends(case, by):
    """(low end, high end) of every case: the interval's, or twice the probability"""
    if by == 'probability' or case['low'] is None:
        if by == 'interval':
            raise ValueError('by=interval needs the sampled passes of a Bayesian network')
        return case['p'], case['p']
    return case['low'], case['high']


def set_limits(low, high, y, missed, false_alarm, delta=0.05):
    """(t_out, t_in) from validation cases, one per person; None for a side that stays closed"""
    low, high, y = np.asarray(low), np.asarray(high), np.asarray(y).astype(bool)
    below, above = high[y][:, None] <= OUT_GRID, low[~y][:, None] >= IN_GRID          # the ill reported as absent; the healthy reported as present
    out = OUT_GRID[upper_bound(below.sum(0), len(below), delta / 2) <= missed]
    in_ = IN_GRID[upper_bound(above.sum(0), len(above), delta / 2) <= false_alarm]
    return (float(out.max()) if len(out) else None), (float(in_.min()) if len(in_) else None)


def decide(low, high, limits):
    """'absent', 'present' or 'refer' of every case"""
    low, high = np.atleast_1d(low), np.atleast_1d(high)
    out = np.full(low.shape, 'refer', dtype=object)
    if limits[0] is not None:
        out[high <= limits[0]] = 'absent'
    if limits[1] is not None:
        out[low >= limits[1]] = 'present'
    return out


def calibrate(samples, y, findings, people=None, missed=0.05, false_alarm=0.05, delta=0.05, level=0.95):
    """Recalibration and limits of every finding of one tool.

    samples   [S, n, findings]: the probabilities of S passes for n validation cases (S = 1: a deterministic network)
    y         [n, findings]: 1 with the finding, 0 without, nan where it is not known (such a case is left out for that finding)
    people    [n], optional: who each case is from; one case per person is kept, and every case that names nobody
    A finding whose limits cannot be set (the cases hold one answer only, or the network ranks them the wrong way round)
    stays closed on both sides and says why under 'problem': every case is referred for it."""
    samples, y = np.asarray(samples, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if samples.ndim != 3 or samples.shape[2] != len(findings) or y.shape != samples.shape[1:]:
        raise ValueError('expected samples [S, n, %d] and y [n, %d], got %s and %s' % (len(findings), len(findings), samples.shape, y.shape))
    if not np.isin(y[np.isfinite(y)], (0, 1)).all():
        raise ValueError('y must be 1 (finding present), 0 (absent) or nan (not known)')
    people = named(people)
    keep = np.arange(len(y)) if people is None else one_per_person(people)
    raw, y = U.summarise(samples[:, keep], level), y[keep]
    modes = ('interval', 'probability') if len(samples) > 1 else ('probability',)
    out = dict(cases=int(len(keep)), samples=int(len(samples)), level=level,
               allowed=dict(missed=missed, false_alarm=false_alarm, delta=delta), findings={})
    every = {by: np.ones(len(keep), dtype=bool) for by in modes}                 # the cases that are decided for all findings so far
    for j, finding in enumerate(findings):
        known = np.isfinite(y[:, j])
        truth = y[known, j] == 1
        one = dict(ill=int(truth.sum()), healthy=int((~truth).sum()))
        try:
            if not (truth.any() and (~truth).any()):
                raise ValueError('the validation cases hold only one answer for it')
            ab = fit_recalibration(raw['p'][known, j], truth)
            case = {k: None if raw[k] is None else recalibrate(raw[k][:, j], ab) for k in ('p', 'low', 'high')}
            # the tool's allowed chance of wrong limits, delta, is shared between its findings
            limits = {by: list(set_limits(*(end[known] for end in ends(case, by)), truth, missed, false_alarm, delta / len(findings))) for by in modes}
            decided = {by: decide(*ends(case, by), limits[by]) != 'refer' for by in modes}
            one.update(recalibration=list(ab), limits=limits, decided={by: float(decided[by].mean()) for by in modes})
        except ValueError as problem:
            decided = {by: np.zeros(len(keep), dtype=bool) for by in modes}
            one.update(recalibration=None, limits={by: [None, None] for by in modes}, decided={by: 0.0 for by in modes}, problem=str(problem))
        every = {by: every[by] & decided[by] for by in modes}
        out['findings'][finding] = one
    return dict(out, decided={by: float(every[by].mean()) for by in modes})
