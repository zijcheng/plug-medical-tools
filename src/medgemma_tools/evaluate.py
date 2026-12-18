"""How many cases go out without a doctor, and how many of those are wrong. Reads the records of Agent.run_dataset.

Columns
    automatic     share of the cases reported without a doctor
    missed        of the cases WITH the finding, the share reported as absent
    false_alarm   of the cases WITHOUT it, the share reported as present
    wrong         of the reports that went out, the share that is wrong
A referred case counts as right (the doctor is taken to be right). missed and false_alarm are what the limits hold down
(calibration.py). Intervals: 95 %, people drawn with replacement, so one person's cases stay together.

Arms, on the same cases
    network    the network's answer at a probability of 0.5, nothing referred
    rule       the tools' limits without a language model
    model      the language model's own decision (no valid decision = referred)
    guarded    the model's decision after the guard: the system as built
A case goes out as a whole or not at all: with several findings the rule reports a case only if EVERY finding is within
its limits. The arm 'rule, finding alone' (shown when there are several findings) is the finding's own verdict whatever
the others say; it tells which finding holds the cases back.
"""
import csv
import json

import numpy as np

COLUMNS = ('automatic', 'missed', 'false_alarm', 'wrong')
ARMS = ('network', 'rule', 'model', 'guarded')
ALONE = 'rule, finding alone'


def counts(verdict, y):
    """[cases, automatic, absent and ill, present and healthy, ill] of every case"""
    v, y = np.asarray(verdict), np.asarray(y).astype(bool)
    a, p = v == 'absent', v == 'present'
    return np.stack([np.ones(len(v)), a | p, a & y, p & ~y, y], 1).astype(float)


def shares(c):
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.stack([c[..., 1] / c[..., 0], c[..., 2] / c[..., 4], c[..., 3] / (c[..., 0] - c[..., 4]), (c[..., 2] + c[..., 3]) / c[..., 1]], -1)


def measure(verdict, y, person, draws=1000):
    """the four columns with their intervals, from the word that goes out for every case ('absent', 'present', 'refer'),
    the truth y, and who each case is from"""
    c = counts(verdict, y)
    _, who = np.unique(np.asarray(person), return_inverse=True)
    per = np.zeros((who.max() + 1, c.shape[1]))
    np.add.at(per, who, c)
    rng = np.random.RandomState(0)
    weights = np.stack([np.bincount(rng.randint(0, len(per), len(per)), minlength=len(per)) for _ in range(draws)])
    boot = shares(weights @ per)
    out = dict(cases=len(c), ill=int(c[:, 4].sum()))
    for j, name in enumerate(COLUMNS):
        b = boot[:, j][np.isfinite(boot[:, j])]
        out[name] = float(shares(c.sum(0))[j])
        out[name + '_low'], out[name + '_high'] = (float(v) for v in np.percentile(b, [2.5, 97.5])) if len(b) else (np.nan, np.nan)
    return out


def read(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def words(cases, finding):
    """{arm: for every case the word that goes out for the finding}"""
    reported = lambda action, present: 'refer' if action != 'report' else 'present' if finding in present else 'absent'  # noqa: E731
    out = {arm: [] for arm in ARMS + (ALONE,)}
    for c in cases:
        rule = c['rule']
        out['network'].append('present' if c['p'][finding] >= 0.5 else 'absent')
        out['rule'].append(rule[finding] if all(v in ('absent', 'present') for v in rule.values()) else 'refer')
        out[ALONE].append(rule[finding] or 'refer')
        out['model'].append(reported(c['model']['action'], c['model']['findings_present']) if c['model'] else 'refer')
        out['guarded'].append(reported(c['action'], c['findings_present']))
    return out


def findings_of(cases):
    return list(cases[0]['rule'])


def score(cases):
    """one row per arm, site and finding"""
    rows, findings = [], findings_of(cases)
    for finding in findings:
        mine = [c for c in cases if (c.get('y') or {}).get(finding) is not None]
        if not mine:
            continue
        word = words(mine, finding)
        sites = list(dict.fromkeys(c['site'] for c in mine if c.get('site') is not None))
        for arm in ARMS + ((ALONE,) if len(findings) > 1 else ()):
            for site in sites + ['all']:
                at = [i for i, c in enumerate(mine) if site in (c.get('site'), 'all')]
                rows.append(dict(arm=arm, site=site, finding=finding, **measure(
                    [word[arm][i] for i in at], [mine[i]['y'][finding] for i in at], ['%s:%s' % (mine[i].get('site'), mine[i]['person']) for i in at])))
    return rows


def show(rows, path=None):
    for r in rows:
        print('%-20s %-10s %-28s %6d  ' % (r['arm'], r['site'], r['finding'][:28], r['cases'])
              + '  '.join('%s %5.1f %% [%4.1f, %4.1f]' % (c, 100 * r[c], 100 * r[c + '_low'], 100 * r[c + '_high']) for c in COLUMNS), flush=True)
    if path and rows:
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(rows)


def summary(cases):
    """how the cases ended, and how often the model decided otherwise than the rule would have"""
    why = [c['why'] for c in cases]
    lines = ['%d cases: %d reported without a doctor, %d referred' % (len(cases), sum(c['action'] == 'report' for c in cases), sum(c['action'] != 'report' for c in cases)),
             '; '.join('%s: %d' % (w, why.count(w)) for w in sorted(set(why)))]
    otherwise = 0
    for c in cases:
        rule_reports = all(v in ('absent', 'present') for v in c['rule'].values())
        ruled = sorted(f for f, v in c['rule'].items() if v == 'present') if rule_reports else None
        said = c['model'] and (c['model']['findings_present'] if c['model']['action'] == 'report' else None)
        otherwise += c['model'] is not None and said != ruled
    lines.append('the model decides otherwise than the rule in %d of %d cases' % (otherwise, len(cases)))
    return lines


def paired(a, b, arm='model', finding=None):
    """Two runs on the same cases (with and without the image, two models, two settings): where does the arm's word differ?
    a, b: the records of the two runs, in any order. Returns {'cases', 'differ', 'ill_differ', 'table': {(word in a, word in b): cases}}"""
    finding = finding or findings_of(a)[0]
    other = {c['id']: c for c in b}
    if len(other) != len(b) or sorted(other) != sorted(c['id'] for c in a):
        raise SystemExit('the two runs are not on the same cases')
    pairs = [(c, other[c['id']]) for c in a]
    if any(c.get('y') != d.get('y') for c, d in pairs):
        raise SystemExit('the two runs do not agree on the truth of their cases')
    first, second = words([c for c, _ in pairs], finding)[arm], words([d for _, d in pairs], finding)[arm]
    table = {}
    for u, v in zip(first, second):
        table[u, v] = table.get((u, v), 0) + 1
    ill = sum(bool((c.get('y') or {}).get(finding)) for (c, _), u, v in zip(pairs, first, second) if u != v)
    return dict(cases=len(pairs), differ=sum(u != v for u, v in zip(first, second)), ill_differ=ill, table=table)


def compare(a, b):
    """the lines of `medgemma-tools compare`"""
    lines = []
    for finding in findings_of(a):
        for arm in ('rule', 'model', 'guarded'):
            r = paired(a, b, arm, finding)
            lines.append('%-28s %-8s differs in %3d of %d cases (%d of them with the finding): ' % (finding[:28], arm, r['differ'], r['cases'], r['ill_differ'])
                         + ', '.join('%s -> %s: %d' % (u, v, n) for (u, v), n in sorted(r['table'].items())))
    return lines
