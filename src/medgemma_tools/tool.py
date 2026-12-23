"""A medical tool the agent can call: a classifier with its uncertainty and, once calibrated, its referral rule.

    @medical_tool(name=..., description=..., labels=[...])        a function that returns probabilities becomes a tool
    ClassifierTool(predict, name, description, labels)            the same without the decorator
    ClassifierTool.from_torch(network, name, description, labels) a torch network (torch_tools.py)
    tool_from_card('card.yaml')                                   a tool described in a file (cards.py)
    class MyTool(MedicalTool)                                     anything else

One road for every classifier. `predict` gives the probabilities of one case: one pass of a deterministic network, or S
sampled passes of a Bayesian one. From the samples follow the probability, its entropy and, for S > 1, the interval and
the model uncertainty (uncertainty.py). After `calibrate` the probability is recalibrated and each finding gets the
verdict of the validated rule (calibration.py): 'absent', 'present' or 'refer'.

Limits belong to ONE version of a network. After the network is trained further (the next stage of continual learning)
they say nothing about the new weights and must be made again: give the tool a `version` and limits of another version
are refused.

A tool that has been shown the images it knows (`learn_known`, known.py) also refers a case that is unlike all of them,
whatever its numbers are.
"""
import json
import re
import warnings

import numpy as np

from . import calibration as C
from . import uncertainty as U
from .known import REFUSED, Known

UNLIKE = 'this_case'            # where a tool's answer says that the case is unlike those it knows


class MedicalTool:
    """What the agent needs from a tool. ClassifierTool below does classifiers; subclass this for anything else.

        name, description    how the language model sees the tool (the name must be a plain function name)
        modality             what a case is, in words: 'chest radiograph'
        findings             the yes/no findings it answers; [] for a tool that only informs (image quality, a measurement)
        first                True: a tool that shows where to look (segment.py). The model calls it before the others, and is
                             shown the picture its `read(case)` returns before any other tool speaks
        validated            True if its verdicts come from limits set by `calibrate`
        run(case)            -> (what the model is told: a dict that json can write,
                                 {finding: 'absent' | 'present' | 'refer' | None})
    A verdict None says: this tool has no limits for the finding, so nothing checks the model's word on it."""
    name = description = ''
    modality = 'image'
    findings = ()
    validated = False
    first = False

    def schema(self):
        """the tool as the language model is shown it"""
        return {'type': 'function', 'function': {'name': self.name, 'description': self.description, 'parameters': {
            'type': 'object', 'properties': {'case_id': {'type': 'string', 'description': 'the case to examine'}}, 'required': ['case_id']}}}

    def run(self, case):
        raise NotImplementedError

    def describe(self):
        """what a decision depends on in this tool; results made with another description are not mixed into one file"""
        return dict(name=self.name, description=self.description, findings=list(self.findings))


def upright(image):
    """A PIL image turned the way its camera was held, which a camera notes beside the pixels; anything else as it is. The language
    model, the pages and the validation cases see it like that, so the network has to. A note that cannot be read turns nothing."""
    if not hasattr(image, 'getexif'):
        return image
    from PIL import ImageOps
    try:
        return ImageOps.exif_transpose(image) if image.getexif().get(0x0112, 1) != 1 else image
    except Exception:                                            # damaged notes; damaged pixels are noticed where they are read
        return image


def as_samples(p, labels):
    """the probabilities of ONE case as [S, labels]. A number or [labels] is one pass; [S, labels] is S passes; for a
    tool with a single label [S] is S passes too."""
    p = np.asarray(p, dtype=np.float64)
    if p.ndim == 0:
        p = p[None, None]
    elif p.ndim == 1:
        if len(p) != labels and labels != 1:
            raise ValueError('expected %d probabilities, one per label, got %d' % (labels, len(p)))
        p = p[None, :] if len(p) == labels else p[:, None]
    if p.ndim != 2 or p.shape[1] != labels:
        raise ValueError('expected probabilities of shape [%d] or [passes, %d], got %s' % (labels, labels, p.shape))
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError('probabilities must lie between 0 and 1 (are these logits? pass them through a sigmoid or softmax first)')
    return p


def drawn(draws):
    """the random numbers a network draws, in words"""
    return 'the random numbers of seed %s on %s' % (draws['seed'], draws.get('device', 'a kind of device that is not named')) if 'seed' in draws else 'new random numbers for every case'


class ClassifierTool(MedicalTool):
    """A classifier as a tool.

    predict       function: the case's input (case[input], by default the image) -> probabilities of one case, as
                  as_samples reads them. One pass = deterministic; several = Bayesian.
    labels        one name per output of the network, in its order
    exclude       labels that are no findings and are not reported: 'No Finding', 'Normal'
    report        or the other way round: the only labels to report
    by            'interval' or 'probability': what the limits are held against (default: the interval where there is one)
    show_limits   False: the model is told the numbers but not the limits and the verdict (an experiment; the guard still uses them)
    trained_on    names of the sites the network was trained on; a case with a 'site' is then told whether it is one of them
    version       any text that names this version of the network; limits of another version are refused
    variance      True: the model is also told the variance of the passes and its root, the standard deviation (several passes only)
    signs         {name: how it looks}: what the model itself is to look for in the image, before it knows a number (report.py)
    questions     what it is to describe first, one question each; mild: signs that may be there although every finding is absent
    Outputs of a softmax (one class per case) work as they are: every reported class is read as a yes/no finding."""

    def __init__(self, predict, name, description, labels, exclude=(), report=None, modality='image', input='image', limits=None,
                 by=None, show_limits=True, trained_on=None, version=None, level=0.95, variance=False, signs=None, questions=(), mild=()):
        if not re.fullmatch(r'[A-Za-z_][\w.-]*', name or ''):
            raise ValueError('a tool name is a plain function name the model can call (letters, digits, _), got %r' % (name,))
        labels = [labels] if isinstance(labels, str) else list(labels)
        if not labels or len(set(labels)) != len(labels) or not all(isinstance(f, str) and f.strip() for f in labels):
            raise ValueError('labels: one distinct name per output of the network')
        exclude = [exclude] if isinstance(exclude, str) else list(exclude)
        unknown = [f for f in exclude + list(report or []) if f not in labels]
        if unknown:
            raise ValueError('not among the labels: %s' % ', '.join(unknown))
        self.predict, self.name, self.description, self.modality, self.input = predict, name, description, modality, input
        self.labels = labels
        self.findings = [f for f in labels if f not in exclude and (report is None or f in report)]
        if not self.findings:
            raise ValueError('no finding is left to report')
        self.index = [labels.index(f) for f in self.findings]
        self.show_limits, self.trained_on, self.version, self.level, self.variance = show_limits, trained_on, version, level, bool(variance)
        self.signs, self.questions, self.mild = dict(signs or {}), list(questions), list(mild)
        if [s for s in self.mild if s not in self.signs]:
            raise ValueError('mild: not among the signs: %s' % ', '.join(s for s in self.mild if s not in self.signs))
        self.limits, self.known, self._by = None, None, by
        if limits is not None:
            self.use_limits(limits) if isinstance(limits, dict) else self.load_limits(limits)

    @classmethod
    def from_torch(cls, model, name, description, labels, samples=1, activation='sigmoid', preprocess=None, mc_dropout=False,
                   autocast=None, device=None, seed=None, **options):
        """A torch network (or a list of them: an ensemble) as a tool. See torch_tools.TorchPredictor for the arguments."""
        from .torch_tools import TorchPredictor
        return cls(TorchPredictor(model, samples, activation, preprocess, mc_dropout, autocast, device, seed), name, description, labels, **options)

    # ------------------------------------------------------------------ the network
    def look(self, case, check=True):
        """([S, labels] probabilities of one case, its features): worked out before (case['samples'][tool name] and, for a tool
        with known images, case['features'][tool name]: thousands of cases can be evaluated without running the network
        again) or by the network now. The features are asked for only where they are held against known images."""
        given, check = (case.get('samples') or {}).get(self.name), check and self.known is not None
        features = (case.get('features') or {}).get(self.name) if check and given is not None else None        # else `features` may be a field some tool reads
        if given is None and self.input not in case:
            raise KeyError("the case has no %r for the tool %s" % (self.input, self.name))
        if given is None and check:
            given, features = self.predict.look(upright(case[self.input]))
        elif given is None:
            given = self.predict(upright(case[self.input]))
        elif check and features is None:
            raise KeyError("the case brings its samples but not its features: whether it is like the images %s knows cannot be told. Without "
                           "that check: tool.known = None" % self.name)
        return as_samples(given, len(self.labels)), features

    def samples(self, case):
        """[S, labels]: the probabilities alone, as `calibrate` needs them"""
        return self.look(case, check=False)[0]

    def predict_many(self, cases):
        """[S, n, labels] for a list of cases, ready for `calibrate`"""
        return np.stack([self.samples(case) for case in cases], 1)

    # ------------------------------------------------------------------ the limits
    @property
    def by(self):
        if self._by:
            return self._by
        some = next(iter(self.limits['findings'].values()))['limits'] if self.limits else {}
        return 'interval' if 'interval' in some else 'probability'

    @property
    def validated(self):
        return bool(self.limits and self.limits.get('validated'))

    @property
    def draws(self):
        """{'seed': the number, 'device': 'cuda', 'mps' or 'cpu'} where a torch network draws the same random numbers for every case. From
        the same seed each kind of device draws others. Limits belong to these draws."""
        seed, device = (getattr(self.predict, name, None) for name in ('seed', 'device'))
        return {} if seed is None or not hasattr(device, 'type') else dict(seed=seed, device=device.type)

    def made_from(self, draws=True):
        """what limits belong to; without the draws, what known images belong to: for their features nothing is drawn"""
        return dict(tool=self.name, findings=self.findings, version=self.version, **(self.draws if draws else {}))

    def need_version(self, what):
        if self.version is None:
            warnings.warn('%s has no version, so %s of other weights would be taken for its own. Name the weights: version="stage 3"' % (self.name, what), stacklevel=3)

    def calibrate(self, probabilities, y, people=None, missed=0.05, false_alarm=0.05, delta=0.05):
        """Set recalibration and limits on validation cases (calibration.py says what they promise), and use them.

        probabilities   [S, n, labels] or, for one pass, [n, labels]: every label of the network, as `predict_many` gives them. For a
                        tool with a seed: worked out with this seed on this kind of device, or the limits are those of other weights
        y               [n, labels]: 1 / 0, nan where not known; [n] for a network with one label
        people          [n], optional: who each case is from (one case per person is kept)
        missed, false_alarm   the allowed shares: a clinical decision, not a default to keep"""
        p, y = np.asarray(probabilities, dtype=np.float64), np.asarray(y, dtype=np.float64)
        if p.ndim == 1 and len(self.labels) == 1:
            p = p[:, None]
        p = p[None] if p.ndim == 2 else p
        y = y[:, None] if y.ndim == 1 else y
        if p.ndim != 3 or p.shape[2] != len(self.labels) or y.shape != p.shape[1:]:
            raise ValueError('expected probabilities [passes, n, %d] and y [n, %d], got %s and %s' % (len(self.labels), len(self.labels), p.shape, y.shape))
        limits = C.calibrate(p[:, :, self.index], y[:, self.index], self.findings, people, missed, false_alarm, delta, self.level)
        return self.use_limits(dict(made_from=self.made_from(), validated=True, **limits))

    def set_limits(self, absent_below=None, present_above=None, findings=None):
        """Limits set by hand, for trying things out: nothing is promised, and the answer says so. They are held
        against the numbers as the network gives them (no recalibration): the probability, or the ends of the interval
        for a tool made with by='interval'. None leaves a side closed. `findings`: only these (default: all)."""
        if self.limits is None or self.validated:
            self.limits = dict(made_from=self.made_from(), validated=False, samples=None, findings={})
        for finding in ([findings] if isinstance(findings, str) else findings or self.findings):
            if finding not in self.findings:
                raise ValueError('not a finding of %s: %s' % (self.name, finding))
            self.limits['findings'][finding] = dict(recalibration=None, limits={self._by or 'probability': [absent_below, present_above]})
        return self.limits

    def use_limits(self, limits):
        """take limits made before; refused if they were made for other findings, another version of the network or other draws of its weights"""
        theirs, ours = limits.get('made_from') or {}, self.made_from()
        if theirs != ours and {k: v for k, v in theirs.items() if k not in ('seed', 'device')} == self.made_from(draws=False):
            raise ValueError('%s: these limits were set with %s, and the tool reads with %s: calibrate again with the same seed on the same kind of device. Or leave the seed '
                             'out, there and here: limits set without one hold on every kind of device.'
                             % (self.name, drawn(theirs), drawn(ours)))
        if theirs != ours:
            raise ValueError('%s: these limits were made from another network or other findings (%s), not from %s. Limits belong to one '
                             'version of a network: calibrate again.' % (self.name, json.dumps(theirs), json.dumps(ours)))
        some = next(iter(limits['findings'].values()))['limits'] if limits['findings'] else {}
        if self._by and limits['findings'] and self._by not in some:
            raise ValueError('%s: no limits by %s (a deterministic network has no interval)' % (self.name, self._by))
        self.limits = limits
        return limits

    def save_limits(self, path):
        self.need_version('limits')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.limits, f, indent=1)

    def load_limits(self, path):
        self.need_version('limits')
        with open(path, encoding='utf-8') as f:
            return self.use_limits(json.load(f))

    # ------------------------------------------------------------------ the images it knows
    def learn_known(self, cases, refused=REFUSED):
        """Show the tool images of the kind it is for (cases, as for `run`; no truth is needed, but 'person' where one person has
        several). From now on it refers every case that is unlike all of them; about a share `refused` of the usual cases with it."""
        if not hasattr(self.predict, 'features'):
            raise ValueError('%s: only a tool on a torch network (from_torch, or a card whose loader returns one) can tell which images it knows' % self.name)
        features, people = [], []
        for case in cases:
            features.append(self.predict.features(upright(case[self.input])))
            people.append(case.get('person'))
        self.known = Known.learn(features, C.named(people), refused, self.made_from(draws=False))
        return self.known

    def load_known(self, path):
        self.need_version('known images')
        known = Known.load(path)
        if known.made_from != self.made_from(draws=False):
            raise ValueError('%s: the known images in %s were read by another network (%s), not by %s. Other weights read other features: '
                             'make them again.' % (self.name, path, json.dumps(known.made_from), json.dumps(self.made_from(draws=False))))
        self.known = known
        return known

    # ------------------------------------------------------------------ the answer
    def read(self, samples):
        """samples [S, n, findings] of the REPORTED findings -> {finding: {'p', 'low', 'high', 'entropy',
        'model_uncertainty', 'variance', 'verdict'}}, arrays over the n cases. 'verdict' is None for a finding without limits, 'variance'
        (of the passes, on the scale of the probability) for a single pass."""
        samples = np.asarray(samples, dtype=np.float64)
        if self.limits and self.by == 'interval' and self.limits.get('samples') not in (None, len(samples)):
            raise ValueError('%s: the limits were set with %d passes per case, this case has %d; an interval of other passes is another interval'
                             % (self.name, self.limits['samples'], len(samples)))
        raw, out = U.summarise(samples, self.level), {}
        for j, finding in enumerate(self.findings):
            how = self.limits['findings'].get(finding) if self.limits else None
            ab = how['recalibration'] if how else None
            f = {k: None if raw[k] is None else raw[k][:, j] if ab is None else C.recalibrate(raw[k][:, j], ab) for k in ('p', 'low', 'high')}
            f['entropy'] = U.entropy(f['p'])
            f['model_uncertainty'] = None if raw['model_uncertainty'] is None else raw['model_uncertainty'][:, j]
            f['variance'] = U.variance(samples[:, :, j] if ab is None else C.recalibrate(samples[:, :, j], ab))
            f['verdict'] = C.decide(*C.ends(f, self.by), how['limits'][self.by]) if how else None
            out[finding] = f
        return out

    def verdicts(self, probabilities):
        """the rule of the limits alone, without a language model: probabilities [S, n, labels] or [n, labels] -> {finding: verdict of
        every case}. Whether a case is like the known images cannot be told from its probabilities: `run` looks at that too."""
        p = np.asarray(probabilities, dtype=np.float64)
        p = p[None] if p.ndim == 2 else p
        return {finding: f['verdict'] for finding, f in self.read(p[:, :, self.index]).items()}

    def run(self, case):
        """(what the model is told, the rule's verdict per finding). A case unlike all known images is one for a doctor."""
        samples, features = (self.samples(case), None) if self.known is None else self.look(case)
        samples, strange = samples[:, self.index], self.known is not None and self.known.strange(features)
        answer, verdicts = {'findings': []}, {}
        if strange:
            answer[UNLIKE] = 'unlike every image this tool knows' + (' (distance to the nearest %.3g, allowed %.3g): its numbers mean nothing here, a doctor reads' % (
                self.known.distance(features), self.known.limit) if self.show_limits else '')
        for finding, f in self.read(samples[:, None]).items():
            one = {'finding': finding, 'probability': round(float(f['p'][0]), 3), 'entropy_bits': round(float(f['entropy'][0]), 3)}
            if f['low'] is not None:
                one['interval_%d' % round(100 * self.level)] = [round(float(f['low'][0]), 3), round(float(f['high'][0]), 3)]
                one['model_uncertainty_bits'] = round(float(f['model_uncertainty'][0]), 4)
                if self.variance:
                    one['variance'], one['standard_deviation'] = float('%.2g' % f['variance'][0]), float('%.2g' % np.sqrt(f['variance'][0]))
            verdicts[finding] = 'refer' if strange else None if f['verdict'] is None else str(f['verdict'][0])
            if f['verdict'] is not None and self.show_limits:
                t_out, t_in = self.limits['findings'][finding]['limits'][self.by]
                ends = ('upper end of the interval', 'lower end of the interval') if self.by == 'interval' else ('probability', 'probability')
                one['validated_limits' if self.validated else 'limits_set_by_hand_not_validated'] = {
                    'absent_if': 'never' if t_out is None else '%s <= %.3f' % (ends[0], t_out),
                    'present_if': 'never' if t_in is None else '%s >= %.3f' % (ends[1], t_in), 'otherwise': 'a doctor reads'}
                # the verdict in words as well as the limits: a model left to compare the numbers itself gets it wrong now and then
                one['verdict_of_the_validated_rule' if self.validated else 'verdict_of_the_rule'] = (
                    'an image of another kind: a doctor reads' if strange else 'not certain enough: a doctor reads' if verdicts[finding] == 'refer' else verdicts[finding])
            answer['findings'].append(one)
        answer['network'] = 'Bayesian' if len(samples) > 1 else 'deterministic: it reports no uncertainty of its own weights'
        if self.trained_on is not None and case.get('site'):
            answer['case_from_a_site_the_network_was_trained_on'] = case['site'] in self.trained_on
        return answer, verdicts

    def describe(self):
        more = {} if self.known is None else dict(known=self.known.describe())           # without them the description stays what it was
        more.update({k: v for k, v in dict(variance=self.variance, signs=self.signs, questions=self.questions, mild=self.mild).items() if v})
        limits = self.limits and dict({k: v for k, v in self.limits.items() if k != 'decided'}, findings={
            finding: {k: v for k, v in one.items() if k != 'decided'} for finding, one in self.limits['findings'].items()})      # the shares decide nothing
        return dict(MedicalTool.describe(self), limits=limits, by=self.by, show_limits=self.show_limits, version=self.version, **self.draws, **more)


def medical_tool(name, description, labels, **options):
    """Above a function that takes the case's input (the image) and returns probabilities, this makes it a tool:

        @medical_tool(name='classify_pneumonia', description='Reads one chest radiograph ...', labels=['pneumonia'])
        def classify_pneumonia(image):
            return network(image)             # [labels], or [passes, labels] for a Bayesian network
    """
    return lambda function: ClassifierTool(function, name, description, labels, **options)
