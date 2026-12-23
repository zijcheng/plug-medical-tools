"""A network that marks WHERE lesions are, as a tool: it shows the language model where to look.

    tool = SegmentationTool(predict, 'mark_lesions', 'Marks the lesions in one photograph of the retina.',
                            kinds=['microaneurysms', 'haemorrhages', 'hard exudates', 'cotton-wool spots'])
    read = tool.read(case)        {'marks': [...], 'picture': the image with the marks drawn in, 'answer': what the model is told}
    Agent(llm, [tool, classifier])          the agent calls it first and shows the model the picture, then the classifier is asked

`predict` gives the probability maps of ONE image: [kinds, h, w] for the one pass of a deterministic network, [S, kinds, h, w] for S
sampled passes of a Bayesian one. The maps cover the whole image, at any size. Where they cover a part of it (a network that reads
the round field of a fundus photograph), `predict` returns (maps, (left, top, width, height)): that part, in pixels of the image.

A MARK is one connected part of the map "mean probability of the kind >= cut" (0.5). Of each mark the tool tells
    kind, place     which lesion, and where: in words ('upper left') and as shares of the image's width and height
    probability     the mean over its pixels of the mean over the passes
    interval        Bayesian network only: the central 95 % interval, over the passes, of (the mean over ITS pixels of that pass):
                    how far the S networks disagree about this very lesion
    certain         once `calibrate` has set limits: True where the low end of the mark (of its interval, or its probability
                    for one pass) reaches the limit of its kind; False: possible, not certain

What the limits promise (mark_limits), kind by kind. Of new images like the validation images, the share on which a 'certain'
mark of the kind lies on no lesion of that kind that a person drew is at most `false_mark`; with probability 1 - delta that is
so for every kind at once. The limit is the smallest value of a grid at which the one-sided Clopper-Pearson bound of that share is
below `false_mark`; the share only falls as the limit rises, so no correction for having tried many limits is due (the argument
of calibration.py). Three things are not promised. The share of images with such a mark of ANY kind: it can be as high as
`false_mark` times the number of kinds. The share among images of one source, where the validation images come from several:
the bound over all images lets a few of them have such a mark, and those few may all be of one small source. And anything
about lesions that get no mark: a marking tool overlooks lesions.

Where the validation images come from several sources (clinics, cameras, data sets), name the source of each (`sources`). A
limit then also keeps every source by itself within `false_mark`, as counted on its own images: a source that plainly fails
raises the limit for all. That is a guard and no promise, for a few images cannot show a share of 5 %; and of images from a
source that the validation images do not hold, nothing is known at all. Every image needs its source: images without one would
be held together as one source of their own, which no clinic or camera is, and are refused.

Limits and the draws of a Bayesian network. Limits set with a seed (the same weights drawn for every image) are those of the
networks that seed draws on that kind of device: with another seed, without one, or on another kind of device (the same seed
draws other weights there) they are refused. Limits set without a seed, with new weights for every validation image, promise
their share on average over the draws: they are taken with any seed and on every kind of device.

A segmentation tool answers no yes / no finding and gives no verdict: what goes out without a doctor is decided by the tools
that have findings and limits, and by the guard. Its marks reach the decision through the model, which is shown the picture and
notes what it sees there before any classifier has given a number (report.py).

numpy, scipy and Pillow only; torch is needed by a `predict` that runs a torch network (SegmentationPredictor).
"""
import json
import re
import warnings

import numpy as np

from . import calibration as C
from .tool import MedicalTool, drawn, upright

GRID = np.round(np.arange(0.001, 1.000, 0.001), 3)              # the limits that are tried for 'certain'
ROWS, COLUMNS = ('upper', '', 'lower'), ('left', '', 'right')
# colours that stand out from the red and orange of tissue and from each other, also for eyes that do not tell red from green
# (after Okabe and Ito's palette, made lighter); a tool with more kinds gives its own
COLOURS = (('light blue', (110, 200, 255)), ('green', (0, 225, 135)), ('white', (255, 255, 255)), ('pink', (245, 135, 225)),
           ('yellow', (255, 235, 60)), ('grey', (170, 170, 170)))


# ------------------------------------------------------------------------------------- the marks
def as_maps(maps, kinds):
    """the probability maps of ONE image as [S, kinds, h, w]: [kinds, h, w] is one pass"""
    maps = np.asarray(maps)
    if maps.ndim == 3:
        maps = maps[None]
    if maps.ndim != 4 or maps.shape[1] != kinds:
        raise ValueError('expected probability maps of shape [%d, h, w] or [passes, %d, h, w], got %s' % (kinds, kinds, maps.shape))
    if not np.isfinite(maps).all() or maps.min() < 0 or maps.max() > 1:
        raise ValueError('probability maps must lie between 0 and 1 (are these logits? pass them through a sigmoid first)')
    return maps


def place_of(x, y):
    """where a point lies in words; x, y: shares of the width (from the left) and of the height (from the top). The image is
    cut into three by three parts: 'upper left', 'above the centre', 'upper right', 'left of the centre', 'centre', ..."""
    row, column = ROWS[min(int(y * 3), 2)], COLUMNS[min(int(x * 3), 2)]
    if row and column:
        return '%s %s' % (row, column)
    if row:
        return 'above the centre' if row == 'upper' else 'below the centre'
    return '%s of the centre' % column if column else 'centre'


def find(maps, cut=0.5, smallest=1, level=0.95):
    """The marks of one image. maps [S, kinds, h, w] -> (marks, labels)
        marks    one dict per mark: 'kind' (its number), 'label' (its number in labels[kind]), 'pixels', 'box' (top, left, bottom,
                 right: rows and columns of the map, the last ones not included), 'centre' (row, column: the mean place of its pixels),
                 'p', 'low', 'high' (the last two None for one pass). In the order of the kinds, the largest of a kind first
        labels   [kinds, h, w] whole numbers: 0 where nothing is marked, else the mark's 'label'
    A mark is a part of "mean over the passes >= cut" whose pixels touch, corners included; one of fewer than `smallest` pixels is
    left out."""
    from scipy import ndimage
    mean = maps.mean(0)
    labels, marks = np.zeros(mean.shape, dtype=np.int32), []
    for k in range(mean.shape[0]):
        labels[k], n = ndimage.label(mean[k] >= cut, structure=np.ones((3, 3)))
        if not n:
            continue
        index = np.arange(1, n + 1)
        pixels = np.bincount(labels[k].ravel(), minlength=n + 1)[1:]
        keep = index[pixels >= smallest]
        if len(keep) < n:
            labels[k][~np.isin(labels[k], keep)] = 0
        if not len(keep):
            continue
        each = np.stack([ndimage.mean(maps[s, k], labels[k], keep) for s in range(len(maps))])              # [S, marks]: the mean over a mark's pixels, pass by pass
        low, high = np.quantile(each, [(1 - level) / 2, (1 + level) / 2], axis=0) if len(maps) > 1 else (None, None)
        centres, boxes = ndimage.center_of_mass(np.ones_like(mean[k]), labels[k], keep), ndimage.find_objects(labels[k])       # every pixel counts the same
        found = [dict(kind=k, label=int(i), pixels=int(pixels[i - 1]), box=(boxes[i - 1][0].start, boxes[i - 1][1].start, boxes[i - 1][0].stop, boxes[i - 1][1].stop),
                      centre=(float(centres[j][0]), float(centres[j][1])), p=float(each[:, j].mean()), low=None if low is None else float(low[j]),
                      high=None if high is None else float(high[j])) for j, i in enumerate(keep)]
        marks += sorted(found, key=lambda m: (-m['pixels'], m['label']))
    return marks, labels


def touched(marks, labels, truth):
    """for every mark, whether it lies on a lesion of its kind that a person drew: at least one pixel of the mark is one of
    truth [kinds, h, w] (anything that is not 0). The marks and labels of `find`."""
    truth = np.asarray(truth) != 0
    return [bool(truth[m['kind']][labels[m['kind']] == m['label']].any()) for m in marks]


def low_end(mark):
    """what the limit of 'certain' is held against: the low end of the interval, or the probability where there is none"""
    return mark['p'] if mark['low'] is None else mark['low']


def named(sources, images):
    """the source of every image as text ([images]), or None where no sources are given. Refused: sources that are not one name
    for every image (fewer or more of them; one text, whose letters would be taken for names; a dict, whose keys would be), and an
    image without a source (None, NaN, an empty name): such images would be held together as one source called 'None'. Names are
    held as text: the number 1 and the text '1' are one source."""
    if sources is None:
        return None
    if isinstance(sources, (str, bytes, dict)) or not hasattr(sources, '__len__'):
        raise ValueError('sources: one name for every image, as a list; got %s' % type(sources).__name__)
    if len(sources) != images:
        raise ValueError('%d sources for %d images: name the source of every image' % (len(sources), images))
    names = [None if source is None or source != source else str(source).strip() for source in sources]     # source != source: NaN
    if not all(names):
        raise ValueError('%d of the %d images have no source: name the source of every image (images without one would be held '
                         'together as a source of their own)' % (sum(not name for name in names), images))
    return np.asarray(names)


def mark_limits(worst, false_mark=0.05, delta=0.05, sources=None):
    """The limits of 'certain', one per kind; None where no limit of the grid can be shown to hold: no mark of that kind is certain.

    worst    [n, kinds]: for every validation image and kind, the highest low end (low_end) among its marks that lie on NO drawn
             lesion of the kind; -inf (or nan) where it has no such mark. One image per person.
    sources  [n], or None: the source of every image, where they come from several (named: every image needs one)
    With a limit t an image has a false certain mark exactly if its worst >= t. The limit is the smallest t of GRID at which the
    upper bound of the share of such images, at confidence 1 - delta / kinds, is at most false_mark; and at which, of the images
    of every source by itself, no more than the share false_mark have one (of 11 images: none)."""
    worst = np.asarray(worst, dtype=np.float64)
    if worst.ndim != 2:
        raise ValueError('expected worst [images, kinds], got %s' % (worst.shape,))
    names = named(sources, len(worst))
    worst, out = np.where(np.isnan(worst), -np.inf, worst), []
    for k in range(worst.shape[1]):
        wrong = (worst[:, k][:, None] >= GRID).sum(0)
        fine = C.upper_bound(wrong, len(worst), delta / worst.shape[1]) <= false_mark
        for source in ([] if names is None else sorted(set(names))):
            own = names == source
            fine = fine & ((worst[own, k][:, None] >= GRID).sum(0) <= np.floor(false_mark * own.sum() + 1e-9))
        out.append(float(GRID[fine].min()) if fine.any() else None)
    return out


def worst_of(marks, right, kinds):
    """one line of `worst` for mark_limits: per kind the highest low end among the marks of an image that are not `right`"""
    out = np.full(kinds, -np.inf)
    for m, ok in zip(marks, right):
        if not ok:
            out[m['kind']] = max(out[m['kind']], low_end(m))
    return out


# ------------------------------------------------------------------------------------- the picture
def ring(mask, gap, width):
    """a line of `width` pixels round every part of a mask, `gap` pixels away from it: what is marked stays to be seen.
    Parts that lie closer together than that get one line round them all"""
    from scipy import ndimage
    if not mask.any():
        return mask
    away = ndimage.distance_transform_edt(~mask)
    return (away > gap) & (away <= gap + width)


def placed(mask, where, shape):
    """The mask of a map [h, w] in a picture of `shape` (rows, columns), where the map covers the part `where` (left, top, width,
    height in pixels of the picture). A pixel of the picture is set where one of the map's pixels that it covers is set: so a mark
    of one pixel is still there in a picture that is smaller than the map, and in a larger one every pixel of the map becomes a
    block. What lies outside the picture is cut off."""
    (h, w), (left, top, width, height) = mask.shape, where
    total = np.zeros((h + 1, w + 1), dtype=np.int64)
    total[1:, 1:] = mask.astype(np.int64).cumsum(0).cumsum(1)          # total[r, c]: how many are set above row r and left of column c

    def covered(n, m):
        """of each of m pixels: the first of the n pixels it covers, and the one after the last"""
        first = np.arange(m) * n // m
        return first, np.maximum(first + 1, -(-(np.arange(1, m + 1) * n) // m))
    (r0, r1), (c0, c1) = covered(h, max(1, height)), covered(w, max(1, width))
    part, whole = total[r1][:, c1] - total[r0][:, c1] - total[r1][:, c0] + total[r0][:, c0] > 0, np.zeros(shape, dtype=bool)
    up, to_left = max(0, top), max(0, left)
    down, to_right = max(up, min(shape[0], top + part.shape[0])), max(to_left, min(shape[1], left + part.shape[1]))
    whole[up:down, to_left:to_right] = part[up - top:down - top, to_left - left:to_right - left]
    return whole


def draw(image, marks, labels, colours, box=None, side=1024):
    """The image with a line round every mark, in the colour of its kind: a PIL image of at most `side` pixels a side, 8 bits a
    colour. A mark that is not certain (certain is False) gets a broken line. box: the part of the image the maps cover (left, top,
    width, height in pixels of the image); default: all of it."""
    from PIL import Image

    from .display import for_the_eye
    picture = for_the_eye(image)                                 # one of 16 bits a pixel from its darkest to its brightest point, not all white
    scale = min(1.0, side / max(picture.size))
    if scale < 1:
        picture = picture.resize((max(1, round(picture.width * scale)), max(1, round(picture.height * scale))), Image.LANCZOS)
    left, top, width, height = box if box is not None else (0, 0, image.width, image.height)
    where = [round(v * scale) for v in (left, top, width, height)]
    pixels = np.array(picture)
    gap, line = max(3, round(0.008 * max(picture.size))), max(2, round(0.003 * max(picture.size)))
    rows, columns = np.indices(pixels.shape[:2])
    broken = ((rows + columns) // (2 * line)) % 2 == 0
    for k in range(len(labels)):
        for certain in (True, False):
            ids = [m['label'] for m in marks if m['kind'] == k and (m.get('certain') is not False) == certain]
            if not ids:
                continue
            mask = placed(np.isin(labels[k], ids), where, pixels.shape[:2])
            around = ring(mask, gap, line)
            pixels[around & (broken | certain)] = colours[k]
    return Image.fromarray(pixels)


def picture_of(value):
    """The image of a case as a PIL image, where it is a picture: a PIL image (turned upright) or an array of 8-bit pixels, which
    the agent shows the model too (agent.as_image). None for anything else: a tensor that is prepared already is no picture."""
    if hasattr(value, 'convert'):
        return upright(value)
    if isinstance(value, np.ndarray) and value.dtype == np.uint8 and (value.ndim == 2 or value.ndim == 3 and value.shape[2] in (3, 4)):
        from PIL import Image
        return Image.fromarray(value)
    return None


# ------------------------------------------------------------------------------------- the tool
class SegmentationTool(MedicalTool):
    """A network that marks lesions, as a tool.

    predict       function: the case's image -> probability maps of that image, see the top of this file
    kinds         one name per map of the network, in its order: what it marks
    looks         {kind: how it looks}: told to the model that is to look at the marked places (report.py)
    colours       {kind: (name, (red, green, blue))} for the picture; default: COLOURS in the order of the kinds
    cut           a pixel belongs to a mark from this mean probability on
    smallest      a mark of fewer pixels of the map is left out
    told          of every kind, how many marks the model is told one by one (the largest); it is told how many there are in all
    limits        made by `calibrate`, or their file; version: any text that names the weights (limits of other weights are refused)
    The model is to call it before the other tools (first), and the agent shows the model the picture."""
    first = True
    findings = ()

    def __init__(self, predict, name, description, kinds, looks=None, colours=None, modality='image', input='image', cut=0.5, smallest=1,
                 told=3, limits=None, version=None, level=0.95):
        if not re.fullmatch(r'[A-Za-z_][\w.-]*', name or ''):
            raise ValueError('a tool name is a plain function name the model can call (letters, digits, _), got %r' % (name,))
        kinds = [kinds] if isinstance(kinds, str) else list(kinds)
        if not kinds or len(set(kinds)) != len(kinds) or not all(isinstance(k, str) and k.strip() for k in kinds):
            raise ValueError('kinds: one distinct name per map of the network')
        if colours is None and len(kinds) > len(COLOURS):
            raise ValueError('more kinds than colours: give colours={kind: (name, (red, green, blue))}')
        self.predict, self.name, self.description, self.modality, self.input = predict, name, description, modality, input
        self.kinds, self.cut, self.smallest, self.told, self.version, self.level = kinds, cut, smallest, told, version, level
        self.colours = {kind: tuple(colours[kind]) if colours else COLOURS[k] for k, kind in enumerate(kinds)}
        self.signs = {kind: (looks or {}).get(kind, '') for kind in kinds}
        self.limits = None
        if limits is not None:
            self.use_limits(limits) if isinstance(limits, dict) else self.load_limits(limits)

    # ------------------------------------------------------------------ the network
    def maps(self, case):
        """([S, kinds, h, w] probabilities, the part of the image they cover or None): worked out before (case['maps'][tool name], an
        array or (array, box)) or by the network now"""
        given = (case.get('maps') or {}).get(self.name)
        if given is None:
            if self.input not in case:
                raise KeyError('the case has no %r for the tool %s' % (self.input, self.name))
            given = self.predict(upright(case[self.input]))
        maps, box = given if isinstance(given, tuple) else (given, None)
        return as_maps(maps, len(self.kinds)), box

    # ------------------------------------------------------------------ the limits
    @property
    def validated(self):
        return bool(self.limits and self.limits.get('validated'))

    @property
    def draws(self):
        """{'seed': the number, 'device': 'cuda', 'mps' or 'cpu'} where a torch network draws the same weights for every image; {} where
        it draws anew, or draws nothing (as ClassifierTool.draws)"""
        seed, device = (getattr(self.predict, name, None) for name in ('seed', 'device'))
        return {} if seed is None or not hasattr(device, 'type') else dict(seed=seed, device=device.type)

    @property
    def own_passes(self):
        """how many passes the tool's network makes per image; None where only the maps of a case can tell (a function, or a case that
        brings its maps)"""
        passes = getattr(self.predict, 'samples', None)
        return passes if isinstance(passes, int) and not isinstance(passes, bool) else None

    def made_from(self, draws=True):
        """what limits belong to: the network, the way marks are cut and, for limits set with a seed, its draws"""
        return dict(tool=self.name, kinds=self.kinds, version=self.version, cut=self.cut, smallest=self.smallest, **(self.draws if draws else {}))

    def worst(self, maps, truth):
        """one line for `calibrate`: maps [S, kinds, h, w] of a validation image and what people drew in it, truth [kinds, h, w]"""
        marks, labels = find(as_maps(maps, len(self.kinds)), self.cut, self.smallest, self.level)
        return worst_of(marks, touched(marks, labels, truth), len(self.kinds))

    def calibrate(self, worst, false_mark=0.05, delta=0.05, passes=None, sources=None):
        """Set the limits of 'certain' on validation images, and use them. worst: [n, kinds], one line of `self.worst` per image,
        one image per person. passes: how many passes the maps had (the interval of other passes is another interval); without it,
        those of the tool's own network. sources: the source of every image, where they come from several (mark_limits): the limits
        then say how many images each source gave."""
        worst = np.asarray(worst, dtype=np.float64)
        limits = mark_limits(worst, false_mark, delta, sources)
        names = named(sources, len(worst))
        counted = {} if names is None else dict(sources={str(name): int((names == name).sum()) for name in sorted(set(names))})
        return self.use_limits(dict(made_from=self.made_from(), validated=True, images=int(len(worst)), samples=passes if passes is not None else self.own_passes, level=self.level,
                                    allowed=dict(false_mark=false_mark, delta=delta), kinds=dict(zip(self.kinds, limits)), **counted))

    def use_limits(self, limits):
        """take limits made before; refused if they were made for other kinds, another version of the network, another way to cut
        marks, intervals of another level or of another number of passes, and if they were set with a seed whose draws are not this
        tool's (the top of this file says why those set without a seed are taken with any)"""
        theirs = dict(limits.get('made_from') or {})
        with_seed = {name: theirs.pop(name) for name in ('seed', 'device') if name in theirs}
        if theirs != self.made_from(draws=False):
            raise ValueError('%s: these limits were made from another network or for other marks (%s), not from %s. Limits belong to one '
                             'version of a network: calibrate again.' % (self.name, json.dumps(limits.get('made_from')), json.dumps(self.made_from())))
        if limits.get('level') not in (None, self.level):
            raise ValueError('%s: these limits were set on %g %% intervals, and the tool gives %g %% intervals. The low end of another interval is another '
                             'number: calibrate again.' % (self.name, 100 * limits['level'], 100 * self.level))
        if None not in (limits.get('samples'), self.own_passes) and limits['samples'] != self.own_passes:
            raise ValueError('%s: these limits were set with %d passes per image, and the tool reads with %d. An interval of other passes is another '
                             'interval, and one pass has none: calibrate again.' % (self.name, limits['samples'], self.own_passes))
        told = limits.get('sources')
        if told is not None and not (isinstance(told, dict) and told and all(isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in told.values())
                                     and limits.get('images') in (None, sum(told.values()))):
            raise ValueError('%s: the sources of these limits (%r) are not the number of validation images of every source, which add up to their %s images: '
                             'calibrate again.' % (self.name, told, limits.get('images')))
        if with_seed and with_seed != self.draws:
            raise ValueError('%s: these limits were set with %s, and the tool reads with %s: set them again with the same seed on the same kind of device. '
                             'Or set them without a seed: such limits are taken with every seed and on every kind of device.'
                             % (self.name, drawn(with_seed), drawn(self.draws)))
        self.limits = limits
        return limits

    def save_limits(self, path):
        self.need_version()
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.limits, f, indent=1)

    def load_limits(self, path):
        self.need_version()
        with open(path, encoding='utf-8') as f:
            return self.use_limits(json.load(f))

    def need_version(self):
        if self.version is None:
            warnings.warn('%s has no version, so limits of other weights would be taken for its own. Name the weights: version="stage 3"' % self.name, stacklevel=3)

    # ------------------------------------------------------------------ the answer
    def read(self, case):
        """{'marks', 'picture', 'answer'} of one case.
        marks     one dict per mark, the largest of each kind first: 'kind' (its name), 'place', 'x', 'y' (its centre as shares of
                  the image's width and height), 'box' [left, top, right, bottom] (shares too), 'area' (its share of the image),
                  'probability', 'interval' ([low, high], or None for one pass), 'certain' (None without limits), 'rgb' (the
                  colour of its line in the picture)
        picture   the image with the marks drawn in; None where nothing was marked (there is nothing to show), and for a case
                  without a picture (one that brings its maps alone, or something that is no picture: nothing then says how large
                  the image is, and the places are told within the part of it that the maps cover)
        answer    what the model is told"""
        maps, box = self.maps(case)
        found, labels = find(maps, self.cut, self.smallest, self.level)
        image = picture_of(case.get(self.input))
        if image is None:
            box = None                                           # a part of an image of unknown size: the map is taken for the whole
        h, w = maps.shape[2:]
        size = (image.width, image.height) if image is not None else (w, h)
        left, top, width, height = box if box is not None else (0, 0) + size
        if self.limits and self.limits.get('samples') not in (None, len(maps)):
            raise ValueError('%s: the limits were set with %d passes per image, this image has %d; an interval of other passes is another interval'
                             % (self.name, self.limits['samples'], len(maps)))
        marks = []
        for m in found:
            limit = self.limits['kinds'].get(self.kinds[m['kind']]) if self.limits else None
            m['certain'] = None if not self.limits else bool(limit is not None and low_end(m) >= limit)
            x, y = (left + (m['centre'][1] + 0.5) / w * width) / size[0], (top + (m['centre'][0] + 0.5) / h * height) / size[1]
            edges = [(left + m['box'][1] / w * width) / size[0], (top + m['box'][0] / h * height) / size[1],
                     (left + m['box'][3] / w * width) / size[0], (top + m['box'][2] / h * height) / size[1]]
            marks.append(dict(kind=self.kinds[m['kind']], place=place_of(min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)), x=round(x, 4), y=round(y, 4),
                              box=[round(v, 4) for v in edges], area=m['pixels'] / (h * w) * (width * height) / (size[0] * size[1]),
                              probability=round(m['p'], 3), interval=None if m['low'] is None else [round(m['low'], 3), round(m['high'], 3)], certain=m['certain'],
                              rgb=list(self.colours[self.kinds[m['kind']]][1])))
        picture = None if image is None or not found else draw(image, found, labels, [self.colours[kind][1] for kind in self.kinds], box)
        return dict(marks=marks, picture=picture, answer=self.answer(marks, len(maps)))

    def answer(self, marks, passes):
        """what the model is told: per kind how many marks, how much of the image, and the largest ones with place and certainty"""
        marked, level = [], 'interval_%d' % round(100 * self.level)
        for kind in self.kinds:
            mine = [m for m in marks if m['kind'] == kind]
            if not mine:
                continue
            one = {'kind': kind, 'colour_in_the_picture': self.colours[kind][0], 'marks': len(mine)}
            if self.limits:
                one['certain'] = sum(m['certain'] for m in mine)
            one['share_of_the_image_percent'] = float('%.2g' % (100 * sum(m['area'] for m in mine)))
            one['largest'] = [dict({'place': m['place'], 'probability': m['probability']}, **({level: m['interval']} if m['interval'] else {}),
                                   **({'certain': m['certain']} if self.limits else {})) for m in mine[:self.told]]
            marked.append(one)
        answer = {'marked': marked, 'nothing_marked': [kind for kind in self.kinds if not any(m['kind'] == kind for m in marks)]}
        answer['network'] = 'Bayesian' if passes > 1 else 'deterministic: it reports no uncertainty of its own weights'
        if self.limits:
            answer['certain_means'] = ('on validation images, at most %g %% had a certain mark where no lesion of the kind was drawn' % (100 * self.limits['allowed']['false_mark'])
                                       if self.validated else 'limits set by hand, not validated')
            if self.validated and len(self.limits.get('sources') or ()) > 1:     # held source by source too: said, with what it does not cover.
                # No count of the sources here: a whole number in the answer is one that a report may quote as a count of marks
                answer['certain_means'] += (', and at most %g %% of those of each of their sources by itself; of images from another source nothing is known'
                                            % (100 * self.limits['allowed']['false_mark']))
        answer['how_to_read'] = 'A mark shows where to look, it is no diagnosis. The tool overlooks lesions and marks things that are none: look at each place yourself.'
        return answer

    def run(self, case):
        """(what the model is told, no verdict: a segmentation tool decides nothing)"""
        return self.read(case)['answer'], {}

    def legend(self):
        """the colours of the picture in words, for the model that is shown it"""
        return ', '.join('%s: %s' % (self.colours[kind][0], kind) for kind in self.kinds)

    def describe(self):
        return dict(MedicalTool.describe(self), kinds=self.kinds, cut=self.cut, smallest=self.smallest, told=self.told, limits=self.limits, version=self.version,
                    colours={kind: self.colours[kind][0] for kind in self.kinds}, signs=self.signs, level=self.level, **self.draws)


# ------------------------------------------------------------------------------------- a torch network
class SegmentationPredictor:
    """A torch network as the `predict` of a SegmentationTool: an image in, [passes, kinds, h, w] probabilities out.

    model         the network: a batch [1, 3, h, w] in, logits [1, kinds, h, w] out
    prepare       function: the image (PIL) -> (tensor [3, h, w] the network reads, the part of the image it shows (left, top, width,
                  height in pixels of the image) or None for all of it)
    samples       passes: 1 for a deterministic network; more for one that draws its weights at every pass (GaussianWeights)
    offset        subtracted from the logits before the sigmoid: log w for a network trained with lesion pixels counted w times
    autocast, device, seed    as for torch_tools.TorchPredictor: a seed makes the passes draw the same weights for every image"""

    def __init__(self, model, prepare, samples=1, offset=0.0, autocast=None, device=None, seed=None):
        import torch

        from .devices import autocast_for, pick_device
        self.torch, self.model, self.prepare, self.samples, self.offset, self.seed = torch, model, prepare, samples, offset, seed
        self.device = pick_device(device)
        self.autocast = autocast_for(autocast, self.device)
        self.model.to(self.device).eval()

    def passes(self, x):
        """[passes, kinds, h, w] probabilities of one prepared image [3, h, w]. As torch_tools.mc_passes does it: pass s draws the
        random numbers of seed + s, the autocast context is opened anew for every pass (inside one, the 16-bit copies of the first
        draw of the weights would be used again), and what is drawn leaves the random numbers of the rest of the program as they were.
        The maps stay 32-bit numbers: ten passes of four maps of a megapixel are 160 MB."""
        import contextlib

        from .torch_tools import AT_WORK, random_numbers_put_back, reading
        torch, out = self.torch, []
        x = (x if isinstance(x, torch.Tensor) else torch.as_tensor(np.asarray(x))).float()[None].to(self.device)
        with AT_WORK, reading(self.model), torch.no_grad(), contextlib.nullcontext() if self.seed is None else random_numbers_put_back():
            for s in range(self.samples):
                if self.seed is not None:
                    torch.manual_seed(self.seed + s)
                if self.autocast is None:
                    z = self.model(x)
                else:
                    with self.autocast():
                        z = self.model(x)
                out.append(torch.sigmoid(z.float() - self.offset)[0])
            return torch.stack(out).cpu().numpy()

    def __call__(self, image):
        x, box = self.prepare(image)
        return self.passes(x), box
