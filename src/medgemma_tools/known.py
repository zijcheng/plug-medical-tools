"""Is this a case of the kind the tool knows? What the uncertainty of a network's weights does not tell.

A network answers every image, and the passes of a Bayesian one can agree on an image that shows nothing it was trained
on: their spread says how sure the weights are of the answer, not whether the question made sense.

How. Every image is a point: what the last layer of the network reads, its features. The KNOWN images are images of the
right kind: the validation images, or others; nobody has to say what is on them. Not those the network was trained on: it
has fitted them, new ones lie further out, and far more than the share below would be refused. A new image is as strange
as its nearest known one is far: 1 - the cosine of the angle between the two (deep nearest neighbours, Sun et al., ICML
2022; with tens of thousands of known images they take the k-th nearest, here a hundred have to do). The limit comes from
the known images themselves. One of every person is measured against those of the other people, and at most a share
`refused` of the people may lie beyond it: about as many of the usual cases will go to a doctor for nothing.

What follows. Beyond the limit a doctor reads, whatever the probability. The check only ever takes a case back from those
that go out by themselves, so both errors of the limits (calibration.py) can only fall: limits set without it still hold.

What it does not see. Some pictures of other things pass, the more the fewer images are known: with a hundred the limit is as
wide as the oddest of them. It is no check of quality. With the fundus example it stopped pictures without an eye and very
blurred photographs, but most of those that were too dark or half covered passed: they still look like an eye. And images
of another hospital can lie further away than those of one's own; then more of them are refused, unless some of theirs are
among the known ones.

Known images belong to one version of a network, as limits do: other weights read other features.
"""
import json

import numpy as np

from .calibration import one_per_person

REFUSED = 0.01
ROUNDING = 1e-6                 # points this close are the same one: the numbers have 32 bits


def unit(features):
    """points at length 1, [n, d]"""
    v = np.atleast_2d(np.asarray(features, dtype=np.float32))
    with np.errstate(invalid='ignore', divide='ignore'):
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class Known:
    """points    [n, d]: the features of the known images, at length 1
    limit     how far from the nearest of them an image may lie
    refused   the share of the usual cases that may lie beyond it
    people    how many people the images are from"""

    def __init__(self, points, limit, refused, people, made_from=None):
        self.points, self.limit, self.refused, self.people, self.made_from = points, float(limit), float(refused), int(people), made_from

    @classmethod
    def learn(cls, features, people=None, refused=REFUSED, made_from=None):
        """features [n, d] of the known images; people [n], optional: who each is from (default: each from somebody else). Two
        images of one person are alike, so none is measured against another of the same person: a new case is of a new
        person. And the limit counts one image of each: a series of one unusual person would else set it for everybody."""
        if not len(features):
            raise ValueError('there is no known image')
        points = unit(features)
        if not 0 < refused < 1:
            raise ValueError('refused: a share between 0 and 1, got %r' % (refused,))
        if not np.isfinite(points).all():
            raise ValueError('the features of a known image are no numbers, or all zero')
        _, who = np.unique(np.arange(len(points)) if people is None else np.asarray(people), return_inverse=True)
        one = one_per_person(who)
        n = len(one)
        if n == 1:
            raise ValueError('the known images are all of one person')
        rank = int(np.ceil((n + 1) * (1 - refused) - 1e-9))              # so that a new person lies beyond it with the chance `refused`, not only a known one
        if rank > n:
            raise ValueError('known images of %d people are too few to let at most %g %% of the usual cases go to a doctor for nothing: %d people or more'
                             % (n, 100 * refused, int(np.ceil(1 / refused - 1 - 1e-9))))
        far = []
        for at in np.array_split(one, n // 1000 + 1):                    # a thousand at a time: n x n numbers need not fit into memory
            alike = points[at] @ points.T
            alike[who[at][:, None] == who[None]] = -1
            far.append(1 - alike.max(1))
        return cls(points, max(np.sort(np.concatenate(far))[rank - 1], ROUNDING), refused, n, made_from)

    def distance(self, features):
        """of one image to the nearest known one: 0, the same direction, to 2"""
        return float(1 - (self.points @ unit(features)[0]).max())

    def strange(self, features):
        """the distance is beyond the limit, or no number at all"""
        return not self.distance(features) <= self.limit

    def describe(self):
        return dict(images=len(self.points), people=self.people, limit=self.limit, refused=self.refused)

    def save(self, path):
        with open(path, 'wb') as f:
            np.savez_compressed(f, points=self.points, limit=self.limit, refused=self.refused, people=self.people, made_from=json.dumps(self.made_from))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            return cls(z['points'], z['limit'], z['refused'], z['people'], json.loads(str(z['made_from'])))
