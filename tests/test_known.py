"""Which images a tool knows: distances worked out on a circle. A point is an angle, and two points d degrees apart lie 1 - cos d apart."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from helpers import limits_for, near
from medgemma_tools import Agent, ClassifierTool, MockLLM
from medgemma_tools.known import Known


def at(*degrees):
    """[n, 2] points for several angles, [2] for one"""
    a = np.radians(np.array(degrees, dtype=float))
    return np.squeeze(np.stack([np.cos(a), np.sin(a)], -1))


apart = lambda degrees: 1 - np.cos(np.radians(degrees))  # noqa: E731
NINE = (0, 1, 3, 6, 10, 15, 21, 28, 36)                  # from each to its nearest other one: 1, 1, 2, 3, 4, 5, 6, 7, 8 degrees
TWICE = (0, 1, 3, 6, 10, 15, 21, 60, 60)


# ------------------------------------------------------------------ the limit
def test_the_limit_is_the_distance_that_few_of_the_known_images_pass():
    # a share of 0.2 of nine and the new one is two of ten: the eighth of the nine distances is the limit, 7 degrees. A share of 0.1: the ninth, 8 degrees
    assert near(Known.learn(at(*NINE), refused=0.2).limit, apart(7)) and near(Known.learn(at(*NINE), refused=0.1).limit, apart(8))
    with pytest.raises(ValueError, match='known images of 9 people are too few to let at most 5 % .*: 19 people or more'):
        Known.learn(at(*NINE), refused=0.05)                                      # one of twenty: nineteen and the new one
    for wrong in (0, 1, -0.1):
        with pytest.raises(ValueError, match='between 0 and 1'):
            Known.learn(at(*NINE), refused=wrong)


def test_an_image_is_as_strange_as_its_nearest_known_one_is_far():
    known = Known.learn(at(*NINE), refused=0.2)
    assert near(known.distance(at(12)), apart(2)) and near(known.distance(at(40)), apart(4)) and near(known.distance(at(216)), apart(144))
    assert [known.strange(at(d)) for d in (12, 42.9, 43.1, -6.9, -7.1, 216)] == [False, False, True, False, True, True]
    assert near(known.distance(5 * at(40)), apart(4))                             # the direction counts, not the length


def test_images_of_one_person_do_not_vouch_for_each_other():
    # two images at 60 degrees: of one person they lie 39 from the nearest image of somebody else, of two people 0 from each other.
    # A share of 0.2 of eight people and the new one: the eighth of the distances 1, 1, 2, 3, 4, 5, 6, 39. Of nine: the eighth of 0, 0, 1, 1, 2, 3, 4, 5, 6
    assert near(Known.learn(at(*TWICE), list('abcdefghh'), refused=0.2).limit, apart(39)) and near(Known.learn(at(*TWICE), refused=0.2).limit, apart(5))
    with pytest.raises(ValueError, match='all of one person'):
        Known.learn(at(*NINE), ['a'] * 9, refused=0.5)


def test_a_person_counts_once_however_many_images_there_are():
    # nineteen people 2 degrees apart and a twentieth 54 from the nearest. A share of 0.1 of twenty and the new one: the second largest distance, 2 degrees.
    # Were the images counted, 23 of them and a new one, the four of the twentieth person would be the four largest
    usual = [2 * k for k in range(19)]
    known = Known.learn(at(*usual, 90, 90, 90, 90), usual + ['x'] * 4, refused=0.1)
    assert near(known.limit, apart(2)) and known.describe() == dict(images=23, people=20, limit=known.limit, refused=0.1)
    assert not known.strange(at(90))                                              # it does not set the limit, but all its images are known
    with pytest.raises(ValueError, match='known images of 2 people are too few .*: 9 people or more'):
        Known.learn(at(*range(100)), ['a', 'b'] * 50, refused=0.1)


def test_what_is_no_number_is_strange():
    known = Known.learn(at(*NINE), refused=0.2)
    assert known.strange([np.nan, 1.0]) and known.strange([0.0, 0.0]) and known.strange([np.inf, 1.0])
    with pytest.raises(ValueError, match='no numbers'):
        Known.learn(np.concatenate([at(*NINE), [[0.0, 0.0]]]), refused=0.2)


def test_a_known_image_seen_again_is_not_strange():
    # copies of one direction lie 0 apart, give or take the last digit of 32 bits: rounding does not make one of them strange
    direction = np.random.default_rng(3).normal(0, 1, 768)
    known = Known.learn([direction * k for k in range(1, 31)], refused=0.05)
    assert known.limit == 1e-6 and not any(known.strange(direction * k) for k in np.linspace(0.1, 50, 200))


def test_about_as_many_of_the_usual_images_are_refused_as_was_said():
    # known and new images from one distribution, 300 times 99 known ones and 20 new ones: a share of 0.1 lies beyond the limit
    rng, beyond = np.random.default_rng(0), []
    for _ in range(300):
        points = rng.normal(0, 1, (119, 5)) + 2
        known = Known.learn(points[:99], refused=0.1)
        beyond += [known.strange(p) for p in points[99:]]
    assert 0.08 < np.mean(beyond) < 0.115, np.mean(beyond)


def test_thousands_of_images_are_measured_as_a_few_are():
    points = np.random.default_rng(1).normal(0, 1, (2500, 4)).astype(np.float32)
    v = points / np.linalg.norm(points, axis=1, keepdims=True)
    alike = v @ v.T
    np.fill_diagonal(alike, -1)
    assert near(Known.learn(points, refused=0.01).limit, np.sort(1 - alike.max(1))[int(np.ceil(2501 * 0.99)) - 1])


# ------------------------------------------------------------------ in a tool
class Looks:
    """Stands in for a torch network with two passes. An image is (probability, angle): the features are the point at that angle."""

    def __call__(self, image):
        return [[image[0] - 0.01], [image[0] + 0.01]]

    def features(self, image):
        return at(image[1])

    def look(self, image):
        return self(image), self.features(image)


def tool(known=True, version='stage 3', limits=(0.20, 0.71), **options):
    made = ClassifierTool(Looks(), 'classify', 'Reads one photograph.', ['DR'], version=version, **options)
    if limits:
        made.use_limits(limits_for(made, limits))
    if known:
        made.learn_known([{'image': (0.5, d)} for d in NINE], refused=0.2)
    return made


def test_a_case_unlike_all_known_images_goes_to_a_doctor_whatever_its_probability():
    asked = lambda p, degrees, **how: tool(**how).run({'id': '1', 'image': (p, degrees)})  # noqa: E731
    assert [asked(p, 12)[1]['DR'] for p in (0.03, 0.5, 0.93)] == ['absent', 'refer', 'present']
    assert [asked(p, 90)[1]['DR'] for p in (0.03, 0.5, 0.93)] == ['refer', 'refer', 'refer']
    assert [asked(p, 90, known=False)[1]['DR'] for p in (0.03, 0.5, 0.93)] == ['absent', 'refer', 'present']         # without the check it goes out
    # 90 degrees, the nearest at 36: 1 - cos 54 = 0.412; allowed 1 - cos 7 = 0.00745
    answer = asked(0.03, 90)[0]
    assert answer['this_case'] == 'unlike every image this tool knows (distance to the nearest 0.412, allowed 0.00745): its numbers mean nothing here, a doctor reads'
    # not 'not certain enough': the probability beside it lies inside the limits
    assert answer['findings'][0]['verdict_of_the_validated_rule'] == 'an image of another kind: a doctor reads' and json.loads(json.dumps(answer)) == answer
    assert asked(0.03, 12)[0] == asked(0.03, 12, known=False)[0]                                                      # a known one is answered as before


def test_without_limits_a_strange_case_is_still_for_a_doctor():
    assert tool(limits=None).run({'id': '1', 'image': (0.03, 12)})[1] == {'DR': None}
    assert tool(limits=None).run({'id': '1', 'image': (0.03, 90)})[1] == {'DR': 'refer'}


def test_with_hidden_limits_the_model_is_told_of_the_case_but_not_of_the_verdict():
    hidden = tool(show_limits=False)
    answer, verdicts = hidden.run({'id': '1', 'image': (0.03, 90)})
    assert answer['this_case'] == 'unlike every image this tool knows' and 'doctor' not in json.dumps(answer) and verdicts == {'DR': 'refer'}
    assert Agent(MockLLM(), hidden, see_image=False).run({'id': '2', 'image': (0.03, 90)})['why'] == 'this case is unlike those the tool knows: the numbers say nothing about it'


def test_the_guard_refers_a_strange_case_and_says_why():
    agent = Agent(MockLLM(), tool(), see_image=False)
    kept, sent = agent.run({'id': '1', 'image': (0.93, 12)}), agent.run({'id': '2', 'image': (0.93, 90)})
    assert (kept['action'], kept['findings_present']) == ('report', ['DR'])
    assert (sent['action'], sent['why'], sent['findings_present']) == ('refer', 'this case is unlike those the tool knows: the numbers say nothing about it', [])
    assert sent['model']['reason'].startswith('The case is unlike every image this tool knows (distance')


def test_the_tool_asks_who_an_image_is_from():
    made = tool(known=False)
    made.learn_known(({'image': (0.5, d), 'person': d} for d in TWICE), refused=0.2)
    assert near(made.known.limit, apart(39)) and made.known.people == 8
    made.learn_known([{'image': (0.5, d)} for d in TWICE], refused=0.2)
    assert near(made.known.limit, apart(5)) and made.known.people == 9            # nobody named: every image is of a person of its own


def test_the_known_images_and_the_cases_are_turned_as_their_cameras_were_held():
    from PIL import Image
    note = Image.Exif()
    note[0x0112] = 3

    class Above(Looks):
        """two passes and the features from the brightness of the upper half"""
        __call__ = lambda self, image: [[np.asarray(image)[:4].mean() / 255 - 0.01], [np.asarray(image)[:4].mean() / 255 + 0.01]]  # noqa: E731
        features = lambda self, image: at(np.asarray(image)[:4].mean())  # noqa: E731

    def held(brightness, upside_down):
        """a photograph that is bright in its upper half, as it is seen; upside_down: as the camera stored it, with its note"""
        image = Image.new('L', (8, 8), 0)
        image.paste(brightness, (0, 4, 8, 8) if upside_down else (0, 0, 8, 4))
        if upside_down:
            image.getexif()[0x0112] = 3
        return {'id': '1', 'image': image}
    made = ClassifierTool(Above(), 'classify', 'd', ['DR'], version='1')
    made.set_limits(0.45, 0.71)
    learned = [made.learn_known([held(b, upside_down) for b in range(100, 109)], refused=0.2).points for upside_down in (False, True)]
    assert near(learned[0], learned[1]) and near(learned[0][0], at(100))
    assert [made.run(held(104, upside_down))[1]['DR'] for upside_down in (False, True)] == ['absent', 'absent']         # 0 degrees, had it been read as stored: a strange one


def test_samples_worked_out_before_need_their_features_too():
    case = dict(id='1', samples={'classify': [[0.02], [0.04]]})
    with pytest.raises(KeyError, match='not its features'):
        tool().run(case)
    assert tool().run(dict(case, features={'classify': at(12)}))[1] == {'DR': 'absent'} and tool().run(dict(case, features={'classify': at(90)}))[1] == {'DR': 'refer'}
    assert tool(known=False).run(case)[1] == {'DR': 'absent'}
    assert near(tool().predict_many([case]), [[[0.02]], [[0.04]]])                # asked for the probabilities alone, as for new limits, it needs none


def test_a_function_cannot_tell_which_images_it_knows():
    with pytest.raises(ValueError, match='only a tool on a torch network'):
        ClassifierTool(lambda image: [0.5], 'classify', 'd', ['DR']).learn_known([{'image': 0}])


def test_known_images_of_another_network_are_refused(tmp_path):
    first = tool()
    first.known.save(tmp_path / 'known.npz')
    again = tool(known=False)
    loaded = again.load_known(tmp_path / 'known.npz')
    assert loaded.describe() == first.known.describe() and near(loaded.points, first.known.points) and again.run({'id': '1', 'image': (0.03, 90)})[1] == {'DR': 'refer'}
    with pytest.raises(ValueError, match='Other weights read other features'):
        tool(known=False, version='stage 4').load_known(tmp_path / 'known.npz')


def test_known_images_belong_to_the_weights_not_to_the_draws(tmp_path):
    def drawing(seed, device):
        made = tool(known=False, limits=None)
        made.predict.seed, made.predict.device = seed, SimpleNamespace(type=device)
        return made
    first = drawing(0, 'cuda')
    first.learn_known([{'image': (0.5, d)} for d in NINE], refused=0.2).save(tmp_path / 'known.npz')
    assert [drawing(*how).load_known(tmp_path / 'known.npz').people for how in ((0, 'mps'), (5, 'cuda'), (None, 'cpu'))] == [9, 9, 9]


def test_results_with_and_without_known_images_bear_different_names():
    name = lambda t: Agent(MockLLM(), t, see_image=False).version()  # noqa: E731
    assert 'known' not in tool(known=False).describe() and tool().describe()['known'] == dict(images=9, people=9, limit=tool().known.limit, refused=0.2)
    assert name(tool()) != name(tool(known=False)) and name(tool()) == name(tool())
