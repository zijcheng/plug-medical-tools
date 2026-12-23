"""A tool that marks where lesions are: the marks and their uncertainty, the limits of 'certain', the picture, and the order of a
case with such a tool. Every expected number is worked out in the comment beside it."""
import json
import types

import numpy as np
import pytest
from PIL import Image

from helpers import BRIGHT, DARK, brightness_tool, call, decision, limits_for
from medgemma_tools import Agent, ClassifierTool, MockLLM, result_card, result_text, tool_from_card
from medgemma_tools import report as R
from medgemma_tools import segment as S
from medgemma_tools.display import conversation, conversation_card, stage
from medgemma_tools.llm import ScriptedLLM
from test_cards import write
from test_display import Page
from test_report import EYE, SIGNS, Writer, text_of

KINDS = ['haemorrhages', 'hard exudates']
BLUE, GREEN, GREY = (110, 200, 255), (0, 225, 135), (100, 100, 100)


def two_passes():
    """Two passes over a map of 6 rows and 8 columns. Kind 0:
        a block of 2 x 2 at rows 1-2, columns 1-2: 0.9 in the first pass, 0.7 in the second          mean 0.8
        the pixel at row 3, column 3, which touches the block by a corner: 0.6 in both               mean 0.6
        the pixel at row 0, column 6: 0.5 in both                                                    mean 0.5: at the cut, marked
        the pixel at row 5, column 7: 0.4 and 0.5                                                    mean 0.45: below it
    Kind 1: 0.1 everywhere."""
    maps = np.zeros((2, 2, 6, 8))
    maps[:, 1] = 0.1
    maps[0, 0, 1:3, 1:3], maps[1, 0, 1:3, 1:3] = 0.9, 0.7
    maps[:, 0, 3, 3], maps[:, 0, 0, 6] = 0.6, 0.5
    maps[0, 0, 5, 7], maps[1, 0, 5, 7] = 0.4, 0.5
    return maps


# ------------------------------------------------------------------ the marks
def test_a_mark_is_a_connected_part_with_the_mean_and_the_interval_of_its_own_pixels():
    marks, labels = S.find(two_passes())
    # The block and the corner pixel are one mark of 5 pixels. Pass by pass, the mean over them: (4 x 0.9 + 0.6) / 5 = 0.84 and
    # (4 x 0.7 + 0.6) / 5 = 0.68; their mean 0.76; of two numbers the 2.5 % point lies 2.5 % of the way up: 0.68 + 0.025 x 0.16 = 0.684,
    # and the 97.5 % point at 0.836. Its rows and columns are 1, 1, 2, 2, 3: mean 1.8. The pixel at the cut is a mark of its own.
    assert [(m['kind'], m['pixels'], m['box'], m['centre']) for m in marks] == [(0, 5, (1, 1, 4, 4), (1.8, 1.8)), (0, 1, (0, 6, 1, 7), (0.0, 6.0))]
    assert np.allclose([(m['p'], m['low'], m['high']) for m in marks], [(0.76, 0.684, 0.836), (0.5, 0.5, 0.5)], atol=1e-12, rtol=0)
    assert (labels[0] == marks[0]['label']).sum() == 5 and (labels[0] == marks[1]['label']).sum() == 1 and (labels[0] > 0).sum() == 6 and not labels[1].any()
    assert [m['pixels'] for m in S.find(two_passes(), smallest=2)[0]] == [5] and (S.find(two_passes(), smallest=2)[1] > 0).sum() == 5
    assert [m['pixels'] for m in S.find(two_passes(), cut=0.55)[0]] == [5]       # the pixel at 0.5 is below this cut


def test_one_pass_has_no_interval():
    marks, _ = S.find(two_passes()[:1])
    assert [(m['pixels'], m['low'], m['high']) for m in marks] == [(5, None, None), (1, None, None)]
    assert np.allclose([m['p'] for m in marks], [0.84, 0.5]) and [S.low_end(m) for m in marks] == [m['p'] for m in marks]


def test_maps_must_be_probabilities_of_the_right_shape():
    assert S.as_maps(np.zeros((2, 4, 4)), 2).shape == (1, 2, 4, 4)
    for wrong in (np.zeros((3, 4, 4)), np.zeros((4, 4)), np.full((2, 4, 4), 1.5), np.full((2, 4, 4), np.nan)):
        with pytest.raises(ValueError):
            S.as_maps(wrong, 2)


def test_a_mark_is_right_if_one_of_its_pixels_was_drawn():
    marks, labels = S.find(two_passes())
    drawn = np.zeros((2, 6, 8))
    drawn[0, 3, 3] = 1                                   # the corner pixel of the large mark
    drawn[0, 0, 5] = 1                                   # beside the small mark, not on it
    drawn[1, 0, 6] = 1                                   # on the small mark, but another kind of lesion
    assert S.touched(marks, labels, drawn) == [True, False]
    # the worst wrong mark of the image: the small one, whose low end is 0.5; with nothing drawn the large one, at 0.684 (its mean is 0.76)
    assert list(S.worst_of(marks, [True, False], 2)) == [0.5, -np.inf]
    assert np.allclose(S.worst_of(marks, S.touched(marks, labels, np.zeros((2, 6, 8))), 2), [0.684, -np.inf])


def test_where_a_place_is_in_words():
    said = {(0.1, 0.1): 'upper left', (0.5, 0.1): 'above the centre', (0.9, 0.1): 'upper right', (0.1, 0.5): 'left of the centre', (0.5, 0.5): 'centre',
            (0.9, 0.5): 'right of the centre', (0.1, 0.9): 'lower left', (0.5, 0.9): 'below the centre', (1.0, 1.0): 'lower right'}
    assert {place: S.place_of(*place) for place in said} == said


# ------------------------------------------------------------------ the limits of 'certain'
def test_the_limit_is_the_lowest_at_which_few_enough_images_have_a_wrong_certain_mark():
    # 100 validation images; three have a wrong mark, with low ends 0.30, 0.50 and 0.70. A limit t leaves the wrong marks from t on:
    # 3 images up to 0.30, 2 up to 0.50, 1 up to 0.70, none above. The upper bound (Clopper-Pearson, 95 % one-sided) of the share
    # for 0, 1, 2, 3 of 100: 0.0295, 0.0466, 0.0616, 0.0757.
    worst = np.full((100, 1), -np.inf)
    worst[:3, 0] = 0.30, 0.50, 0.70
    assert S.mark_limits(worst, false_mark=0.05) == [0.501]              # one image may be wrong: the first limit above 0.50
    assert S.mark_limits(worst, false_mark=0.03) == [0.701]              # none may
    assert S.mark_limits(worst, false_mark=0.02) == [None]               # not even none of 100 shows 2 %: no mark of the kind is certain
    assert S.mark_limits(worst, false_mark=0.08) == [0.001]              # all three may: every mark is certain
    assert S.mark_limits(np.where(np.isinf(worst), np.nan, worst), false_mark=0.05) == [0.501]       # no wrong mark, written as nan
    # Two kinds share the allowed chance of wrong limits: each is held at 97.5 %, where 1 of 100 gives 0.0545: too many for 5 %
    two = np.concatenate([worst, np.full((100, 1), -np.inf)], 1)
    assert S.mark_limits(two, false_mark=0.05) == [0.701, 0.001]


def test_a_limit_keeps_every_source_of_the_validation_images_within_the_share_too():
    # The 100 images and three wrong marks of the test above (low ends 0.30, 0.50, 0.70, in the first three images): over all of
    # them one image may be wrong at 5 %, so the limit is 0.501. Now the images come from two sources. Of 10 images 5 % is half an
    # image: none of them may have a wrong certain mark. Of 90 it is four, of 20 one.
    worst = np.full((100, 1), -np.inf)
    worst[:3, 0] = 0.30, 0.50, 0.70

    def held(sources, false_mark=0.05, worst=worst):
        return S.mark_limits(worst, false_mark, sources=sources)
    assert held(['a'] * 90 + ['b'] * 10) == [0.501]                               # all three are of a, which may have four: as without sources
    assert held(['a', 'a', 'b'] + ['a'] * 88 + ['b'] * 9) == [0.701]              # the one at 0.70 is of b, which may have none: above it
    assert held(['b', 'a', 'a'] + ['a'] * 88 + ['b'] * 9) == [0.501]              # the one at 0.30 is: the limit over all leaves it out already
    assert held(['a', 'a', 'b'] + ['a'] * 78 + ['b'] * 19) == [0.501]             # b has 20 images: one of 20 is 5 %, and it may have that one
    # at 8 % all three may be wrong over all (0.001, the test above); of b's 20 images only one may (1.6), and b has two of them
    assert held(['a', 'b', 'b'] + ['a'] * 79 + ['b'] * 18, false_mark=0.08) == [0.501]
    assert held([1, 1, 2] + [1] * 88 + [2] * 9) == held(np.array(['a', 'a', 'b'] + ['a'] * 88 + ['b'] * 9)) == [0.701]      # however sources are named
    # a wrong mark that no limit leaves out, in a source that may have none: no mark of the kind is certain
    assert held(['a', 'a', 'b'] + ['a'] * 88 + ['b'] * 9, worst=np.where(worst == 0.70, 1.0, worst)) == [None]
    assert S.mark_limits(np.where(worst == 0.70, 1.0, worst), 0.05) == [0.501]    # without sources that one image is the one that may be wrong
    # The count a source may have is a whole number: 29 of 100 at 29 %, though 0.29 x 100 is 28.999999999999996 in a computer. (Over
    # all 1,100 images 29 are 2.6 %, far below.)
    many = np.full((1100, 1), -np.inf)
    many[:29, 0] = 0.70
    assert held(['b'] * 100 + ['a'] * 1000, false_mark=0.29, worst=many) == [0.001]
    many[29, 0] = 0.70                                                            # thirty of the hundred are too many
    assert held(['b'] * 100 + ['a'] * 1000, false_mark=0.29, worst=many) == [0.701]
    with pytest.raises(ValueError, match='2 sources for 100 images: name the source of every image'):
        held(['a', 'b'])


def limit_of(sources, wrong, false_mark=0.05):
    """the limit of one kind for sources [(name, images), ...] and the wrong marks {name: low ends} of some of their images"""
    names = [name for name, images in sources for _ in range(images)]
    worst = np.full((len(names), 1), -np.inf)
    for name, low_ends in wrong.items():
        worst[names.index(name):names.index(name) + len(low_ends), 0] = low_ends
    return S.mark_limits(worst, false_mark, sources=names), S.mark_limits(worst, false_mark)


def test_every_source_is_held_whichever_it_is_by_name_and_by_size():
    # In each case the bound over all images allows every wrong mark (without sources the limit is the lowest of the grid, 0.001):
    # 1 of 182 is bounded by 2.6 %, 2 of 2,020 by 0.31 %, 3 of 1,050 by 0.74 %. So what raises the limit is one source.
    # As in the release: 149, 11 and 22 images. The middle source by name, and the smallest, has one wrong mark at 0.70 and may
    # have none (5 % of 11 is 0.55): the limit is the first above it
    assert limit_of([('ddr', 149), ('idrid', 11), ('maples', 22)], {'idrid': [0.70]}) == ([0.701], [0.001])
    # the first source by name: of its 20 images one may be wrong (5 % of 20), and two are, at 0.60 and 0.70
    assert limit_of([('a', 20), ('b', 1000), ('c', 1000)], {'a': [0.60, 0.70]}) == ([0.601], [0.001])
    # the middle one by name and by size: of its 40 images two may be wrong, and three are, at 0.50, 0.60 and 0.70. The smallest
    # source, the last by name, has no wrong mark
    assert limit_of([('a', 1000), ('b', 40), ('c', 10)], {'b': [0.50, 0.60, 0.70]}) == ([0.501], [0.001])
    # the last by name, and the largest: of its 1,000 images 50 may be wrong; of the 40 of the first source two are, which it may have
    assert limit_of([('a', 40), ('b', 1000)], {'a': [0.60, 0.70]}) == ([0.001], [0.001])


def test_a_source_just_short_of_one_more_image_may_not_have_it():
    # 5 % of 19 images is 0.95 of an image: none may have a wrong certain mark, and one has (at 0.70). Over all 2,019 images one is
    # allowed (bound 0.23 %). The same for 18 images (0.9).
    assert limit_of([('few', 19), ('many', 2000)], {'few': [0.70]}) == ([0.701], [0.001])
    assert limit_of([('few', 18), ('many', 2000)], {'few': [0.70]}) == ([0.701], [0.001])
    # 5 % of 39 is 1.95: one may, two (at 0.60 and 0.70) may not
    assert limit_of([('few', 39), ('many', 2000)], {'few': [0.60, 0.70]}) == ([0.601], [0.001])
    assert limit_of([('few', 40), ('many', 2000)], {'few': [0.60, 0.70]}) == ([0.001], [0.001])      # of 40, two may
    # 1 % of 99 is 0.99: none. (What is added against the rounding of a computer is far less than a hundredth of an image.)
    assert limit_of([('few', 99), ('many', 2000)], {'few': [0.70]}, false_mark=0.01) == ([0.701], [0.001])
    assert limit_of([('few', 100), ('many', 2000)], {'few': [0.70]}, false_mark=0.01) == ([0.001], [0.001])


def test_every_image_needs_the_name_of_its_source():
    # 100 images, the first with a wrong mark at 0.70. Sources are one name for every image. An image without a name would be held
    # with the other unnamed ones as a source of their own, which may then have as many wrong marks as a real source of that size
    worst = np.full((100, 1), -np.inf)
    worst[0, 0] = 0.70
    for nobody in (None, float('nan'), '', '  '):
        with pytest.raises(ValueError, match='1 of the 100 images have no source: name the source of every image'):
            S.mark_limits(worst, sources=[nobody] + ['a'] * 99)
    with pytest.raises(ValueError, match='sources: one name for every image, as a list; got str'):      # its letters would be the names
        S.mark_limits(worst, sources='a' * 100)
    with pytest.raises(ValueError, match='sources: one name for every image, as a list; got dict'):     # its keys would be
        S.mark_limits(worst, sources={n: 'a' for n in range(100)})
    with pytest.raises(ValueError, match='sources: one name for every image, as a list; got int'):
        S.mark_limits(worst, sources=100)
    # names are held as text, with the blanks around them taken off: ' b' and 'b' are one source of 20 images, which may have the one
    # wrong mark (5 % of 20; over all, 1 of 100 is bounded by 4.7 %). As a source of its own, the one image named ' b' might have none
    assert S.mark_limits(worst, sources=[' b'] + ['b'] * 19 + ['a'] * 80) == [0.001]
    assert S.mark_limits(worst, sources=('b',) * 10 + ('a',) * 90) == [0.701]     # a tuple is a list of names too; of 10 images none may


# ------------------------------------------------------------------ the tool
def marker(limits=None, passes=1, **more):
    """A tool that marks, in every image, a block of haemorrhage at rows 2-3, columns 4-5 of a map of 10 x 10 (0.9) and one pixel of
    hard exudate at row 9, column 0 (0.6). The map shows the part of the image from 50 pixels to the right on, 100 pixels wide and high.
    With several passes the block is 0.9 + 0.01 x (the pass, counted from the middle one)."""
    def predict(image):
        maps = np.zeros((passes, 2, 10, 10))
        maps[:, 0, 2:4, 4:6] = 0.9 + 0.01 * (np.arange(passes) - (passes - 1) / 2)[:, None, None]
        maps[:, 1, 9, 0] = 0.6
        return (maps if passes > 1 else maps[0]), (50, 0, 100, 100)
    tool = S.SegmentationTool(predict, 'mark_lesions', 'Marks the lesions in one photograph.', KINDS, modality='photograph', **more)
    if limits:
        tool.use_limits(dict(made_from=tool.made_from(), validated=True, images=100, samples=None, level=0.95, allowed=dict(false_mark=0.05, delta=0.05),
                             kinds=dict(zip(KINDS, limits))))
    return tool


def photograph(brightness=100):
    return Image.new('RGB', (200, 100), (brightness,) * 3)


def test_a_mark_is_told_with_its_place_in_the_image():
    read = marker().read({'id': '1', 'image': photograph()})
    # The block: its middle is 5 of 10 columns and 3 of 10 rows into the map, so 50 + 50 = 100 of 200 pixels across and 30 of 100
    # down: x 0.5, y 0.3, above the centre. It reaches from 90 to 110 across and 20 to 40 down, and takes 4 of 100 parts of the map,
    # which is half the image: 0.02. The pixel: its middle at 50 + 5 = 55 of 200 across and 95 of 100 down, lower left; 0.005.
    assert read['marks'] == [
        dict(kind='haemorrhages', place='above the centre', x=0.5, y=0.3, box=[0.45, 0.2, 0.55, 0.4], area=0.02, probability=0.9, interval=None, certain=None, rgb=list(BLUE)),
        dict(kind='hard exudates', place='lower left', x=0.275, y=0.95, box=[0.25, 0.9, 0.3, 1.0], area=0.005, probability=0.6, interval=None, certain=None, rgb=list(GREEN))]
    assert read['answer'] == {
        'marked': [{'kind': 'haemorrhages', 'colour_in_the_picture': 'light blue', 'marks': 1, 'share_of_the_image_percent': 2.0,
                    'largest': [{'place': 'above the centre', 'probability': 0.9}]},
                   {'kind': 'hard exudates', 'colour_in_the_picture': 'green', 'marks': 1, 'share_of_the_image_percent': 0.5,
                    'largest': [{'place': 'lower left', 'probability': 0.6}]}],
        'nothing_marked': [], 'network': 'deterministic: it reports no uncertainty of its own weights',
        'how_to_read': 'A mark shows where to look, it is no diagnosis. The tool overlooks lesions and marks things that are none: look at each place yourself.'}
    assert marker().run({'id': '1', 'image': photograph()}) == (read['answer'], {})       # no verdict: it decides nothing
    assert json.loads(json.dumps(read['marks'])) == read['marks']


def test_certain_goes_by_the_low_end_of_the_marks_own_interval():
    # five passes give the block 0.88, 0.89, 0.90, 0.91, 0.92: mean 0.9, and the 2.5 % point lies a tenth of the way from 0.88 to 0.89
    tool = marker(limits=[0.885, None], passes=5)
    marks = tool.read({'id': '1', 'image': photograph()})['marks']
    assert [(m['probability'], m['interval'], m['certain']) for m in marks] == [(0.9, [0.881, 0.919], False), (0.6, [0.6, 0.6], False)]
    marks = marker(limits=[0.88, 0.6], passes=5).read({'id': '1', 'image': photograph()})['marks']
    assert [m['certain'] for m in marks] == [True, True]                         # at the limit is certain
    answer = tool.read({'id': '1', 'image': photograph()})['answer']
    assert answer['marked'][0]['certain'] == 0 and answer['marked'][0]['largest'] == [{'place': 'above the centre', 'probability': 0.9, 'interval_95': [0.881, 0.919], 'certain': False}]
    assert answer['network'] == 'Bayesian' and answer['certain_means'] == 'on validation images, at most 5 % had a certain mark where no lesion of the kind was drawn'
    with pytest.raises(ValueError, match='3 passes per image, this image has 5'):       # an interval of other passes is another interval
        tool.use_limits(dict(tool.limits, samples=3))
        tool.read({'id': '1', 'image': photograph()})


def test_the_tool_sets_its_limits_on_validation_images_and_refuses_those_of_other_weights(tmp_path):
    tool = marker(version='stage 3')
    drawn = np.zeros((2, 10, 10))
    drawn[0, 3, 5] = 1                                                            # on the block; nothing is drawn at the pixel of exudate
    line = tool.worst(marker().predict(None)[0], drawn)
    assert list(line) == [-np.inf, 0.6]
    limits = tool.calibrate(np.stack([line] * 100), false_mark=0.05, passes=1)   # every image has a wrong exudate at 0.6: certain only above it
    assert limits['kinds'] == {'haemorrhages': 0.001, 'hard exudates': 0.601} and tool.validated and limits['images'] == 100
    tool.save_limits(tmp_path / 'limits.json')
    assert marker(version='stage 3', limits=None).load_limits(tmp_path / 'limits.json') == limits
    for other in (marker(version='stage 4'), marker(version='stage 3', cut=0.4), marker(version='stage 3', smallest=2)):
        with pytest.raises(ValueError, match='another network or for other marks'):
            other.load_limits(tmp_path / 'limits.json')
    with pytest.raises(ValueError, match='set on 95 % intervals, and the tool gives 90 % intervals'):       # the low end of another interval is another number
        marker(version='stage 3', level=0.9).load_limits(tmp_path / 'limits.json')
    with pytest.warns(UserWarning, match='no version'):                          # without a name for the weights nothing could tell them apart
        marker(limits=[0.5, 0.5]).save_limits(tmp_path / 'unnamed.json')


def test_limits_set_with_the_sources_of_the_images_keep_them_and_the_model_is_told_what_they_cover(tmp_path):
    # Two kinds share the allowed chance, so each is held at 97.5 %: the bound for 1 of 100 is 0.0545, for 2 of 100 0.0704. At 6 %
    # one image may have a wrong certain exudate over all, so the limit is 0.501 (wrong marks at 0.30, 0.50 and 0.70). The image
    # with the one at 0.70 is of source b, and of b's 10 images none may have one (6 % of 10 is 0.6): 0.701.
    tool, case = marker(version='stage 3'), {'id': '1', 'image': photograph()}
    worst = np.full((100, 2), -np.inf)
    worst[:3, 1] = 0.30, 0.50, 0.70
    over_all = tool.calibrate(worst, false_mark=0.06, passes=1)
    assert over_all['kinds'] == {'haemorrhages': 0.001, 'hard exudates': 0.501} and 'sources' not in over_all
    assert [m['certain'] for m in tool.read(case)['marks']] == [True, True]      # the exudate of the tool is at 0.6
    assert tool.read(case)['answer']['certain_means'] == 'on validation images, at most 6 % had a certain mark where no lesion of the kind was drawn'
    limits = tool.calibrate(worst, false_mark=0.06, passes=1, sources=['a', 'a', 'b'] + ['a'] * 88 + ['b'] * 9)
    assert limits['kinds'] == {'haemorrhages': 0.001, 'hard exudates': 0.701} and limits['sources'] == {'a': 90, 'b': 10} and limits['images'] == 100
    assert [m['certain'] for m in tool.read(case)['marks']] == [True, False]
    told = tool.read(case)['answer']['certain_means']
    assert told == ('on validation images, at most 6 % had a certain mark where no lesion of the kind was drawn, and at most 6 % '
                    'of those of each of their sources by itself; of images from another source nothing is known')
    # How many sources there were is not told as a number: a whole number in the tool's answer is one that a report may quote as a
    # count of marks ('in 2 places'). The sentence holds two shares, both 6 %, and nothing else
    assert R.quoted({'certain_means': told}) == ([0.06, 0.06], [], [])
    tool.save_limits(tmp_path / 'limits.json')
    again = marker(version='stage 3')
    assert again.load_limits(tmp_path / 'limits.json') == limits                 # the sources stay with the limits
    assert again.read(case)['answer'] == tool.read(case)['answer']
    again.use_limits(dict(limits, validated=False))                              # limits that nobody validated promise nothing of any source
    assert again.read(case)['answer']['certain_means'] == 'limits set by hand, not validated'
    # the sources of a limits file are the images of every source, and add up to the images: anything else is no such file
    for wrong in (3, [], {}, {'a': 90, 'b': 11}, {'a': 100, 'b': 0}, {'a': 90, 'b': 10.0}, {'a': 99, 'b': True}):       # each adds up to 100 but the fourth
        with pytest.raises(ValueError, match='the sources of these limits .* are not the number of validation images of every source'):
            marker(version='stage 3').use_limits(dict(limits, sources=wrong))
    # One source is no rule of its own: the bound over all its images holds it already (1 of 100 at 6 %: the limit is 0.501, as
    # without sources), and the model is not told of sources
    one = marker(version='stage 3')
    assert one.calibrate(worst, false_mark=0.06, passes=1, sources=['clinic'] * 100)['sources'] == {'clinic': 100}
    assert one.limits['kinds'] == over_all['kinds']
    assert one.read(case)['answer']['certain_means'] == 'on validation images, at most 6 % had a certain mark where no lesion of the kind was drawn'


def test_the_picture_has_a_line_round_every_mark_and_leaves_the_mark_to_be_seen():
    picture = np.asarray(marker().read({'id': '1', 'image': photograph()})['picture'])
    # In the picture (200 x 100, not made smaller) the block lies at columns 90 to 109, rows 20 to 39. The line is 2 pixels wide and
    # keeps more than 3 pixels away: in row 30 it is at columns 85 and 86 (5 and 4 pixels from column 90), not at 87 or 84.
    assert picture.shape == (100, 200, 3)
    assert [tuple(picture[30, column]) for column in (84, 85, 86, 87, 88, 95)] == [GREY, BLUE, BLUE, GREY, GREY, GREY]
    assert tuple(picture[14, 100]) == GREY and tuple(picture[15, 100]) == BLUE and tuple(picture[16, 100]) == BLUE and tuple(picture[17, 100]) == GREY
    # the pixel of exudate lies at columns 50 to 59, rows 90 to 99: its line is green, 4 and 5 pixels to its left and right
    assert tuple(picture[95, 45]) == GREEN and tuple(picture[95, 64]) == GREEN and tuple(picture[95, 55]) == GREY
    blue = (picture == BLUE).all(2).sum()
    # A mark that is not certain gets a broken line: every other 4 pixels along the diagonals. (30, 85) is on it, (30, 86) is not
    broken = np.asarray(marker(limits=[0.95, 0.5]).read({'id': '1', 'image': photograph()})['picture'])
    assert tuple(broken[30, 85]) == BLUE and tuple(broken[30, 86]) == GREY and 0.3 * blue < (broken == BLUE).all(2).sum() < 0.7 * blue
    assert (np.asarray(marker(limits=[0.899, 0.5]).read({'id': '1', 'image': photograph()})['picture']) == picture).all()    # certain: the whole line


def test_an_image_given_as_an_array_of_pixels_gets_its_picture_too():
    read, same = marker().read({'id': '1', 'image': np.full((100, 200, 3), 100, dtype=np.uint8)}), marker().read({'id': '1', 'image': photograph()})
    assert read['marks'] == same['marks'] and (np.asarray(read['picture']) == np.asarray(same['picture'])).all()
    grey = marker().read({'id': '1', 'image': np.full((100, 200), 100, dtype=np.uint8)})         # one number a pixel: the lines are in colour all the same
    assert grey['marks'] == same['marks'] and (np.asarray(grey['picture']) == np.asarray(same['picture'])).all()
    assert S.picture_of(np.zeros((3, 100, 200), dtype=np.float32)) is None and S.picture_of(None) is None      # a prepared tensor is no picture


def test_the_picture_of_an_image_of_16_bits_shows_what_is_on_it():
    x = np.full((100, 200), 1000, dtype=np.uint16)
    x[:, 100:] = 3000
    picture = np.asarray(marker().read({'id': '1', 'image': Image.fromarray(x)})['picture'])
    # from its darkest to its brightest point: the left half black, the right half white. Taken as 8 bits, all of it would be white
    assert tuple(picture[60, 20]) == (0, 0, 0) and tuple(picture[60, 180]) == (255, 255, 255) and tuple(picture[30, 85]) == BLUE


def test_without_a_picture_the_places_are_told_within_the_map():
    # The tool reads another field of the case, which is no picture. Nothing says how large the image is, so the part of it that the
    # network names (from 50 pixels on) cannot be placed: the block's middle is 5 of 10 columns and 3 of 10 rows into the map, the
    # pixel of exudate half a column and 9.5 rows; they take 4 and 1 of its 100 parts
    read = marker(input='scan').read({'id': '1', 'image': photograph(), 'scan': np.zeros((3, 8, 8), dtype=np.float32)})
    assert read['picture'] is None
    assert [(m['kind'], m['place'], m['x'], m['y'], m['area']) for m in read['marks']] == [('haemorrhages', 'above the centre', 0.5, 0.3, 0.04), ('hard exudates', 'lower left', 0.05, 0.95, 0.01)]


def test_a_map_is_laid_into_the_picture_pixel_by_pixel():
    # twice as large, one pixel in from the left and from the top: the one pixel of the map becomes a block of 2 x 2
    assert np.argwhere(S.placed(np.array([[1, 0], [0, 0]], dtype=bool), (1, 1, 4, 4), (6, 6))).tolist() == [[1, 1], [1, 2], [2, 1], [2, 2]]
    # half as large: a pixel of the picture covers 2 x 2 of the map, and is set where one of them is
    small = np.zeros((4, 4), dtype=bool)
    small[3, 2] = True
    assert np.argwhere(S.placed(small, (0, 0, 2, 2), (2, 2))).tolist() == [[1, 1]]
    assert S.placed(np.array([[0, 1, 0]], dtype=bool), (0, 0, 2, 1), (1, 2)).tolist() == [[True, True]]       # three shown in two: the middle one is in both
    # what lies outside the picture is cut off: a map of 2 x 2 that begins one pixel left of it, and one that lies beside it
    assert S.placed(np.ones((2, 2), dtype=bool), (-1, 0, 2, 2), (2, 2)).tolist() == [[True, False], [True, False]]
    assert not S.placed(np.ones((2, 2), dtype=bool), (5, 5, 2, 2), (2, 2)).any()


def test_a_mark_of_one_pixel_is_still_there_in_a_smaller_picture():
    def predict(image):
        maps = np.zeros((1, 2048, 2048), dtype=np.float32)
        maps[0, 1001, 1001] = 0.9
        return maps
    read = S.SegmentationTool(predict, 'mark', 'Marks.', ['spots']).read({'id': '1', 'image': Image.new('RGB', (2048, 2048), GREY)})
    picture = np.asarray(read['picture'])
    # The picture is 1024 pixels a side: its pixel (500, 500) covers the map's 1000 and 1001. There the line is 3 pixels wide and
    # keeps more than 8 away: in row 500 at columns 509 to 511
    assert picture.shape == (1024, 1024, 3) and [m['place'] for m in read['marks']] == ['centre']
    assert [tuple(picture[500, column]) for column in (500, 508, 509, 510, 511, 512)] == [GREY, GREY, BLUE, BLUE, BLUE, GREY]


def test_the_model_is_told_the_largest_marks_and_how_many_there_are():
    def predict(image):
        maps = np.zeros((2, 10, 10))
        maps[0, 0, 0], maps[0, 4:6, 4:7], maps[0, 8:10, 8:10] = 0.7, 0.8, 0.6          # marks of 1, 6 and 4 pixels
        return maps
    read = S.SegmentationTool(predict, 'mark_lesions', 'Marks.', KINDS, told=2).read({'id': '1', 'image': photograph()})
    assert [(m['place'], m['area']) for m in read['marks']] == [('centre', 0.06), ('lower right', 0.04), ('upper left', 0.01)]
    one = read['answer']['marked'][0]
    assert (one['marks'], one['share_of_the_image_percent']) == (3, 11.0) and [m['place'] for m in one['largest']] == ['centre', 'lower right']


def test_a_case_can_bring_its_maps():
    maps = np.zeros((2, 10, 10))
    maps[1, 0, 0] = 0.8
    read = marker().read({'id': '1', 'maps': {'mark_lesions': maps}})            # no image: no picture, and the map is the whole image
    assert read['picture'] is None and [(m['kind'], m['place'], m['area']) for m in read['marks']] == [('hard exudates', 'upper left', 0.01)]
    assert read['answer']['nothing_marked'] == ['haemorrhages']
    with pytest.raises(KeyError):
        marker().read({'id': '1'})


def test_names_and_colours_are_checked():
    for wrong in (dict(name='mark lesions'), dict(kinds=[]), dict(kinds=['a', 'a']), dict(kinds=list('abcdefg'))):
        with pytest.raises(ValueError):
            S.SegmentationTool(None, **dict(dict(name='mark', description='d', kinds=KINDS), **wrong))
    tool = S.SegmentationTool(None, 'mark', 'd', list('abcdefg'), colours={k: ('red', (255, 0, 0)) for k in 'abcdefg'})
    assert tool.legend().startswith('red: a, red: b')
    assert marker().legend() == 'light blue: haemorrhages, green: hard exudates' and marker().first and marker().findings == ()


# ------------------------------------------------------------------ the order of a case
def classifier(**options):
    """the classifier of helpers.py (present from a brightness of 0.71), for the same kind of image as the tool that marks"""
    return brightness_tool(**dict(dict(modality='photograph'), **options))


class Asked(Writer):
    """... and it keeps which tools it was offered at each call"""

    def __init__(self, words, calls):
        Writer.__init__(self, words, calls)
        self.offered = []

    def __call__(self, messages, tools):
        self.offered.append([t['function']['name'] for t in tools])
        return Writer.__call__(self, messages, tools)


def roles(messages):
    return [(m['role'], m.get('name')) for m in messages]


def images_in(messages):
    return [c['image'] for m in messages if isinstance(m['content'], list) for c in m['content'] if c['type'] == 'image']


def test_the_model_is_shown_the_marks_before_any_other_tool_answers():
    result = Agent(MockLLM(), [classifier(), marker()]).run(photograph(BRIGHT), case_id='1')
    # the stand-in calls both at once: the classifier is told to wait, the marks are answered, the picture follows, then the classifier
    assert roles(result['messages']) == [('system', None), ('user', None), ('assistant', None), ('tool', 'classify_lesion'), ('tool', 'mark_lesions'), ('user', None),
                                         ('assistant', None), ('tool', 'classify_lesion'), ('assistant', None), ('tool', 'submit_decision')]
    assert json.loads(result['messages'][3]['content']) == {'error': 'call first: mark_lesions'}
    shown = result['messages'][5]['content']
    assert [c['type'] for c in shown] == ['image', 'text'] and shown[0]['image'] is result['pictures']['mark_lesions']
    assert shown[1]['text'] == 'The same image with the marks of mark_lesions (light blue: haemorrhages, green: hard exudates) drawn in. A mark shows where to look: look at each place, then go on.'
    assert (result['action'], result['findings_present'], result['why']) == ('report', ['lesion'], 'model and validated rule agree')
    assert [m['kind'] for m in result['marks']['mark_lesions']] == KINDS and result['validated'] and list(result['verdicts']) == ['lesion']
    assert set(result['tool_answers']) == {'mark_lesions', 'classify_lesion'} and [f['finding'] for f in result['findings']] == ['lesion']


def test_no_other_tool_answers_in_the_turn_the_marks_were_asked_for():
    llm = ScriptedLLM([{'content': '', 'tool_calls': [{'name': 'mark_lesions', 'arguments': {'case_id': '1'}}, {'name': 'classify_lesion', 'arguments': {'case_id': '1'}}]},
                       call('classify_lesion', case_id='1'), call('mark_lesions', case_id='1'), decision('report', ['lesion'])])
    read = []

    def predict(image):
        """the block of `marker`, a tenth less probable at every reading: 0.9, 0.8, ... (as a network that draws new weights gives another answer each time)"""
        read.append(1)
        maps = np.zeros((2, 10, 10))
        maps[0, 2:4, 4:6] = 1.0 - 0.1 * len(read)
        return maps
    result = Agent(llm, [S.SegmentationTool(predict, 'mark_lesions', 'Marks the lesions in one photograph.', KINDS, modality='photograph'), classifier()]).run(photograph(BRIGHT), case_id='1')
    answers = [json.loads(m['content']) for m in result['messages'] if m['role'] == 'tool']
    assert answers[1] == {'error': 'look at the image with the marks first, then call again'} and 'findings' in answers[2]
    assert answers[0]['marked'][0]['largest'][0]['probability'] == 0.9 and answers[3] == answers[0] and len(read) == 1      # asked again it gives its first answer again: it has read once
    assert len(images_in(result['messages'])) == 2 and result['action'] == 'report'  # and the picture is shown once
    # asked in the right order, the picture stands between the two answers
    llm = ScriptedLLM([call('mark_lesions', case_id='1'), call('classify_lesion', case_id='1'), decision('report', ['lesion'])])
    result = Agent(llm, [marker(), classifier()]).run(photograph(BRIGHT), case_id='1')
    assert roles(result['messages'])[2:] == [('assistant', None), ('tool', 'mark_lesions'), ('user', None), ('assistant', None), ('tool', 'classify_lesion'),
                                             ('assistant', None), ('tool', 'submit_decision')] and result['action'] == 'report'
    blind = Agent(MockLLM(), [marker(), classifier()], see_image=False).run(photograph(BRIGHT), case_id='1')
    assert not images_in(blind['messages']) and blind['action'] == 'report' and 'mark_lesions' in blind['pictures']      # the model sees neither, the result has it


def test_marks_asked_for_under_the_name_of_another_case_are_not_given():
    script = [call('mark_lesions', case_id='2'), call('mark_lesions', case_id='1'), call('classify_lesion', case_id='1'), decision('report', ['lesion'])]
    result = Agent(ScriptedLLM(list(script)), [marker(), classifier()]).run(photograph(BRIGHT), case_id='1')
    answers = [json.loads(m['content']) for m in result['messages'] if m['role'] == 'tool']
    assert answers[0] == {'error': 'this is case 1, and the call names another; call mark_lesions again with case_id "1"'} and 'marked' in answers[1]
    assert roles(result['messages'])[2:6] == [('assistant', None), ('tool', 'mark_lesions'), ('assistant', None), ('tool', 'mark_lesions')]      # no picture after the first
    assert len(images_in(result['messages'])) == 2 and result['action'] == 'report'
    # with a report: it is told once more, and the marks it then asks for by the right name are looked at
    result, llm = with_report([SEES, WRITES], list(script))
    assert [kind for kind, _ in llm.asked] == ['call', 'call', 'say', 'call', 'call', 'say']
    look = llm.asked[2][1]
    assert json.loads(look[3]['content']) == {'error': 'this is case 1, and the call names another; call mark_lesions again with case_id "1"'} and text_of(look[4:5]) == 'Call mark_lesions first.'
    assert 'marked' in json.loads(look[6]['content']) and len(images_in(look)) == 2 and len(result['marks']['mark_lesions']) == 2 and result['action'] == 'report'


def test_a_call_that_is_not_answered_is_told_whether_the_tool_or_the_case_was_wrong():
    # 'no such tool or case' left a small model guessing which, and it made the same call until its turns were used up
    script = [call('read_ecg', case_id='1'), call('classify_lesion', case_id='2'), call('classify_lesion'), call('mark_lesions', case_id='1'), call('classify_lesion', case_id='1'),
              decision('report', ['lesion'])]
    result = Agent(ScriptedLLM(list(script)), [marker(), classifier()]).run(photograph(BRIGHT), case_id='1')
    answers = [json.loads(m['content']) for m in result['messages'] if m['role'] == 'tool']
    assert answers[0] == {'error': 'no tool read_ecg here; the tools are mark_lesions, classify_lesion, submit_decision'}
    assert answers[1] == {'error': 'this is case 1, and the call names another; call classify_lesion again with case_id "1"'}
    assert answers[2] == {'error': 'this is case 1, and the call names no case that could be read; call classify_lesion again with case_id "1"'}      # it named none
    assert 'marked' in answers[3] and 'probability' in json.dumps(answers[4]) and result['action'] == 'report'
    # arguments that broke off are read as none: the call may have named this case, and is not told that it named another
    broken = Agent(ScriptedLLM([{'content': '', 'tool_calls': [{'name': 'mark_lesions', 'arguments': None}]}]), [marker(), classifier()], max_turns=1).run(photograph(BRIGHT), case_id='1')
    assert 'names no case that could be read; call mark_lesions again' in [m['content'] for m in broken['messages'] if m['role'] == 'tool'][0]
    empty = Agent(ScriptedLLM([call('classify_lesion', case_id='')]), [marker(), classifier()], max_turns=1).run(photograph(BRIGHT), case_id='1')
    assert 'names no case that could be read; call classify_lesion again' in [m['content'] for m in empty['messages'] if m['role'] == 'tool'][0]      # an empty name is none
    # before the look, the tools are those that mark: the classifier is none of them yet
    result, llm = with_report([SEES, WRITES], [call('classify_lesion', case_id='1')] + script[3:])
    look = llm.asked[2][1]
    assert json.loads(look[3]['content']) == {'error': 'no tool classify_lesion here; the tools are mark_lesions'} and text_of(look[4:5]) == 'Call mark_lesions first.'
    assert 'marked' in json.loads(look[6]['content']) and result['action'] == 'report'


def test_one_tool_that_marks_at_a_time():
    # the model is shown one picture with marks, and what it is asked speaks of one
    other = S.SegmentationTool(lambda image: np.zeros((1, 4, 4)), 'mark_vessels', 'Marks.', ['vessels'], modality='photograph')
    with pytest.raises(ValueError, match='one tool that marks lesions at a time, not mark_lesions and mark_vessels'):
        Agent(MockLLM(), [marker(), other, classifier()])


class Drawing:
    """as far as a tool sees it, a network that draws its weights with a seed"""

    def __init__(self, seed):
        self.seed, self.device = seed, types.SimpleNamespace(type='cpu')

    def __call__(self, image):
        return np.zeros((2, 4, 4))


def test_the_draws_and_the_level_of_a_tool_that_marks_belong_to_what_an_agent_is():
    tool = lambda seed, **more: S.SegmentationTool(Drawing(seed), 'mark_lesions', 'Marks.', KINDS, modality='photograph', **more)      # noqa: E731
    version = lambda one: Agent(MockLLM(), [one, classifier()]).version()        # noqa: E731
    assert (tool(3).describe()['seed'], tool(3).describe()['device']) == (3, 'cpu') and 'seed' not in marker().describe() and marker().describe()['level'] == 0.95
    # a results file made with other draws, or with intervals of another level, is not one to go on with (run_dataset goes by the version)
    assert version(tool(3)) == version(tool(3)) and version(tool(3)) != version(tool(4)) and version(tool(3)) != version(tool(3, level=0.9))


def test_without_the_marks_there_is_no_decision():
    llm = ScriptedLLM([call('classify_lesion', case_id='1'), decision('report', ['lesion'])])
    result = Agent(llm, [marker(), classifier()], max_turns=2).run(photograph(BRIGHT), case_id='1')
    assert [json.loads(m['content']) for m in result['messages'] if m['role'] == 'tool'] == [{'error': 'call first: mark_lesions'}, {'error': 'call first: classify_lesion, mark_lesions'}]
    assert (result['action'], result['why'], result['marks']) == ('refer', 'no valid decision from the model', {})


def test_a_tool_that_marks_changes_nothing_for_an_agent_without_one():
    alone, both = Agent(MockLLM(), [classifier()]), Agent(MockLLM(), [marker(), classifier()])
    result = alone.run(photograph(BRIGHT), case_id='1')
    assert 'marks' not in result and 'pictures' not in result and alone.first == [] and both.first == [both.tools[0]]
    assert alone.version() != both.version() and both.version() != Agent(MockLLM(), [marker(told=1), classifier()]).version()
    assert both.findings == ['lesion'] and both.validated


def test_how_a_lesion_looks_is_taken_from_the_tool_that_says_it():
    looks = dict(SIGNS, **{'haemorrhages': 'dark red blots'})
    for tools in ([marker(), classifier(signs=SIGNS)], [classifier(signs=SIGNS), marker()]):       # the tool that marks names two of them, and says nothing of their look
        assert Agent(MockLLM(), tools).signs == looks
    assert Agent(MockLLM(), [classifier(signs=SIGNS), marker(looks={'haemorrhages': 'blots'})]).signs['haemorrhages'] == 'blots'
    asked = R.look('photograph', looks, [], [marker(limits=[0.5, 0.5])])
    assert 'haemorrhages (dark red blots)' in asked and 'that the tool marked: light blue: haemorrhages, green: hard exudates. A broken line: the tool is not certain of that mark.\n' in asked
    assert 'broken' not in R.look('photograph', looks, [], [marker()]) and 'mark' not in R.look('photograph', looks, [])
    assert R.counted({'marked': [{'kind': 'haemorrhages', 'marks': 12, 'certain': 9}, {'kind': 'hard exudates', 'marks': 1, 'certain': 0}]}) == (
        'haemorrhages in 12 places (9 certain) and hard exudates in 1 place (0 certain)') and R.counted({'marked': []}) == 'nothing'


SEES = 'The disc is on the left.\nLESION: haemorrhages | above the centre | clear'
WRITES = '''FINDINGS: Haemorrhages are clear above the centre.
MEASURED: The probability is 90 % with a variance of 0.0002, which is very sure.
ASSESSMENT: The haemorrhages support the classifier's result; the tool marked 1 place of them.'''


def with_report(words, calls, brightness=BRIGHT, on_turn=None, **how):
    llm = Asked(words, calls)
    return Agent(llm, [marker(**how), classifier(**EYE)], report=True).run(photograph(brightness), case_id='1', on_turn=on_turn), llm


def test_a_call_of_no_tool_is_told_the_tools_of_the_conversation_it_stands_in():
    # after the look the marking tool is not offered again: the refusal does not send the model back to it
    result, llm = with_report([SEES, WRITES], [call('mark_lesions', case_id='1'), call('read_ecg', case_id='1'), call('classify_lesion', case_id='1'), decision('report', ['lesion'])])
    told = [json.loads(m['content']) for m in result['messages'] if m['role'] == 'tool' and m['name'] == 'read_ecg']
    assert told == [{'error': 'no tool read_ecg here; the tools are classify_lesion, submit_decision'}] and result['model']['action'] == 'report'


def test_a_run_whose_model_reasons_before_its_words_after_the_marks_has_a_name_of_its_own(monkeypatch):
    from medgemma_tools.llm import OpenAIServer
    server = OpenAIServer('http://localhost:8080/v1', 'medgemma-2-E4B-it')
    name = lambda llm, tools, **how: Agent(llm, tools, **how).version()          # noqa: E731
    both, alone = [marker(), classifier(**EYE)], [classifier(**EYE)]
    before = [name(server, both, report=True), name(server, both), name(server, alone, report=True), name(MockLLM(), both, report=True)]
    monkeypatch.setattr(OpenAIServer, 'AFTER_A_TOOL', 'otherwise')
    after = [name(server, both, report=True), name(server, both), name(server, alone, report=True), name(MockLLM(), both, report=True)]
    assert after[0] != before[0] and after[1:] == before[1:]                     # only where a turn in words follows a tool's answer, and the model has the rule


def test_with_a_report_it_asks_for_the_marks_looks_at_them_and_only_then_the_classifier_speaks():
    result, llm = with_report([SEES, WRITES], [call('mark_lesions', case_id='1'), call('classify_lesion', case_id='1'), decision('report', ['lesion'])])
    assert [kind for kind, _ in llm.asked] == ['call', 'say', 'call', 'call', 'say']
    first, look, ask, decide, write = [messages for _, messages in llm.asked]
    picture = result['pictures']['mark_lesions']
    assert [len(images_in(m)) for m in (first, look, ask, decide, write)] == [1, 2, 2, 2, 2]
    assert images_in(look)[1] is picture and images_in(ask)[1] is picture and images_in(ask)[0] is images_in(first)[0]
    assert text_of(first[1:]) == 'Case 1: one photograph. Before you describe it, call mark_lesions: it marks the places where it finds lesions.'
    assert roles(look) == [('system', None), ('user', None), ('assistant', None), ('tool', 'mark_lesions'), ('user', None)]
    assert ('tool', 'mark_lesions') in roles(write)                              # both turns in words follow the tool's answer: there a server lets the model reason (OpenAIServer.say)
    asked = text_of(look[-1:])
    assert asked.startswith('This is the same image again. A line is drawn round every place that the tool marked: light blue: haemorrhages, green: hard exudates.\n')
    assert 'broken line' not in asked and '1. Where is the optic disc?' in asked and 'LESION: name | place in the image | clear or possible' in asked
    assert 'classif' not in text_of(look) and 'probability of' not in text_of(look)          # of the classifier it has heard nothing yet
    assert llm.offered == [['mark_lesions'], ['classify_lesion', 'submit_decision'], ['classify_lesion', 'submit_decision']]         # each tool where it has its place
    # the conversation of the classifier and the decision: both images, what was marked, and the notes
    assert ask[0]['content'] == R.WEIGH and text_of(ask[1:2]) == (
        'Case 1: one photograph. The second image is the same one with the marks of mark_lesions drawn in (light blue: haemorrhages, green: hard exudates). '
        'It marked haemorrhages in 1 place and hard exudates in 1 place. Before any other tool spoke you noted in it:\n- clearly there: haemorrhages, above the centre\n'
        'Examine it and hand in your decision.')
    assert write[:5] == look and write[5]['content'] == SEES                     # the report goes on where the look ended
    assert result['seen'] == [dict(sign='haemorrhages', place='above the centre', clear=True)]
    assert result['action'] == 'report' and {k: v['by'] for k, v in result['report'].items()} == dict(findings='model', measured='model', assessment='model', next_step='program')
    steps = conversation(result)
    assert [(s['does'], s.get('marked', False)) for s in steps if s['who'] == 'model'] == [('mark', False), ('look', True), ('ask', False), ('decide', False), ('report', False)]
    card = conversation_card(steps, called='MedGemma')
    order = [card.index(words) for words in ('1. MedGemma asks the segmentation network where to look', '2. The segmentation network answers', 'haemorrhages: 1 mark',
                                             '3. MedGemma looks at the marked places, before the classifier has given a number', '4. MedGemma asks the classifier',
                                             '5. The classifier answers', '6. MedGemma weighs both and decides', '7. MedGemma writes the report')]
    assert order == sorted(order) and Page(card).balanced


def test_a_tool_that_marked_nothing_shows_no_picture_and_the_model_that_decides_is_told_so():
    assert marker(cut=0.95).read({'id': '1', 'image': photograph()})['picture'] is None      # nothing reaches the cut: there is nothing to show
    result, llm = with_report(['LESION: none', 'FINDINGS:\nMEASURED:\nASSESSMENT:'], [call('mark_lesions', case_id='1'), call('classify_lesion', case_id='1'), decision('report', ['lesion'])],
                              cut=0.95)
    first, look, ask, decide, write = [messages for _, messages in llm.asked]
    assert [len(images_in(m)) for m in (first, look, ask, decide, write)] == [1, 1, 1, 1, 1] and 'pictures' not in result      # the image once, as it is
    assert json.loads(look[3]['content'])['marked'] == [] and json.loads(look[3]['content'])['nothing_marked'] == KINDS
    assert text_of(look[-1:]).startswith('Look at this image: one photograph.')              # it looks at the image itself: no word of lines round marks
    assert text_of(ask[1:2]) == ('Case 1: one photograph. mark_lesions marked nothing in this image. It overlooks lesions: that alone does not show that there are none. '
                                 'Before any other tool spoke you saw no lesion in it. Examine it and hand in your decision.')
    assert result['action'] == 'report' and result['marks'] == {'mark_lesions': []}
    card = result_card(result)
    assert 'Nothing marked' in card and 'class="mgt-picture"' not in card and Page(card).balanced


def test_a_tool_with_marks_and_no_picture_is_not_said_to_have_marked_nothing():
    llm = Asked(['LESION: none', 'FINDINGS:\nMEASURED:\nASSESSMENT:'], [call('mark_lesions', case_id='1'), call('classify_lesion', case_id='1'), decision('report', ['lesion'])])
    case = {'id': '1', 'image': photograph(BRIGHT), 'scan': np.zeros((3, 8, 8), dtype=np.float32)}       # the tool reads the scan: there is no picture to draw in
    result = Agent(llm, [marker(input='scan'), classifier(**EYE)], report=True).run(case)
    first, look, ask, decide, write = [messages for _, messages in llm.asked]
    assert [len(images_in(m)) for m in (first, look, ask, decide, write)] == [1, 1, 1, 1, 1] and 'pictures' not in result and len(result['marks']['mark_lesions']) == 2
    assert text_of(look[-1:]).startswith('Look at this image: one photograph.')              # it looks at the image as it is
    assert text_of(ask[1:2]) == ('Case 1: one photograph. mark_lesions marked haemorrhages in 1 place and hard exudates in 1 place. There is no picture of its marks. '
                                 'Before any other tool spoke you saw no lesion in it. Examine it and hand in your decision.')


def test_the_model_that_decides_is_told_of_the_marks_in_an_image_given_as_an_array():
    def predict(image):
        p = np.asarray(image).mean() / 255
        return [[p - 0.01], [p + 0.01]]
    reads = ClassifierTool(predict, 'classify_lesion', 'Reads one photograph.', ['lesion'], modality='photograph', **EYE)
    reads.use_limits(limits_for(reads, (0.20, 0.71)))
    llm = Asked([SEES, WRITES], [call('mark_lesions', case_id='1'), call('classify_lesion', case_id='1'), decision('report', ['lesion'])])
    result = Agent(llm, [marker(), reads], report=True).run(np.full((100, 200, 3), BRIGHT, dtype=np.uint8), case_id='1')
    ask = llm.asked[2][1]
    assert 'It marked haemorrhages in 1 place and hard exudates in 1 place.' in text_of(ask[1:2]) and 'marked nothing' not in text_of(ask[1:2])
    assert len(images_in(ask)) == 2 and images_in(ask)[1] is result['pictures']['mark_lesions'] and result['action'] == 'report'


def test_the_page_says_which_of_five_steps_is_being_done():
    result, _ = with_report([SEES, WRITES], [call('mark_lesions', case_id='1'), call('classify_lesion', case_id='1'), decision('report', ['lesion'])])
    steps = conversation(result)
    model = [n for n, s in enumerate(steps) if s['who'] == 'model']
    said = [stage(steps[:n], 'MedGemma', marking=True) for n in (0, model[0] + 2, model[1] + 1, model[2] + 2, model[3] + 1)]
    assert said == ['Step 1 of 5: The segmentation network is marking where lesions may be.', 'Step 2 of 5: MedGemma is looking at the marked places.',
                    'Step 3 of 5: The classifier is reading the image.', 'Step 4 of 5: MedGemma is weighing what it saw against the classifier.',
                    'Step 5 of 5: MedGemma is writing the report.']
    assert stage([], 'MedGemma') == 'Step 1 of 4: MedGemma is looking at the image.'
    # and while the case is read: after the marks, the look, the classifier's call and answer, the decision and its receipt, the report
    said = []
    with_report([SEES, WRITES], [call('mark_lesions', case_id='1'), call('classify_lesion', case_id='1'), decision('report', ['lesion'])],
                on_turn=lambda messages, raw: said.append(stage(conversation(dict(messages=messages, raw=raw)), 'MedGemma', marking=True)[:11]))
    assert said == ['Step %s of 5' % n for n in '2334555']
    # A model that answers the request for the marks in words has not looked yet, and "no such case" is no answer of the classifier:
    # in both the marks come one turn later, and the page stays at step 1 until then
    for first in ({'content': 'I see a retina.', 'tool_calls': []}, call('mark_lesions', case_id='2')):
        said = []
        with_report([SEES, WRITES], [first, call('mark_lesions', case_id='1'), call('classify_lesion', case_id='1'), decision('report', ['lesion'])],
                    on_turn=lambda messages, raw: said.append(stage(conversation(dict(messages=messages, raw=raw)), 'MedGemma', marking=True)[:11]))
        assert said == ['Step %s of 5' % n for n in '12334555'], first


def test_a_look_at_the_marks_that_ended_without_its_list_is_asked_for_it_and_stays_a_look_at_the_marks():
    # with second_try, as the app runs: the page goes back to "looking at the marked places" while the model writes its list
    calls = [call('mark_lesions', case_id='1'), call('classify_lesion', case_id='1'), decision('report', ['lesion'])]
    llm, said = Asked(['I see the marked places.\n\nI will now format the response as requested.', SEES, WRITES], calls), []
    result = Agent(llm, [marker(), classifier(**EYE)], report=True, second_try=True).run(
        photograph(BRIGHT), case_id='1', on_turn=lambda messages, raw: said.append(stage(conversation(dict(messages=messages, raw=raw)), 'MedGemma', marking=True)[:11]))
    assert [kind for kind, _ in llm.asked] == ['call', 'say', 'say', 'call', 'call', 'say']
    again = llm.asked[2][1]
    assert text_of(again[-1:]).startswith('Your answer has no list of lesions yet.') and len(images_in(again)) == 2         # no image is shown a second time
    assert [(s['does'], s.get('marked', False)) for s in conversation(result) if s['who'] == 'model'] == [
        ('mark', False), ('look', True), ('look', True), ('ask', False), ('decide', False), ('report', False)]
    assert said == ['Step %s of 5' % n for n in '232334555']
    assert result['seen'] == [dict(sign='haemorrhages', place='above the centre', clear=True)] and result['action'] == 'report'


def test_a_model_that_does_not_ask_for_the_marks_looks_without_them_and_is_asked_again_later():
    silent = {'content': 'I see a retina.', 'tool_calls': []}
    result, llm = with_report(['LESION: none', 'FINDINGS:\nMEASURED:\nASSESSMENT:'],
                              [silent, silent, call('classify_lesion', case_id='1'), call('mark_lesions', case_id='1'), call('classify_lesion', case_id='1'), decision('report', ['lesion'])])
    assert [kind for kind, _ in llm.asked] == ['call', 'call', 'say', 'call', 'call', 'call', 'call', 'say']
    look = llm.asked[2][1]
    assert text_of(look[3:4]) == 'Call mark_lesions first.' and text_of(look[-1:]).startswith('Look at this image: one photograph.') and len(images_in(look)) == 1
    tools = [json.loads(m['content']) for m in result['messages'] if m['role'] == 'tool']
    assert tools[0] == {'error': 'call first: mark_lesions'} and 'marked' in tools[1] and 'findings' in tools[2]
    assert result['seen'] == [] and result['action'] == 'report' and len(result['marks']['mark_lesions']) == 2


def test_the_stand_in_takes_over_what_was_marked_and_a_certain_mark_speaks_against_absent():
    # a dark image: the classifier says absent. The stand-in notes every mark it was told of, a certain one as clear
    for limits, action, why in (([0.85, 0.9], 'refer', 'the model saw haemorrhages in the image, and the tool says absent'), (None, 'report', 'model and validated rule agree'),
                                ([0.95, 0.5], 'refer', 'the model saw hard exudates in the image, and the tool says absent')):
        result = Agent(MockLLM(), [marker(limits=limits), classifier()], report=True).run(photograph(DARK), case_id='1')
        assert (result['action'], result['why'], result['verdicts']) == (action, why, {'lesion': 'absent'}), limits
    assert [(s['sign'], s['place'], s['clear']) for s in result['seen']] == [('haemorrhages', 'above the centre', False), ('hard exudates', 'lower left', True)]
    assert Agent(MockLLM(), [classifier()], report=True).run(photograph(DARK), case_id='1')['seen'] == []       # without marks it sees nothing, as before
    assert Agent(MockLLM(sees='LESION: none'), [marker(limits=[0.85, 0.9]), classifier()], report=True).run(photograph(DARK), case_id='1')['action'] == 'report'


def test_a_report_may_quote_the_numbers_of_the_marks_and_no_others():
    calls = [call('mark_lesions', case_id='1'), call('classify_lesion', case_id='1'), decision('report', ['lesion'])]
    # The tool told: 1 mark of each kind, 2 % and 0.5 % of the image, probabilities 0.9 and 0.6. The classifier: 0.902 and what belongs to it
    for said, faults in (('covering 2 % of the image', []), ('and it gave another place 0.6', []), ('one of them on 0.5 % of the image', []),
                         ('covering 7 % of the image', ['a number that was not measured: 7 %']), ('in 4 places', ['a number that was not measured: 4']),
                         ('one of them on 50 % of the image', ['a number that was not measured: 50 %'])):      # the tool's 0.5 is a percentage already
        result, _ = with_report([SEES, WRITES.replace('the tool marked 1 place of them', 'the tool marked them, ' + said)], list(calls))
        assert result['report']['assessment']['faults'] == faults and result['report']['assessment']['by'] == ('program' if faults else 'model'), said
    # What may be quoted, by what it is: shares of a whole (a probability, the ends of an interval, a share in per cent as the fraction
    # it is, a percentage the tool said in a sentence), counts, and the level of the intervals
    told = {'marked': [{'marks': 34, 'certain': 3, 'share_of_the_image_percent': 0.5, 'largest': [{'probability': 0.6, 'interval_95': [0.5, 0.7], 'certain': True}]}],
            'network': 'Bayesian', 'certain_means': 'on validation images, at most 5 % had a certain mark where no lesion of the kind was drawn'}
    assert R.quoted(told) == ([0.005, 0.6, 0.5, 0.7, 0.05], [34, 3], [95])
    assert R.unmeasured('It marked 34 places, 3 of them certain, 60 % sure, on 0.5 % of the image; the 95 % interval is 0.5 to 0.7, and at most 5 % are wrong.', [], R.quoted(told)) == []
    # 34 marks are not 34 %, half a per cent is not a half, and 7 was never said
    assert R.unmeasured('It marked 34 % of the image, or 50 % of it, in 7 places.', [], ([0.005, 0.6], [34], [95])) == ['34 %', '50 %', '7']
    # A whole number without the sign is read as a count: 2 places are not the 2 % of the image, nor 60 places the probability of 0.6 ...
    assert R.unmeasured('It marked haemorrhages in 2 places, or in 60.', [], ([0.02, 0.6], [1], [95])) == ['2', '60']
    # ... while the sign of a range counts for both of its numbers, and a number with a decimal point is no count
    assert R.unmeasured('Between 2 and 60 % of it (2.0 and 60.0), in 1 place.', [], ([0.02, 0.6], [1], [95])) == []


# ------------------------------------------------------------------ the card of a result
def test_the_result_card_shows_the_picture_and_what_was_marked():
    result = Agent(MockLLM(), [marker(limits=[0.88, 0.9], passes=5), classifier()], report=True).run(photograph(BRIGHT), case_id='1')
    card = result_card(result, image=photograph(BRIGHT))
    page = Page(card)
    assert page.balanced and [attrs['class'] for tag, attrs in page.elements if tag == 'img'] == ['mgt-thumb', 'mgt-picture']
    picture = page.of('mgt-picture')[0]
    assert picture['alt'] == 'The image with a line round every marked place: haemorrhages, 1 mark, 1 certain; hard exudates, 1 mark, 0 certain'
    assert picture['src'].startswith('data:image/jpeg;base64,')
    words = ' '.join(page.words)
    for said in ('Where the segmentation network marked lesions', '2 marks', 'Haemorrhages', '1 mark, 1 certain', 'light blue line', 'Hard exudates', '1 mark, 0 certain',
                 'A broken line: the network is not certain of that mark.', 'A mark shows where to look.', 'Every mark', '0.881 to 0.919', 'above the centre'):
        assert said in words, said
    assert [attrs['style'] for attrs in page.of('mgt-swatch')] == ['background: rgb(110, 200, 255)', 'background: rgb(0, 225, 135)']
    order = [card.index(part) for part in ('<span>Report</span>', '<div class="mgt-finding mgt-marks">', '<div class="mgt-name">lesion</div>')]
    assert order == sorted(order) and 'One pass' not in words                   # the report, what was marked, what the classifier measured
    assert 'mark_lesions marked: haemorrhages: 1 mark, 1 certain; hard exudates: 1 mark, 0 certain' in result_text(result)
    # one pass and no limits: said so; nothing marked: said so, and no table
    plain = Page(result_card(Agent(MockLLM(), [marker(), classifier()]).run(photograph(BRIGHT), case_id='1')))
    assert 'One pass: no interval.' in ' '.join(plain.words) and '1 mark' in ' '.join(plain.words) and 'certain' not in ' '.join(plain.words).replace('certain enough', '')
    nothing = S.SegmentationTool(lambda image: np.zeros((2, 4, 4)), 'mark_lesions', 'Marks.', KINDS, modality='photograph')
    empty = Page(result_card(Agent(MockLLM(), [nothing, classifier()]).run(photograph(BRIGHT), case_id='1')))
    assert 'Nothing marked' in ' '.join(empty.words) and 'Every mark' not in ' '.join(empty.words) and empty.balanced
    assert not Page(result_card(Agent(MockLLM(), [classifier()]).run(photograph(BRIGHT), case_id='1'))).of('mgt-picture')


def test_the_card_names_the_level_of_the_marks_intervals_as_the_tool_gives_it():
    # five passes give the block 0.88 to 0.92: the central half of them reaches from 0.89 to 0.91
    result = Agent(MockLLM(), [marker(passes=5, level=0.5), classifier()]).run(photograph(BRIGHT), case_id='1')
    assert result['tool_answers']['mark_lesions']['marked'][0]['largest'][0]['interval_50'] == [0.89, 0.91]
    card = result_card(result)
    assert '<th>50 % interval</th>' in card and '<td>0.890 to 0.910</td>' in card and Page(card).balanced
    assert '<th>95 % interval</th>' in result_card(Agent(MockLLM(), [marker(passes=5), classifier()]).run(photograph(BRIGHT), case_id='1'))
    assert '<th>Interval</th>' in result_card(Agent(MockLLM(), [marker(), classifier()]).run(photograph(BRIGHT), case_id='1'))       # one pass: the rows say so


def test_what_a_mark_is_called_cannot_change_the_page():
    evil = S.SegmentationTool(lambda image: np.ones((1, 4, 4)), 'mark_lesions', 'Marks.', ['<script>alert(1)</script>'], modality='photograph')
    result = Agent(MockLLM(), [evil, classifier()]).run(photograph(BRIGHT), case_id='1')
    for card in (result_card(result), conversation_card(conversation(result))):
        assert '<script>' not in card and '&lt;script&gt;alert(1)&lt;/script&gt;' in card and Page(card).balanced


def test_a_results_file_holds_the_marks_and_no_picture(tmp_path):
    agent = Agent(MockLLM(), [marker(), classifier()])
    records = agent.run_dataset([{'id': '1', 'image': photograph(BRIGHT)}], out=str(tmp_path / 'results.jsonl'))
    with open(tmp_path / 'results.jsonl', encoding='utf-8') as f:
        line = json.loads(f.readline())
    assert 'pictures' not in line and [m['kind'] for m in line['marks']['mark_lesions']] == KINDS and line['rule'] == {'lesion': 'present'} and records[0]['id'] == '1'


# ------------------------------------------------------------------ a card for such a tool
MARKS = """
name: mark_lesions
description: Marks the lesions in one photograph.
modality: photograph
kinds: [haemorrhages, hard exudates]
looks: {haemorrhages: dark red blots}
loader: {module}:load
"""
LOADER = """
    import numpy as np

    def load():
        def predict(image):
            maps = np.zeros((2, 10, 10))
            maps[0, 2:4, 4:6] = 0.9
            return maps
        return predict
"""


def test_a_card_with_kinds_becomes_a_tool_that_marks(tmp_path):
    card = write(tmp_path, MARKS, LOADER, told=2, false_mark=0.05, version='weights of the test')
    tool = tool_from_card(card, show_limits=False)                               # an option of classifiers: a card that marks takes no notice of it
    assert isinstance(tool, S.SegmentationTool) and (tool.name, tool.kinds, tool.modality, tool.told) == ('mark_lesions', KINDS, 'photograph', 2)
    assert tool.signs == {'haemorrhages': 'dark red blots', 'hard exudates': ''} and tool.limits is None
    marks = tool.read({'id': '1', 'image': photograph()})['marks']               # the map is the whole image: 4 of its 100 parts
    assert [(m['kind'], m['place'], m['area'], m['x'], m['y']) for m in marks] == [('haemorrhages', 'above the centre', 0.04, 0.5, 0.3)]
    tool.calibrate(np.full((100, 2), -np.inf), false_mark=0.05, passes=1)
    tool.save_limits(tmp_path / 'card.limits.json')                              # where a card looks for them
    assert tool_from_card(card).limits['kinds'] == {'haemorrhages': 0.001, 'hard exudates': 0.001}
    assert tool_from_card(card, load_limits=False).limits is None
    with pytest.raises(ValueError, match='another allowed share of false marks'):
        tool_from_card(write(tmp_path, MARKS, LOADER, false_mark=0.1, version='weights of the test'))
    with pytest.raises(ValueError, match='another network or for other marks'):
        tool_from_card(write(tmp_path, MARKS, LOADER, version='other weights'))
    with pytest.raises(ValueError, match='unknown keys: missed'):
        tool_from_card(write(tmp_path, MARKS, LOADER, missed=0.05))
    with pytest.raises(ValueError, match='names every kind'):
        tool_from_card(write(tmp_path, MARKS, LOADER, colours={'haemorrhages': ['red', [255, 0, 0]]}), load_limits=False)
    with pytest.raises(ValueError, match='seed is for a torch network'):
        tool_from_card(write(tmp_path, MARKS, LOADER, seed=0), load_limits=False)
    red = tool_from_card(write(tmp_path, MARKS, LOADER, colours={'haemorrhages': ['red', [255, 0, 0]], 'hard exudates': ['white', [255, 255, 255]]}), load_limits=False)
    assert red.legend() == 'red: haemorrhages, white: hard exudates' and red.read({'id': '1', 'image': photograph()})['marks'][0]['rgb'] == [255, 0, 0]


def test_a_card_that_does_not_say_how_marks_are_cut_takes_it_from_its_limits(tmp_path):
    card = lambda **keys: write(tmp_path, MARKS, LOADER, version='weights of the test', **keys)      # noqa: E731
    chosen = tool_from_card(card(cut=0.3, smallest=2))                           # as an export does that chose the two on validation images
    chosen.calibrate(np.full((100, 2), -np.inf), passes=1)
    chosen.save_limits(tmp_path / 'card.limits.json')
    tool = tool_from_card(card())
    assert (tool.cut, tool.smallest) == (0.3, 2) and tool.validated              # the limits were set on marks cut like that
    plain = tool_from_card(card(), load_limits=False)
    assert (plain.cut, plain.smallest, plain.limits) == (0.5, 1, None)           # without them: what a tool takes by itself
    assert (tool_from_card(card(cut=0.3)).smallest, tool_from_card(card(smallest=2)).cut) == (2, 0.3)       # each of the two by itself
    with pytest.raises(ValueError, match='another network or for other marks'):  # a card that names its own takes only limits set with it
        tool_from_card(card(cut=0.4))


def test_a_network_reads_an_image_in_passes_that_can_be_fixed():
    torch = pytest.importorskip('torch')
    from medgemma_tools.torch_tools import GaussianWeights
    network = torch.nn.Conv2d(3, 2, 1)
    with torch.no_grad():                                                        # kind 0: the red of a pixel; kind 1: twice its green, less 1
        network.weight.copy_(torch.tensor([[1.0, 0, 0], [0, 2.0, 0]])[:, :, None, None])
        network.bias.copy_(torch.tensor([0.0, -1.0]))

    def prepare(image):
        return torch.tensor(np.asarray(image, dtype=np.float32)).permute(2, 0, 1) / 255, (0, 0, image.width, image.height)
    image = Image.new('RGB', (4, 2), (255, 51, 0))
    maps, box = S.SegmentationPredictor(network, prepare, device='cpu')(image)
    # red 1 -> logit 1; green 0.2 -> 2 x 0.2 - 1 = -0.6. With an offset of log 3 the odds are a third of that
    assert maps.shape == (1, 2, 2, 4) and box == (0, 0, 4, 2) and maps.dtype == np.float32
    assert np.allclose(maps[0, 0], 1 / (1 + np.exp(-1.0)), atol=1e-6) and np.allclose(maps[0, 1], 1 / (1 + np.exp(0.6)), atol=1e-6)
    shifted = S.SegmentationPredictor(network, prepare, offset=np.log(3), device='cpu')(image)[0]
    assert np.allclose(shifted[0, 0] / (1 - shifted[0, 0]), np.e / 3, atol=1e-5)
    # weights drawn at every pass: with a seed the same passes for every reading, and the state of the other random numbers stays
    GaussianWeights(network, {'weight': 0.5})
    predictor = S.SegmentationPredictor(network, prepare, samples=4, seed=3, device='cpu')
    torch.manual_seed(11)
    before = torch.rand(1)
    torch.manual_seed(11)
    first = predictor(image)[0]
    assert torch.rand(1) == before
    assert first.shape == (4, 2, 2, 4) and (first == predictor(image)[0]).all() and first[:, 0, 0, 0].std() > 0.01
    assert float(network.weight[0, 0, 0, 0]) == 1.0                              # the trained weights are put back
    free = S.SegmentationPredictor(network, prepare, samples=4, device='cpu')
    assert not (free(image)[0] == free(image)[0]).all()
    # limits set with a seed are those of the networks it draws on that kind of device; limits set without one are taken with any
    tool = lambda predict: S.SegmentationTool(predict, 'mark_lesions', 'Marks the lesions.', KINDS, version='stage 3')      # noqa: E731
    with_seed, without = tool(predictor), tool(free)
    assert with_seed.draws == dict(seed=3, device='cpu') and without.draws == {} and marker().draws == {}
    assert with_seed.made_from() == dict(with_seed.made_from(draws=False), seed=3, device='cpu') and without.made_from() == with_seed.made_from(draws=False)
    theirs = with_seed.calibrate(np.full((100, 2), -np.inf), passes=4)
    assert theirs['made_from']['seed'] == 3 and tool(S.SegmentationPredictor(network, prepare, samples=4, seed=3, device='cpu')).use_limits(theirs) == theirs
    with pytest.raises(ValueError, match='set with the random numbers of seed 3 on cpu, and the tool reads with the random numbers of seed 4 on cpu'):
        tool(S.SegmentationPredictor(network, prepare, samples=4, seed=4, device='cpu')).use_limits(theirs)
    with pytest.raises(ValueError, match='set with the random numbers of seed 3 on cpu, and the tool reads with new random numbers for every case'):
        without.use_limits(theirs)
    elsewhere = S.SegmentationPredictor(network, prepare, samples=4, seed=3, device='cpu')
    elsewhere.device = types.SimpleNamespace(type='mps')                         # a Mac: the same seed draws other weights there
    with pytest.raises(ValueError, match='seed 3 on cpu, and the tool reads with the random numbers of seed 3 on mps: set them again with the same seed'):
        tool(elsewhere).use_limits(theirs)
    anew = without.calibrate(np.full((100, 2), -np.inf), passes=4)                # new weights for every validation image
    assert 'seed' not in anew['made_from'] and with_seed.use_limits(anew) == anew and tool(elsewhere).use_limits(anew) == anew
    with pytest.raises(ValueError, match='another network or for other marks'):  # and still those of one network alone
        S.SegmentationTool(predictor, 'mark_lesions', 'Marks the lesions.', KINDS, version='stage 3 ').use_limits(anew)
    # ... and of its number of passes: the interval of 8 passes is another one, and one pass has none (its probability would be held to the limit)
    for passes in (8, 1):
        with pytest.raises(ValueError, match='set with 4 passes per image, and the tool reads with %d' % passes):
            tool(S.SegmentationPredictor(network, prepare, samples=passes, device='cpu')).use_limits(anew)
    assert without.calibrate(np.full((100, 2), -np.inf))['samples'] == 4          # where no passes are named, the limits say those of the tool's own network
    assert marker().own_passes is None and marker().calibrate(np.full((100, 2), -np.inf))['samples'] is None        # a function: only its maps tell, image by image
