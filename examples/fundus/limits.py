"""The limits that came with the weights, written as this package reads them.

    python examples/fundus/limits.py            ${FUNDUS_DR}/limits.json  ->  tool.limits.json beside the card

They were set where the validation images are, by the rule of medgemma_tools/calibration.py. Their numbers are copied
here, none is worked out. The new file names the weights by their checksum: with any other weights it is refused. But
limits.json names them by the name of their file alone. Weights that were trained further and saved under the same name
need a limits.json of their own: this script cannot tell that the old one is not theirs.

What the copy cannot carry over. The limits hold for images prepared as the validation images were, and fundus.py
repeats that preparation without its original script. And they were set with new draws of the weights for every
photograph, where the card takes the same 30 for all: its errors are those of these 30 networks, not the average over all
draws. (Tried on 459 photographs with a known answer: the 30 of this card missed as many as another 30, and as many on
average as 30 picked anew for every photograph out of these 60.) Where the original photographs of the validation set are,
limits set through this very card replace the copy (on another kind of machine without the card's seed, there and here):
    medgemma-tools calibrate examples/fundus/tool.yaml --cases validation.csv
"""
import json
import sys
from pathlib import Path, PurePosixPath

from medgemma_tools import tool_from_card
from medgemma_tools.cards import limits_path

HERE = Path(__file__).resolve().parent


def convert(theirs, tool):
    """limits.json as it came with the weights -> the limits of the tool; ValueError if they are not of this tool"""
    made, card = theirs['made_from'], tool.card
    ours = dict(weights=Path(card['checkpoint']).name, samples=card['samples'], findings=tool.findings, missed=card['missed'], false_alarm=card['false_alarm'])
    named = dict({k: made.get(k) for k in ours}, weights=PurePosixPath(made['weights']).name)
    if named != ours or sorted(theirs['findings']) != sorted(tool.findings):
        raise ValueError('these limits are not of this card: they are of %s, the card says %s' % (json.dumps(named), json.dumps(ours)))
    return dict(made_from=tool.made_from(), validated=True, cases=theirs['cases'], samples=made['samples'], level=tool.level,
                allowed=dict(missed=made['missed'], false_alarm=made['false_alarm'], delta=None),       # None: the file does not say
                findings={finding: dict(recalibration=one['recalibration'], limits=one['limits']) for finding, one in theirs['findings'].items()})


def main(card=HERE / 'tool.yaml'):
    tool = tool_from_card(card, load_limits=False)
    source = Path(tool.card['checkpoint']).with_name('limits.json')
    with open(source, encoding='utf-8') as f:
        tool.use_limits(convert(json.load(f), tool))
    out = limits_path(tool.card)
    tool.save_limits(out)
    for finding, one in tool.limits['findings'].items():
        print('%s: absent up to %s, present from %s (%s, %d validation cases)' % (finding, *one['limits'][tool.by], tool.by, tool.limits['cases']))
    print('written to %s' % out)


if __name__ == '__main__':
    sys.exit(main())
