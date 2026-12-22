"""A tool described in a file (YAML or JSON) instead of in code.

    name: classify_chest_radiograph                # the function name the model calls
    description: Reads one frontal chest radiograph and returns the probability of each finding, with its uncertainty.
    modality: chest radiograph                     # what a case is, in words
    labels: [Atelectasis, Cardiomegaly, Effusion, No Finding]     # one per output of the network, in its order
    exclude: [No Finding]                          # labels that are no findings (or `report:` the only ones to report)
    loader: my_package.models:load                 # module:function that returns the network
    checkpoint: ${MY_WEIGHTS}/stage3.pt            # handed to the loader; ${NAME} is read from the environment
    loader_args: {architecture: resnet50}          # further arguments of the loader
    samples: 30                                    # passes per case: 1 = deterministic
    seed: 0                                        # the passes draw the same weights for every case: read twice, a case gets the same numbers (left out: they draw anew)
    activation: sigmoid                            # sigmoid | softmax | none
    preprocess: my_package.models:preprocess       # module:function, image -> tensor of one case (optional)
    limits: chest.limits.json                      # where `medgemma-tools calibrate` writes them (default: next to the card)
    missed: 0.05                                   # the allowed errors, used by `calibrate`
    false_alarm: 0.05
    known: chest.known.npz                         # where `medgemma-tools known` writes what the network makes of the images the tool knows, not the images (default: next to the card)
    refused: 0.01                                  # of the usual images, the share that may go to a doctor as unlike the known ones
    variance: true                                 # the model is also told the variance of the passes
    signs: {drusen: small dull yellow spots}       # for a report: what the model itself looks for in the image, each with its look (report.py)
    questions: ['Where is the optic disc?']        # and what it describes first
    mild: [drusen]                                 # signs that may be there although every finding is absent

The loader is called as loader(checkpoint, **loader_args) (without the checkpoint if the card names none) and returns
    a torch network, or a list of them (an ensemble)                -> torch_tools.TorchPredictor does the passes
    a function: the case's input -> probabilities                   -> used as it is (no torch needed)
    a dict {'model': either of the two, 'preprocess': ..., 'autocast': ..., 'activation': ...}    to set those from code
Further keys: input (the field of the case the tool reads, default image), mc_dropout, autocast (bf16 | fp16), device,
by, trained_on, version, python_path (folders to import the loader from), notes (free text), offline (the preprocessing
as the phone can do it, for `medgemma-tools offline`: offline.py).

Paths are taken from the card's folder unless they start at the root; write them with / on every system. The version
of the network is, unless the card names one, the checksum of the checkpoint file: limits made from other weights are
refused.

A card names Python code that is imported and run. Load cards only from people you trust.
"""
import hashlib
import importlib
import json
import os
import re
import sys
import warnings
from pathlib import Path

from .tool import ClassifierTool

KEYS = {'name', 'description', 'modality', 'labels', 'exclude', 'report', 'input', 'loader', 'checkpoint', 'loader_args', 'samples', 'activation',
        'preprocess', 'mc_dropout', 'autocast', 'device', 'limits', 'by', 'trained_on', 'version', 'missed', 'false_alarm', 'python_path', 'notes', 'offline', 'seed',
        'known', 'refused', 'variance', 'signs', 'questions', 'mild'}
REQUIRED = ('name', 'description', 'labels', 'loader')


def expand(value, path):
    """${NAME} from the environment, in every text of the card; a name that is not set is an error, not an empty text"""
    if isinstance(value, dict):
        return {k: expand(v, path) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v, path) for v in value]
    if not isinstance(value, str):
        return value

    def lookup(m):
        if m.group(1) not in os.environ:
            raise KeyError('%s needs the environment variable %s: set it to the place it stands for' % (path, m.group(1)))
        return os.environ[m.group(1)]
    return re.sub(r'\$\{(\w+)\}', lookup, value)


def load_card(path):
    """the card as a dict, environment variables filled in; 'folder' and 'file' say where it came from"""
    path = Path(path).absolute()
    with open(path, encoding='utf-8') as f:
        if path.suffix.lower() == '.json':
            card = json.load(f)
        else:
            import yaml
            card = yaml.safe_load(f)
    if not isinstance(card, dict):
        raise ValueError('%s: a card is a list of key: value lines' % path)
    unknown, missing = sorted(set(card) - KEYS), [k for k in REQUIRED if not card.get(k)]
    if unknown or missing:
        raise ValueError('%s: %s' % (path, '; '.join(filter(None, [unknown and 'unknown keys: ' + ', '.join(unknown), missing and 'missing: ' + ', '.join(missing)]))))
    card = expand(card, path)
    card['folder'], card['file'] = str(path.parent), str(path)
    return card


def within(card, path):
    """a path of the card as it stands on this system: from the card's folder unless it starts at the root"""
    path = Path(path)
    return str(path if path.is_absolute() else Path(card['folder']) / path)


def resolve(name, card):
    """'module:function' -> the function; the card's folder and its python_path are searched first"""
    for folder in [within(card, p) for p in card.get('python_path') or []] + [card['folder']]:
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    module, _, function = name.partition(':')
    if not function:
        raise ValueError('%s: write module:function, got %r' % (card['file'], name))
    return getattr(importlib.import_module(module), function)


def checksum(path):
    """sha256 of a file, the first 16 digits"""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()[:16]


def limits_path(card):
    return within(card, card['limits']) if card.get('limits') else str(Path(card['file']).with_suffix('')) + '.limits.json'


def known_path(card):
    return within(card, card['known']) if card.get('known') else str(Path(card['file']).with_suffix('')) + '.known.npz'


def tool_from_card(card, load_limits=True, **options):
    """The tool of a card (a path, or a card from load_card). options: arguments of ClassifierTool that override the
    card, e.g. show_limits=False. Limits and known images found at the card's places are loaded (load_limits=False: not,
    as when they are about to be made again); `tool.card` keeps the card."""
    card = load_card(card) if not isinstance(card, dict) else card
    checkpoint = within(card, card['checkpoint']) if card.get('checkpoint') else None
    loaded = resolve(card['loader'], card)(*([checkpoint] if checkpoint else []), **(card.get('loader_args') or {}))
    loaded = loaded if isinstance(loaded, dict) else {'model': loaded}
    unknown = sorted(set(loaded) - {'model', 'preprocess', 'autocast', 'activation'})
    if unknown or 'model' not in loaded:
        raise ValueError("%s: the loader returns a network, a function, or a dict with 'model' and any of 'preprocess', 'autocast', 'activation'" % card['file'])
    preprocess = loaded.get('preprocess') or (resolve(card['preprocess'], card) if card.get('preprocess') else None)
    model, samples = loaded['model'], int(card.get('samples', 1))
    networks = model if isinstance(model, (list, tuple)) else [model]
    if all(hasattr(m, 'parameters') and hasattr(m, 'forward') for m in networks):
        from .torch_tools import TorchPredictor
        predict = TorchPredictor(model, samples, loaded.get('activation', card.get('activation', 'sigmoid')), preprocess, bool(card.get('mc_dropout')),
                                 loaded.get('autocast', card.get('autocast')), card.get('device'), card.get('seed'))
    elif callable(model):
        if card.get('seed') is not None:
            raise ValueError('%s: seed is for a torch network; a function draws its random numbers itself' % card['file'])
        predict = model if preprocess is None else (lambda x: model(preprocess(x)))
    else:
        raise ValueError('%s: the loader returned neither a network nor a function' % card['file'])
    version = card.get('version') or (dict(checkpoint=checksum(checkpoint), samples=samples) if checkpoint and Path(checkpoint).is_file() else None)
    how = dict(exclude=card.get('exclude') or (), report=card.get('report'), modality=card.get('modality', 'image'), input=card.get('input', 'image'),
               by=card.get('by'), trained_on=card.get('trained_on'), version=version, variance=card.get('variance', False), signs=card.get('signs'),
               questions=card.get('questions') or (), mild=card.get('mild') or ())
    tool = ClassifierTool(predict, card['name'], card['description'], card['labels'], **dict(how, **options))
    tool.card = card
    if load_limits and Path(limits_path(card)).exists():
        limits = tool.load_limits(limits_path(card))
        allowed = {k: card[k] for k in ('missed', 'false_alarm') if k in card}
        if limits.get('validated') and any(limits['allowed'][k] != v for k, v in allowed.items()):
            raise ValueError('%s: the limits in %s were set for other allowed errors than the card names: calibrate again' % (card['file'], limits_path(card)))
    if load_limits and Path(known_path(card)).exists():
        known = tool.load_known(known_path(card))
        if card.get('refused', known.refused) != known.refused:
            raise ValueError('%s: the known images in %s were taken for another share of refused cases (%g) than the card names (%g): run `medgemma-tools known` again'
                             % (card['file'], known_path(card), known.refused, card['refused']))
    elif load_limits and card.get('known'):
        warnings.warn('%s: the known images it names are not there (%s). Until `medgemma-tools known` has made them, an image of another kind is answered '
                      'like any other.' % (card['file'], known_path(card)), stacklevel=2)
    return tool
