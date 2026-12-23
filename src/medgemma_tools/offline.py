"""A tool as a web app that runs on the phone itself: the network and its validated rule, with no network and no server.

    medgemma-tools offline card.yaml --cases validation.csv --out app        makes the folder `app`
    medgemma-tools offline --out app --serve                                 shows it on this machine, to try it and to hand it to a phone

    export(tool, cases, out, how)        the same from code, for a tool made with ClassifierTool.from_torch

What the phone does. It opens the page once over https and keeps every file of it (add it to the Home Screen: it then
opens like an app). From then on it needs no network: it reads the image, prepares it, runs the network for every pass,
and applies the rule. The image never leaves the phone. No language model takes part: the validated rule alone decides.
A case goes out as reported only when every finding is inside its limits; every other case is referred to a doctor.

What is moved, and how it is kept the same as here:
    the network        written as ONNX, one file per member of an ensemble, the activation included. The phone runs it
                       with onnxruntime-web (taken from the npm registry at export, with a checksum).
    its randomness     Dropout that is left on becomes a random mask in the file itself, and weights that are drawn anew
                       at every pass (torch_tools.GaussianWeights, or a posterior that keeps a precision next to every
                       weight) become mean + s.d. x noise in the file. Plainly converted, both would be frozen: every
                       pass would agree, and the interval would be far too narrow without any error. So after the
                       conversion the passes of the file are compared with the passes of the network on the first
                       validation cases, and an export that does not match is refused.
    the preprocessing  cannot be moved as Python. It is declared in the card instead (`offline:` below) and done by one
                       exactly written-out procedure, here in numpy (`prepare`) and on the phone in JavaScript. The
                       export refuses a declaration that does not give what the tool's own preprocessing gives.
    the limits         are set anew, on the validation cases run through exactly what the phone runs (the declared
                       preprocessing and the ONNX file). Limits belong to one version of a network, and this is one.
    the phone itself   checks at its first start that it computes what the export computed: made-up images through the
                       whole chain, and the rule and the result card on fixed numbers. A phone that differs reads nothing.

In the card:
    offline:
      size: 224                  the side the network takes, or [height, width]
      colour: rgb                rgb or grey
      mean: [0.485, 0.456, 0.406]        the image is scaled to 0..1, resized, then (x - mean) / std
      std: [0.229, 0.224, 0.225]
      title: Retina              what the app is called on the Home Screen (default: the tool's modality)
The resize is the antialiased bilinear one (a triangle filter over the pixels an output pixel covers) in floating point:
torchvision's Resize(antialias=True) on a float image, and PIL's BILINEAR up to its rounding to whole grey levels.

What the phone cannot be given: an image that is not 8-bit (the browser reads PNG and JPEG and what the phone's camera
makes), a crop or a segmentation done before the network, and anything else the Python preprocessing does. A JPEG is
decoded by the phone's own decoder, whose pixels can differ from this machine's by a grey level or two.

The folder holds the weights. Whoever can open its address can copy them: host it where only you can reach it.
Research software. Not a medical device, and not for use in the care of patients.
"""
import base64
import contextlib
import copy
import hashlib
import io
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

from . import display
from .agent import Agent, as_image

WEB = Path(__file__).resolve().parent / 'web'
PAGES = ('index.html', 'app.js', 'core.js')
# onnxruntime-web (MIT), the build that runs on WebAssembly alone. The checksum is of the registry's archive.
RUNTIME = dict(version='1.31.1', url='https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.31.1.tgz',
               sha512='e46787f9b590f87c4cd74cfb7ab1a5b16aabcabc0c6d2be6ff5b6422c2934f8f20d1f235f555d5542e37e6de2ded5b0f75241e4bb366b99'
                      '3d7ad0ef793cd9447',
               files=('ort.wasm.min.js', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm'))
PASSES = 200                    # passes of the network and of its file that are compared, where the passes differ
PART = 32 << 20                 # a network's file goes to the phone in parts of this many bytes: a browser does not keep one file of hundreds of megabytes
WHY = {'report': 'inside the validated limits; the rule alone decided, no language model read the case', 'refer': 'outside the validated limits'}


# ---------------------------------------------------------------------- the image, as the phone prepares it
def check_how(how):
    """the declared preprocessing, in full: {'size': [height, width], 'colour', 'mean', 'std'}, the last two per channel"""
    how = dict(how or {})
    unknown = sorted(set(how) - {'size', 'colour', 'mean', 'std', 'title'})
    if unknown or 'size' not in how:
        raise ValueError('offline: the side the network takes (size), and optionally colour (rgb or grey), mean, std and title; got %s' % (sorted(how),))
    size = [how['size']] * 2 if isinstance(how['size'], int) else list(how['size'])
    colour = how.get('colour', 'rgb')
    if len(size) != 2 or not all(isinstance(n, int) and 0 < n <= 4096 for n in size) or colour not in ('rgb', 'grey'):
        raise ValueError('offline: size is one side or [height, width] in pixels, colour is rgb or grey; got %r and %r' % (how['size'], colour))
    channels, out = 3 if colour == 'rgb' else 1, dict(size=size, colour=colour)
    for key, default in (('mean', 0.0), ('std', 1.0)):
        value = how.get(key, default)
        value = [float(v) for v in (value if isinstance(value, (list, tuple)) else [value] * channels)]
        if len(value) != channels or not np.isfinite(value).all() or (key == 'std' and min(value) <= 0):
            raise ValueError('offline: %s is one number, or one per channel (%d for %s); a std is above 0; got %r' % (key, channels, colour, how.get(key)))
        out[key] = value
    return out


def pixels(image):
    """[height, width, 3] 8-bit RGB, as a browser hands an image over: turned as its EXIF says, transparent parts on white"""
    from PIL import Image
    image = as_image(image)
    if image.mode not in ('1', 'L', 'LA', 'P', 'PA', 'RGB', 'RGBA', 'RGBX'):
        raise ValueError('a %s image: the phone reads 8-bit grey and colour images only, so nothing else can be validated for it' % image.mode)
    if 'A' in image.mode or 'transparency' in image.info:
        image = Image.alpha_composite(Image.new('RGBA', image.size, (255, 255, 255, 255)), image.convert('RGBA'))
    return np.asarray(image.convert('RGB'))


def weights(n_in, n_out):
    """[n_out, n_in]: how much of every input pixel goes into every output pixel along one side. A triangle around the
    centre of the output pixel, as wide as the pixels it covers (so nothing is skipped when an image is made smaller)."""
    scale = n_in / n_out
    support, w = max(scale, 1.0), np.zeros((n_out, n_in))
    for i in range(n_out):
        centre = scale * (i + 0.5)
        lo, hi = max(int(centre - support + 0.5), 0), min(int(centre + support + 0.5), n_in)
        k = np.maximum(0.0, 1 - np.abs((np.arange(lo, hi) - centre + 0.5) / support))
        w[i, lo:hi] = k / k.sum()
    return w


def prepare(image, how):
    """one image -> float32 [channels, height, width], exactly as web/core.js does it on the phone (how: check_how's)"""
    x = pixels(image).astype(np.uint32)
    if how['colour'] == 'grey':                              # the whole-number weights of ITU-R 601, as PIL's convert('L')
        x = ((x[..., 0] * 19595 + x[..., 1] * 38470 + x[..., 2] * 7471 + 32768) >> 16)[..., None]
    x = x.astype(np.float64) / 255
    x = (x.transpose(0, 2, 1) @ weights(x.shape[1], how['size'][1]).T).transpose(0, 2, 1)         # along the rows first
    x = np.tensordot(weights(x.shape[0], how['size'][0]), x, 1)
    return ((x - np.asarray(how['mean'])) / np.asarray(how['std'])).transpose(2, 0, 1).astype(np.float32)


# ---------------------------------------------------------------------- the network, as a file
def one_pass(model, activation, std):
    """a module: the input of one case in a batch of one -> [1, labels] probabilities of ONE pass, its random draws included"""
    import torch
    from .torch_tools import activation_of

    class Mask(torch.nn.Module):
        """dropout that is left on, written out: the exported Dropout layer is switched off by the runtime that reads it"""

        def __init__(self, p, whole):
            super().__init__()
            self.p, self.whole = p, whole

        def forward(self, x):
            like = x[(slice(None), slice(None)) + (slice(0, 1),) * (x.dim() - 2)] if self.whole else x          # whole channels go, or single values
            return x * (torch.rand_like(like) >= self.p).to(x.dtype) / (1 - self.p)

    class Pass(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model, self.names, self.act = model, list(std), activation_of(activation)
            for i, name in enumerate(self.names):
                self.register_buffer('std_%d' % i, std[name])

        def forward(self, x):
            if self.names:                                   # every weight drawn anew: its trained value + s.d. x noise
                named = dict(self.model.named_parameters())
                drawn = {name: named[name] + torch.randn_like(named[name]) * getattr(self, 'std_%d' % i) for i, name in enumerate(self.names)}
                z = torch.func.functional_call(self.model, drawn, (x,))
            else:
                z = self.model(x)
            z = z.float()
            return self.act(z[:, None] if z.dim() == 1 else z)

    return Pass, Mask


@contextlib.contextmanager
def movable(model, activation):
    """The network for the time of its export: the hooks that draw its weights are taken off and their spread handed to
    the exported module, and dropout that is on is a written-out mask. Everything is put back afterwards.
    Gives (the module to export, whether its passes differ by any of the two)."""
    import torch
    dropout = torch.nn.modules.dropout
    names, std, hooks, layers = {id(p): k for k, p in model.named_parameters()}, {}, [], []
    try:
        for table in (model._forward_pre_hooks, model._forward_hooks):
            for key, hook in list(table.items()):
                entries = getattr(getattr(hook, '__self__', None), 'entries', None)
                if entries is None:
                    continue                                 # another kind of hook: it is exported as part of the network, and the comparison of the passes judges it
                hooks.append((table, key, table.pop(key)))
                for entry in (entries() if callable(entries) else entries):                 # (weight, s.d.), or (weight, h, precision)
                    p, spread = entry[0], entry[1] if len(entry) == 2 else entry[-1].rsqrt()
                    if float(spread.max()) > 0:
                        std[names[id(p)]] = spread.detach().to(p.dtype).expand_as(p).clone()
        Pass, Mask = one_pass(model, activation, std)
        for parent in model.modules():
            for name, layer in list(parent.named_children()):
                if isinstance(layer, dropout._DropoutNd) and layer.training:
                    if isinstance(layer, (dropout.AlphaDropout, dropout.FeatureAlphaDropout)):
                        raise ValueError('offline: %s cannot be moved to the phone' % type(layer).__name__)
                    layers.append((parent, name, layer))
                    setattr(parent, name, Mask(layer.p, not isinstance(layer, dropout.Dropout)))
        yield Pass().eval(), bool(std or layers)
    finally:
        for parent, name, layer in layers:
            setattr(parent, name, layer)
        for table, key, hook in hooks:
            table[key] = hook


def write_network(model, activation, x, path):
    """one network as an ONNX file that takes x [1, ...] and gives the probabilities of one pass [1, labels].
    Returns whether randomness was moved with it (dropout that is on, weights that are drawn)."""
    import logging
    import warnings

    import torch
    with movable(model, activation) as (module, random), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loud = logging.root.manager.disable
        logging.disable(logging.WARNING)                     # the exporter reports every operator it has no torchvision for
        try:
            torch.onnx.export(module.to(x.device), (x,), str(path), dynamo=True, external_data=False, input_names=['x'], output_names=['p'], verbose=False)
        finally:
            logging.disable(loud)
    return random


def checksum(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def in_parts(path):
    """A network's file as the phone fetches it: {'file', 'sha256' and 'bytes' of the whole, 'parts': the names of its
    pieces in order}. A file of more than one part is cut up and removed; the phone joins the parts and checks the whole."""
    whole = dict(file=path.name, sha256=checksum(path), bytes=path.stat().st_size, parts=[path.name])
    if whole['bytes'] > PART:
        whole['parts'] = []
        with open(path, 'rb') as f:
            for block in iter(lambda: f.read(PART), b''):
                whole['parts'].append('%s.part%03d' % (path.name, len(whole['parts'])))
                with open(path.parent / whole['parts'][-1], 'wb') as part:
                    part.write(block)
        path.unlink()
    return whole


class Runner:
    """What the phone runs, run here: the files of the networks, `samples` passes each. As the `predict` of a tool it
    takes an image and prepares it as the phone does. On an NVIDIA card where onnxruntime-gpu is installed (thousands of
    validation cases through a large network take hours on a CPU), else on the CPU."""

    def __init__(self, files, samples, how):
        import onnxruntime
        providers = [p for p in ('CUDAExecutionProvider', 'CPUExecutionProvider') if p in onnxruntime.get_available_providers()]
        self.sessions = [onnxruntime.InferenceSession(str(f), providers=providers) for f in files]
        self.samples, self.how = samples, how

    def one(self, member, x, passes):
        """[passes, labels] of one network's file for a prepared case x [channels, height, width]"""
        return np.concatenate([self.sessions[member].run(None, {'x': x[None]})[0] for _ in range(passes)]).astype(np.float64)

    def passes(self, x):
        return np.concatenate([self.one(i, x, self.samples) for i in range(len(self.sessions))])

    def __call__(self, image):
        return self.passes(prepare(image, self.how))


def same_passes(model, activation, runner, member, x, random=None, passes=PASSES, device=None):
    """Refuses a file whose passes are not those of the network it was made from, on one prepared case x. A network that
    gives one answer must give the file's; one that answers differently at every pass must have the file's mean and spread.
    random: whether the network is known to draw (write_network says); None: two passes tell, which a network that drops
    few units can pass by chance, so say it where it is known."""
    import torch
    from .torch_tools import mc_passes
    at = torch.from_numpy(x)[None].to(device or 'cpu')
    here, there = mc_passes(model, at, 2, None, activation)[:, 0], runner.one(member, x, 2)
    if not random and np.array_equal(here[0], here[1]):
        if np.abs(there - here).max() > 1e-3:
            raise ValueError('offline: the exported network answers %s where the network answers %s: it is not the same function' % (there[0].round(4), here[0].round(4)))
        return dict(passes=1, difference=float(np.abs(there - here).max()), told=True)
    here, there = mc_passes(model, at, passes, None, activation)[:, 0], runner.one(member, x, passes)
    mean, sd = (here.mean(0), there.mean(0)), (here.std(0), there.std(0))
    allowed = 5 * np.sqrt((sd[0] ** 2 + sd[1] ** 2) / passes) + 1e-3
    narrow, wide = (sd[1] < 0.7 * sd[0] - 1e-4).any(), (sd[1] > sd[0] / 0.7 + 1e-4).any()
    if (np.abs(mean[0] - mean[1]) > allowed).any() or narrow or wide:
        raise ValueError('offline: over %d passes the network answers %s with spread %s, its exported file %s with spread %s. The randomness of '
                         'the network was not moved with it%s.' % (passes, mean[0].round(4), sd[0].round(4), mean[1].round(4), sd[1].round(4),
                                                                   ': the passes of the file agree with each other, so every interval would be too narrow' if narrow else ''))
    return dict(passes=passes, difference=float(np.abs(mean[0] - mean[1]).max()), told=bool(sd[0].max() > 1e-3))     # told: there was a spread to compare


# ---------------------------------------------------------------------- the rule alone
def rule_result(tool, case_id, samples):
    """The result of one case from the probabilities of its passes [S, labels], decided by the validated rule alone:
    reported when every finding is inside its limits, referred otherwise. What web/core.js computes on the phone."""
    if not tool.validated:
        raise ValueError('%s has no validated limits: without a model to disagree with, nothing but the limits stands behind a report' % tool.name)
    answer, verdicts = tool.run({'id': case_id, 'samples': {tool.name: samples}})
    action = 'refer' if 'refer' in verdicts.values() else 'report'
    present = sorted(f for f, v in verdicts.items() if v == 'present') if action == 'report' else []
    return dict(case_id=case_id, action=action, findings_present=present, findings_absent=sorted(set(verdicts) - set(present)) if action == 'report' else [],
                why=WHY[action], validated=True, model=None, findings=Agent(None, [tool]).summary({tool.name: answer}, verdicts), verdicts=verdicts)


# ---------------------------------------------------------------------- what the phone checks itself against
def check_image(seed, height, width):
    """a made-up image (ramps, waves and noise, darker or brighter by the seed): no patient's image goes into the app"""
    from PIL import Image
    yy, xx = np.mgrid[0:height, 0:width]
    smooth = np.stack([255 * xx / (width - 1), 255 * yy / (height - 1), 127.5 + 127.5 * np.sin(xx / 7.0) * np.cos(yy / 5.0)], 2)
    smooth = smooth * (1.0, 1.0, 0.45, 0.45)[seed % 4] + (0, 0, 0, 140)[seed % 4]
    return Image.fromarray(np.clip(smooth + np.random.RandomState(seed).normal(0, 12, smooth.shape), 0, 255).astype(np.uint8))


def vectors(tool, runner, how):
    """{'chain': made-up images with what their preparation and the passes of the network must give,
        'rule': probabilities of passes with the result and the card they must give}"""
    chain, rule, rng = [], [], np.random.RandomState(0)
    larger, smaller = (61, 97), (2 * how['size'][0] + 9, max(2 * how['size'][1] - 31, 8))                        # one to be made larger, one smaller
    for seed, (height, width) in enumerate((larger, smaller, larger, smaller)):
        image, buffer = check_image(seed, height, width), io.BytesIO()
        image.save(buffer, 'PNG')
        x = prepare(image, how)
        at = np.linspace(0, x.size - 1, 24).astype(int)
        first = runner.passes(x)
        p = np.stack([first] + [runner.passes(x) for _ in range(max(1, PASSES // len(first)) - 1)])          # [repeats, S, labels]
        flat = p.reshape(-1, p.shape[2])
        mode = min(np.unique(flat[:, j], return_counts=True)[1].max() / len(flat) for j in range(flat.shape[1]))
        chain.append(dict(png=base64.b64encode(buffer.getvalue()).decode('ascii'), sum=float(x.astype(np.float64).sum()), at=at.tolist(),
                          values=x.ravel()[at].astype(float).tolist(), mean=flat.mean(0).tolist(), sd=flat.std(0).tolist(), passes=len(flat), mode=float(mode)))
        rule.append(first)
    keep = sorted(np.argsort([one['mode'] for one in chain], kind='stable')[:2].tolist())                     # the two on which the passes differ most: they tell a frozen network best
    chain, rule = [chain[i] for i in keep], [rule[i] for i in keep]
    passes, labels = rule[0].shape
    for centre in (0.002, 0.03, 0.2, 0.5, 0.8, 0.97, 0.998):                        # and made-up passes across the whole scale, so that every verdict comes up
        rule.append(np.clip(centre + rng.normal(0, 0.02 * min(centre, 1 - centre) * 4, (passes, labels)), 0, 1))
    rule = [dict(samples=s.tolist(), result=rule_result(tool, 'check %d' % i, s)) for i, s in enumerate(rule)]
    for one in rule:
        one['card'] = display.result_card(one['result'])
    return dict(chain=chain, rule=rule)


# ---------------------------------------------------------------------- the folder
def fetch_runtime(folder, source=None):
    """the three files of onnxruntime-web into folder/ort, from the registry's archive or a copy of it (source: a path)"""
    if source:
        with open(source, 'rb') as f:
            data = f.read()
    else:
        with urllib.request.urlopen(RUNTIME['url'], timeout=120) as answer:
            data = answer.read()
    if hashlib.sha512(data).hexdigest() != RUNTIME['sha512']:
        raise ValueError('offline: %s is not onnxruntime-web %s as the registry published it (another checksum)' % (source or RUNTIME['url'], RUNTIME['version']))
    (folder / 'ort').mkdir(exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as archive:
        for name in RUNTIME['files']:
            with open(folder / 'ort' / name, 'wb') as f:
                f.write(archive.extractfile('package/dist/' + name).read())


def icon(side):
    """the app's picture on the Home Screen: the dot on its scale, as on the result card"""
    from PIL import Image, ImageDraw
    image = Image.new('RGB', (side, side), '#007aff')
    draw, u = ImageDraw.Draw(image), side / 16
    draw.rounded_rectangle([3 * u, 7.25 * u, 13 * u, 8.75 * u], radius=0.75 * u, fill='#7fbcff')
    draw.ellipse([8 * u, 5.5 * u, 13 * u, 10.5 * u], fill='#ffffff')
    return image


def export(tool, cases, out, how, title=None, runtime=None, missed=0.05, false_alarm=0.05, delta=0.05, probes=3, say=print):
    """Makes the folder `out`: the app of one tool.

    tool      a ClassifierTool on torch networks (ClassifierTool.from_torch, or a card whose loader returns networks)
    cases     validation cases, as for `calibrate`: {'image', 'y': {label: 1 | 0 | None}, optionally 'person'}; any
              number of them may come one at a time. The limits of the app are set on them.
    how       the declared preprocessing (the card's `offline:`)
    runtime   a copy of the archive of onnxruntime-web, where this machine cannot fetch it
    Returns what was made: {'version', 'cases', 'limits', 'megabytes'}."""
    import torch
    from .torch_tools import enable_dropout
    predict = tool.predict
    if not (hasattr(predict, 'models') and hasattr(predict, 'samples')):
        raise ValueError('offline: %s is a tool on a function. The phone runs the network itself, so the tool must be made from torch networks.' % tool.name)
    title, how = title or (how or {}).get('title') or tool.modality[:1].upper() + tool.modality[1:], check_how(how)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob('model_*.onnx*'):
        old.unlink()
    shape = (1, 3 if how['colour'] == 'rgb' else 1, how['size'][0], how['size'][1])
    files = [out / ('model_%d.onnx' % i) for i in range(len(predict.models))]
    for model in predict.models:                             # as this tool reads with it: another one on the same network may have switched its dropout
        model.eval()
        if predict.mc_dropout:
            enable_dropout(model)
    random = [write_network(model, predict.activation, torch.zeros(shape, device=predict.device), path) for model, path in zip(predict.models, files)]
    say('%s: %d network%s written, %.1f MB' % (tool.name, len(files), '' if len(files) == 1 else 's', sum(f.stat().st_size for f in files) / 1e6))
    runner = Runner(files, predict.samples, how)

    p, y, people, checked, told = [], [], [], 0, not any(random)
    for case in cases:
        if 'y' not in case or 'image' not in case:
            raise ValueError('offline: every validation case needs its image and the answer for every label (%s)' % ', '.join(tool.labels))
        x = prepare(case['image'], how)
        # the first cases also tell whether the phone would be given what the network was validated on; and further ones, as long
        # as the passes of the network hardly differed on those (an output near 0 or 1), so that their spread could not be compared
        if checked < probes or (not told and checked < 10 * probes):
            if checked < probes and predict.preprocess is not None:
                own = np.asarray(predict.preprocess(case['image']), dtype=np.float32)
                if own.shape != x.shape or np.abs(own - x).max() > 1e-3:
                    raise ValueError("offline: the card's `offline:` does not describe the tool's preprocessing: for case %s the tool gives %s values (mean %.4f), "
                                     'the declaration %s (mean %.4f)%s. The phone can only do what is declared.' % (
                                         case.get('id'), 'x'.join(map(str, own.shape)), own.mean(), 'x'.join(map(str, x.shape)), x.mean(),
                                         '' if own.shape != x.shape else ', and they differ by up to %.4f' % np.abs(own - x).max()))
            told = max([told] + [same_passes(model, predict.activation, runner, member, x, random[member], device=predict.device)['told']
                                 for member, model in enumerate(predict.models)])
            checked += 1
        p.append(runner.passes(x))
        y.append([np.nan if case['y'][label] is None else case['y'][label] for label in tool.labels])
        people.append(case.get('person'))
    if not p:
        raise ValueError('offline: no validation cases')
    say('%d validation cases through what the phone runs; on the first %d its passes are those of the network%s' % (
        len(p), checked, '' if told else ', which hardly differ there: their spread could not be compared'))

    twin = copy.copy(tool)                                   # the same tool on what the phone runs: its limits are its own
    twin.predict, twin.limits, twin.known = runner, None, None                   # the phone cannot tell which images the tool knows
    twin.version = dict(offline=hashlib.sha256(json.dumps([[checksum(f) for f in files], how, predict.samples], sort_keys=True).encode()).hexdigest()[:16])
    limits = twin.calibrate(np.stack(p, 1), np.array(y), people, missed, false_alarm, delta)

    for name in PAGES:
        shutil.copyfile(WEB / name, out / name)
    fetch_runtime(out, runtime)
    for side in (180, 512):
        icon(side).save(out / ('icon-%d.png' % side))
    with open(out / 'manifest.webmanifest', 'w', encoding='utf-8') as f:
        json.dump(dict(name=title, short_name=title[:12], start_url='./', scope='./', display='standalone', background_color='#ffffff', theme_color='#ffffff',
                       icons=[dict(src='icon-%d.png' % side, sizes='%dx%d' % (side, side), type='image/png') for side in (180, 512)]), f, indent=1)
    config = dict(title=title, runtime=RUNTIME['version'], samples=predict.samples, level=twin.level, by=twin.by, input=how, limits=limits,
                  tool=dict(name=tool.name, description=tool.description, modality=tool.modality, labels=tool.labels, findings=twin.findings, index=twin.index),
                  why=WHY, card=dict(style=display.STYLE, icons=display.ICONS, words={str(k): v for k, v in display.WORDS.items()}), vectors=vectors(twin, runner, how))
    config['models'] = [in_parts(f) for f in files]              # last: everything that runs the files here has run
    kept = sorted(list(PAGES) + ['manifest.webmanifest', 'icon-180.png', 'icon-512.png'] + ['ort/' + name for name in RUNTIME['files']]
                  + [part for model in config['models'] for part in model['parts']])
    config['version'] = hashlib.sha256(json.dumps([config, [checksum(out / name) for name in kept]], sort_keys=True).encode()).hexdigest()[:12]
    config['files'] = ['./', 'config.json'] + kept
    with open(out / 'config.json', 'w', encoding='utf-8') as f:
        json.dump(config, f)
    with open(WEB / 'sw.js', encoding='utf-8') as f:
        worker = f.read()
    with open(out / 'sw.js', 'w', encoding='utf-8') as f:
        f.write(worker.replace('__VERSION__', config['version']))
    megabytes = sum((out / name).stat().st_size for name in kept + ['config.json', 'sw.js']) / 1e6
    say('%s: version %s, %.1f MB' % (out, config['version'], megabytes))
    return dict(version=config['version'], cases=limits['cases'], limits=limits, megabytes=megabytes, tool=twin)


# ---------------------------------------------------------------------- showing the folder
def server(folder, host='127.0.0.1', port=8000):
    """an HTTP server of the folder, with the file types a browser insists on"""
    import functools
    import http.server

    from .phone import Server

    class Handler(http.server.SimpleHTTPRequestHandler):
        extensions_map = dict(http.server.SimpleHTTPRequestHandler.extensions_map, **{
            '.wasm': 'application/wasm', '.mjs': 'text/javascript', '.js': 'text/javascript', '.webmanifest': 'application/manifest+json',
            '.onnx': 'application/octet-stream', '.json': 'application/json'})

        def end_headers(self):
            self.send_header('Cache-Control', 'no-cache')        # the app keeps its own copy; a new export must be seen at once
            super().end_headers()

        def log_message(self, *args):
            pass

    if not (Path(folder) / 'config.json').is_file():
        raise ValueError('%s holds no app: make it first (medgemma-tools offline card.yaml --cases validation.csv --out %s)' % (folder, folder))
    return Server((host, port), functools.partial(Handler, directory=str(folder)))


def serve(folder, host='127.0.0.1', port=8000):
    httpd = server(folder, host, port)
    print('The app is at http://localhost:%d/ on this machine: open it here to try it.' % httpd.server_address[1])
    print('A phone keeps an app only from an https address. A tunnel gives this one such an address for as long as it runs:')
    print('    cloudflared tunnel --url http://localhost:%d' % httpd.server_address[1])
    print('Open the address it prints in Safari on the phone, add the page to the Home Screen, open it from there once and wait for')
    print('"Kept on this device". After that the phone needs neither the tunnel nor this machine. Whoever has the address can copy')
    print('the weights while the tunnel runs. Stop with Ctrl-C.')
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
