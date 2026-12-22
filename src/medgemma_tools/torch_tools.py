"""Torch networks as tools: sampled passes, and ways to make a trained network give a different answer at every pass.

    mc_passes(model, x, samples)       S forward passes -> [S, n, outputs] probabilities
    TorchPredictor(model, ...)         one case in, [S, labels] out: the `predict` of a ClassifierTool
    GaussianWeights(model, std)        every pass draws the weights from N(trained value, std^2): VCL, IVON, Laplace, SWAG's diagonal
    enable_dropout(model)              Monte Carlo dropout for mc_passes: dropout stays on while everything else is in eval mode (for a tool: mc_dropout=True)
    image_preprocess(size)             a plain resize-and-normalise, for when the network has no preprocessing of its own
Networks run on the best device the machine has (devices.py): an NVIDIA card, the GPU of a Mac, or the CPU.
torch is imported when these are used, so the rest of the package runs without it.
"""
import contextlib
import threading

import numpy as np

from .agent import eight_bits
from .devices import autocast_for, pick_device

# Held while a network is at work. What a pass changes for its time is shared: the weights of the network, the hooks on it, the random
# numbers of the program. A second thread in the middle of it would take drawn weights for the trained ones and keep them.
AT_WORK = threading.RLock()


def activation_of(name):
    import torch
    if name in (None, 'none'):
        return lambda z: z
    if name == 'sigmoid':
        return torch.sigmoid
    if name == 'softmax':
        return lambda z: torch.softmax(z, -1)
    raise ValueError("activation: 'sigmoid' (independent findings), 'softmax' (one class per case) or 'none' (the network returns probabilities), got %r" % (name,))


@contextlib.contextmanager
def random_numbers_put_back():
    """what is drawn in here leaves the random numbers of the rest of the program as they were (the words of a language model that samples, say)"""
    import torch
    kinds = [(torch.get_rng_state, torch.set_rng_state)]
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        kinds.append((torch.cuda.get_rng_state_all, torch.cuda.set_rng_state_all))
    if torch.backends.mps.is_available():
        kinds.append((torch.mps.get_rng_state, torch.mps.set_rng_state))
    held = [get() for get, _ in kinds]
    try:
        yield
    finally:
        for (_, put), state in zip(kinds, held):
            put(state)


def mc_passes(model, x, samples=1, autocast=None, activation='sigmoid', seed=None):
    """[samples, n, outputs] probabilities of a batch x, one forward pass per sample.

    seed   None: every pass draws anew. A number: pass s draws the random numbers that belong to seed + s, whatever the
           case. Weights drawn at every pass (GaussianWeights) are then the same `samples` networks for every case, and a
           case read twice gets the same answer twice (on one kind of device: another one draws other numbers).

    autocast (a function that opens the context, e.g. lambda: torch.autocast('cuda', dtype=torch.bfloat16)) is opened
    anew for EVERY pass. While an autocast context is open it keeps the 16-bit copies of the weights it has made. A
    network that draws its weights by changing them in place then computes passes 2 to S with the copy of the first
    draw: all passes agree, and the interval comes out far too narrow without any error being raised.
    tests/test_torch.py shows the wrong version."""
    import torch
    act, out = activation_of(activation), []
    with AT_WORK, torch.no_grad(), contextlib.nullcontext() if seed is None else random_numbers_put_back():
        for s in range(samples):
            if seed is not None:
                torch.manual_seed(seed + s)
            if autocast is None:
                z = model(x)
            else:
                with autocast():
                    z = model(x)
            z = z.float()
            out.append(act(z[:, None] if z.dim() == 1 else z))
    return torch.stack(out).cpu().numpy().astype(np.float64)


def enable_dropout(model):
    """Monte Carlo dropout: the dropout layers of a network in eval mode are switched on again. For `mc_passes`: a TorchPredictor, and
    so a tool, sets the mode of its network at every reading, and is told with mc_dropout=True"""
    import torch
    found = [m.train() for m in model.modules() if isinstance(m, torch.nn.modules.dropout._DropoutNd)]
    if not found:
        raise ValueError('mc_dropout: the network has no dropout layer, every pass would give the same answer')
    return model


@contextlib.contextmanager
def reading(network, mc_dropout=False):
    """The network as it reads cases: in eval mode, with its dropout on only where that is wanted. Afterwards it is in the mode it was found
    in: a second tool may share it and want the other one, or its training goes on."""
    found = [(m, m.training) for m in network.modules()]
    try:
        network.eval()
        if mc_dropout:
            enable_dropout(network)
        yield
    finally:
        for m, training in found:
            m.training = training


class GaussianWeights:
    """Makes a trained network Bayesian with a Gaussian over its weights: at every forward pass each weight is drawn
    anew from N(its trained value, std^2), and the trained value is put back after the pass.

        GaussianWeights(model, std)      std: {parameter name: a tensor of the parameter's shape, or a number}

    Parameters that are not named keep their trained value. This is how the posterior of variational continual learning
    with a natural-gradient optimiser (IVON: std = 1 / sqrt(ess * (h + weight decay))), of a diagonal Laplace
    approximation (std = 1 / sqrt(precision)) or of SWAG's diagonal is sampled. The weights are changed IN PLACE during
    a pass, which is the case mc_passes' note on autocast is about. `remove()` takes the sampling off again."""
    drawing = True                                               # False while read_last asks what the trained weights make of a case

    def __init__(self, model, std):
        import torch
        self.torch, named = torch, dict(model.named_parameters())
        unknown = sorted(set(std) - set(named))
        if unknown:
            raise KeyError('no such parameters: %s' % ', '.join(unknown))
        self.entries = [(named[k], torch.as_tensor(v, dtype=named[k].dtype).expand_as(named[k]).clone()) for k, v in std.items()]
        self.held = None
        self.hooks = [model.register_forward_pre_hook(self._draw), model.register_forward_hook(self._restore)]

    def _draw(self, module, args):
        self._restore()
        if not self.drawing:
            return
        with self.torch.no_grad():
            self.held = []
            for p, std in self.entries:
                self.held.append((p, p.detach().clone()))
                p.add_(self.torch.randn_like(p) * std.to(p.device))

    def _restore(self, *unused):
        if self.held is not None:
            with self.torch.no_grad():
                for p, mean in self.held:
                    p.copy_(mean)
            self.held = None

    def remove(self):
        self._restore()
        for hook in self.hooks:
            hook.remove()


def image_preprocess(size=224, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    """A function: image (PIL, or an array PIL can read) -> float tensor [3, size, size], scaled to 0..1, then
    (x - mean) / std. A convenience for trying things out. A trained network must be given EXACTLY the preprocessing of
    its training (the same resize, the same order of steps); if it has its own function, pass that as `preprocess`."""
    def preprocess(image):
        import torch
        from PIL import Image
        image = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))
        x = np.asarray(eight_bits(image).convert('RGB').resize((size, size), Image.BILINEAR), dtype=np.float32) / 255
        return torch.from_numpy((x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)).permute(2, 0, 1).contiguous()
    return preprocess


class TorchPredictor:
    """A torch network as the `predict` of a tool: the input of one case in, [passes, labels] probabilities out.

    model         the network, or a list of networks (an ensemble: every member is one more pass)
    samples       passes per network: 1 for a deterministic network; more for one that answers differently at every
                  pass (GaussianWeights, mc_dropout=True, or a network that samples by itself)
    activation    'sigmoid' (independent findings), 'softmax' (one class per case), 'none' (the network returns probabilities)
    preprocess    function: the case's input (the image) -> tensor of ONE case, without the batch dimension.
                  Without it the input must be such a tensor (or array) already.
    mc_dropout    True: Monte Carlo dropout
    autocast      mixed precision: 'bf16', 'fp16', or a function that opens the context (opened anew for every pass).
                  Where the device has none in that format, the network runs in full precision.
    device        'cuda', 'mps', 'cpu'; default: the best this machine has
    seed          a number: the passes draw the same random numbers for every case, so a case read twice gets the same
                  answer twice. None: they draw anew, and a case near a limit can come out differently the next time
    One case is read at a time: threads that share a predictor, or two of them, wait for each other."""

    def __init__(self, model, samples=1, activation='sigmoid', preprocess=None, mc_dropout=False, autocast=None, device=None, seed=None):
        import torch
        self.torch = torch
        self.models = list(model) if isinstance(model, (list, tuple)) else [model]
        self.device = pick_device(device)
        self.samples, self.activation, self.preprocess, self.mc_dropout, self.seed = samples, activation, preprocess, mc_dropout, seed
        self.autocast = autocast_for(autocast, self.device)
        activation_of(activation)
        for m in self.models:
            m.to(self.device).eval()
            if mc_dropout:
                enable_dropout(m)

    def prepared(self, x):
        """the input of one case as a batch of one on the network's device"""
        x = self.preprocess(x) if self.preprocess else x
        return (x if isinstance(x, self.torch.Tensor) else self.torch.as_tensor(np.asarray(x))).float()[None].to(self.device)

    def passes(self, x, activation=None):
        """[passes, n, labels] of a batch on the device; every member of an ensemble draws random numbers of its own"""
        out = []
        for i, m in enumerate(self.models):
            with AT_WORK, reading(m, self.mc_dropout):
                out.append(mc_passes(m, x, self.samples, self.autocast, activation or self.activation, None if self.seed is None else self.seed + i * self.samples))
        return np.concatenate(out)

    def read_last(self, x):
        """[d] features of a batch of one: what the last linear layer to run reads (in an ensemble, that of the first member).
        They are what the trained weights make of the case: nothing is drawn and no feature is dropped, so they are the same at every
        reading and on every kind of device. Only a network that draws in a way of its own gets the random numbers of one seed."""
        network, seen = getattr(self.models[0], '_orig_mod', self.models[0]), []             # a compiled network takes no notice of a hook that comes after its first run
        layers = [m for m in network.modules() if isinstance(m, self.torch.nn.Linear)]
        if not layers:
            raise ValueError('the network has no linear layer: nothing to tell by whether a case is of the kind it knows')

        def note(layer, inputs):
            seen[:] = inputs[:1]                                 # the one that ran last stays, wherever the network defines it
        with AT_WORK, reading(network):
            hooks = [m.register_forward_pre_hook(note) for m in layers]
            try:
                GaussianWeights.drawing = False
                mc_passes(network, x, 1, self.autocast, 'none', seed=0)
            finally:
                GaussianWeights.drawing = True
                for hook in hooks:
                    hook.remove()
        if not seen:
            raise ValueError('no linear layer of the network was used: nothing to tell by whether a case is of the kind it knows')
        return seen[0].float().flatten().cpu().numpy()

    def __call__(self, x):
        return self.passes(self.prepared(x))[:, 0]

    def features(self, x):
        """the features of one case, by which known.py tells whether it is of the kind the tool knows"""
        return self.read_last(self.prepared(x))

    def look(self, x):
        """(the probabilities, as __call__ gives them; the features)"""
        x = self.prepared(x)
        return self.passes(x)[:, 0], self.read_last(x)

    def alike(self, x):
        """Do cases read together get the numbers each of them gets alone? With a seed they do where the network draws once per
        pass (GaussianWeights). Where it draws for every case (dropout), the second one meets other draws than the first,
        and alone it would meet those of the first. Of a network that draws in a way of its own, these cases tell."""
        if self.mc_dropout:
            return False
        x = x.float().to(self.device)
        together, alone = self.passes(x, 'none'), np.concatenate([self.passes(x[i:i + 1], 'none') for i in range(len(x))], 1)
        spread = together.reshape(len(self.models), self.samples, *together.shape[1:]).std(1).mean()
        return np.abs(together - alone).mean() <= max(1e-3, 0.1 * spread)                         # other draws differ as two passes of a network do, rounding hardly

    def batch(self, x, size=256):
        """[passes, n, labels] for n cases that are prepared already (a tensor [n, ...]), a few at a time on the tool's
        device: what `calibrate` takes for thousands of validation cases. With a seed every case gets the numbers it gets
        alone, so that limits set on them hold for the tool as it is used: a network that needs it is given one case at a time."""
        x = x if isinstance(x, self.torch.Tensor) else self.torch.as_tensor(np.asarray(x))
        size = size if self.seed is None or self.alike(x[::max(1, len(x) // 8)][:8]) else 1            # eight from the whole set: the first may all be clear cases
        return np.concatenate([self.passes(x[i:i + size].float().to(self.device)) for i in range(0, len(x), size)], 1)
