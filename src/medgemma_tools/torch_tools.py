"""Torch networks as tools: sampled passes, and ways to make a trained network give a different answer at every pass.

    mc_passes(model, x, samples)       S forward passes -> [S, n, outputs] probabilities
    TorchPredictor(model, ...)         one case in, [S, labels] out: the `predict` of a ClassifierTool
    GaussianWeights(model, std)        every pass draws the weights from N(trained value, std^2): VCL, IVON, Laplace, SWAG's diagonal
    enable_dropout(model)              Monte Carlo dropout: dropout stays on while everything else is in eval mode
    image_preprocess(size)             a plain resize-and-normalise, for when the network has no preprocessing of its own
Networks run on the best device the machine has (devices.py): an NVIDIA card, the GPU of a Mac, or the CPU.
torch is imported when these are used, so the rest of the package runs without it.
"""
import numpy as np

from .devices import autocast_for, pick_device


def activation_of(name):
    import torch
    if name in (None, 'none'):
        return lambda z: z
    if name == 'sigmoid':
        return torch.sigmoid
    if name == 'softmax':
        return lambda z: torch.softmax(z, -1)
    raise ValueError("activation: 'sigmoid' (independent findings), 'softmax' (one class per case) or 'none' (the network returns probabilities), got %r" % (name,))


def mc_passes(model, x, samples=1, autocast=None, activation='sigmoid'):
    """[samples, n, outputs] probabilities of a batch x, one forward pass per sample.

    autocast (a function that opens the context, e.g. lambda: torch.autocast('cuda', dtype=torch.bfloat16)) is opened
    anew for EVERY pass. While an autocast context is open it keeps the 16-bit copies of the weights it has made. A
    network that draws its weights by changing them in place then computes passes 2 to S with the copy of the first
    draw: all passes agree, and the interval comes out far too narrow without any error being raised.
    tests/test_torch.py shows the wrong version."""
    import torch
    act, out = activation_of(activation), []
    with torch.no_grad():
        for _ in range(samples):
            if autocast is None:
                z = model(x)
            else:
                with autocast():
                    z = model(x)
            z = z.float()
            out.append(act(z[:, None] if z.dim() == 1 else z))
    return torch.stack(out).cpu().numpy().astype(np.float64)


def enable_dropout(model):
    """Monte Carlo dropout: the dropout layers of a network in eval mode are switched on again"""
    import torch
    found = [m.train() for m in model.modules() if isinstance(m, torch.nn.modules.dropout._DropoutNd)]
    if not found:
        raise ValueError('mc_dropout: the network has no dropout layer, every pass would give the same answer')
    return model


class GaussianWeights:
    """Makes a trained network Bayesian with a Gaussian over its weights: at every forward pass each weight is drawn
    anew from N(its trained value, std^2), and the trained value is put back after the pass.

        GaussianWeights(model, std)      std: {parameter name: a tensor of the parameter's shape, or a number}

    Parameters that are not named keep their trained value. This is how the posterior of variational continual learning
    with a natural-gradient optimiser (IVON: std = 1 / sqrt(ess * (h + weight decay))), of a diagonal Laplace
    approximation (std = 1 / sqrt(precision)) or of SWAG's diagonal is sampled. The weights are changed IN PLACE during
    a pass, which is the case mc_passes' note on autocast is about. `remove()` takes the sampling off again."""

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
        x = np.asarray(image.convert('RGB').resize((size, size), Image.BILINEAR), dtype=np.float32) / 255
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
    device        'cuda', 'mps', 'cpu'; default: the best this machine has"""

    def __init__(self, model, samples=1, activation='sigmoid', preprocess=None, mc_dropout=False, autocast=None, device=None):
        import torch
        self.torch = torch
        self.models = list(model) if isinstance(model, (list, tuple)) else [model]
        self.device = pick_device(device)
        self.samples, self.activation, self.preprocess = samples, activation, preprocess
        self.autocast = autocast_for(autocast, self.device)
        activation_of(activation)
        for m in self.models:
            m.to(self.device).eval()
            if mc_dropout:
                enable_dropout(m)

    def __call__(self, x):
        x = self.preprocess(x) if self.preprocess else x
        x = (x if isinstance(x, self.torch.Tensor) else self.torch.as_tensor(np.asarray(x))).float()[None].to(self.device)
        return np.concatenate([mc_passes(m, x, self.samples, self.autocast, self.activation)[:, 0] for m in self.models])

    def batch(self, x, size=256):
        """[passes, n, labels] for n cases that are prepared already (a tensor [n, ...]), a few at a time on the tool's
        device: what `calibrate` takes for thousands of validation cases"""
        x = x if isinstance(x, self.torch.Tensor) else self.torch.as_tensor(np.asarray(x))
        parts = [np.concatenate([mc_passes(m, x[i:i + size].float().to(self.device), self.samples, self.autocast, self.activation) for m in self.models])
                 for i in range(0, len(x), size)]
        return np.concatenate(parts, 1)
