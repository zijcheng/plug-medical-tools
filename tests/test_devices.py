"""The same code on an NVIDIA card, on a Mac and on a machine without a GPU: which device, which number format, which
mixed precision. No such machine is needed here: what torch reports about the machine is replaced, and the choice is
checked. Skipped where torch is not installed."""
import sys
import types
import warnings

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from medgemma_tools import devices as D  # noqa: E402
from medgemma_tools.torch_tools import GaussianWeights, TorchPredictor  # noqa: E402


def machine(monkeypatch, cuda=False, mps=False, bf16=True):
    """a machine as torch would describe it"""
    monkeypatch.delenv(D.ENVIRONMENT, raising=False)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: cuda)
    monkeypatch.setattr(D, 'mps_available', lambda: mps)
    monkeypatch.setattr(torch.cuda, 'is_bf16_supported', lambda *a, **k: bf16, raising=False)


# ------------------------------------------------------------------ the device
@pytest.mark.parametrize('cuda, mps, expected', [(True, True, 'cuda'), (True, False, 'cuda'), (False, True, 'mps'), (False, False, 'cpu')])
def test_the_best_device_the_machine_has(monkeypatch, cuda, mps, expected):
    machine(monkeypatch, cuda, mps)
    assert D.pick_device() == torch.device(expected)
    assert D.pick_device('cpu') == torch.device('cpu') and D.pick_device(torch.device('cpu')) == torch.device('cpu')     # asked for: that one


def test_the_environment_chooses_where_the_code_names_no_device(monkeypatch):
    machine(monkeypatch, cuda=True)
    monkeypatch.setenv(D.ENVIRONMENT, 'cpu')
    assert D.pick_device() == torch.device('cpu')
    assert D.pick_device('cuda:1') == torch.device('cuda', 1)                    # the code's own word comes first
    monkeypatch.setenv(D.ENVIRONMENT, 'auto')
    assert D.pick_device() == torch.device('cuda')


def test_what_torch_itself_says_about_a_mac(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: True)
    assert D.mps_available() is True
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: False)
    assert D.mps_available() is False
    monkeypatch.delattr(torch.backends, 'mps')                                   # a torch from before Macs had a GPU backend
    assert D.mps_available() is False


# ------------------------------------------------------------------ the number format of a language model
def test_the_number_format_per_device(monkeypatch):
    machine(monkeypatch, cuda=True)
    assert D.pick_dtype('cuda') is torch.bfloat16
    machine(monkeypatch, cuda=True, bf16=False)                                  # an old card
    with pytest.warns(UserWarning, match='float16'):
        assert D.pick_dtype('cuda') is torch.float16
    assert D.pick_dtype('cpu') is torch.float32
    monkeypatch.setattr(D, 'computes_in', lambda dtype, device: True)            # a Mac that computes in bfloat16
    assert D.pick_dtype('mps') is torch.bfloat16
    monkeypatch.setattr(D, 'computes_in', lambda dtype, device: False)           # one that does not: float32, never float16
    with pytest.warns(UserWarning, match='float32'):
        assert D.pick_dtype('mps') is torch.float32


def test_a_number_format_is_tried_not_assumed():
    assert D.computes_in(torch.float32, 'cpu') is True
    if not torch.cuda.is_available():
        assert D.computes_in(torch.float32, 'cuda') is False                     # no such device here: no error, the answer is no


# ------------------------------------------------------------------ mixed precision
class Autocast:
    """stands in for torch.autocast: writes down every context that is made; like torch, it warns (and does not raise)
    where the device has no mixed precision"""
    made = []

    def __init__(self, device_type, dtype):
        Autocast.made.append((device_type, dtype))
        if device_type == 'mps':
            warnings.warn('In MPS autocast, but the target dtype is not supported. Disabling autocast.')
        if device_type == 'cpu' and dtype is torch.float16:
            raise RuntimeError('unsupported')

    def __enter__(self):
        return self

    def __exit__(self, *error):
        return False


def test_mixed_precision_where_the_device_has_it_full_precision_where_not(monkeypatch):
    own = lambda: None  # noqa: E731
    assert D.autocast_for(None, 'cuda') is None and D.autocast_for(own, 'mps') is own       # nothing asked, or a context of one's own
    with pytest.raises(ValueError, match='autocast'):
        D.autocast_for('half', 'cuda')
    monkeypatch.setattr(torch, 'autocast', Autocast)
    Autocast.made = []
    context = D.autocast_for('bf16', 'cuda')
    assert Autocast.made == [('cuda', torch.bfloat16)]                           # tried once ...
    context(), context()
    assert Autocast.made == [('cuda', torch.bfloat16)] * 3                       # ... and made anew at every call: once per sampled pass
    D.autocast_for('fp16', torch.device('cuda', 1))()
    assert Autocast.made[-1] == ('cuda', torch.float16)
    with pytest.warns(UserWarning, match='full precision'):                      # torch warns and switches it off: we run in full precision
        assert D.autocast_for('bf16', 'mps') is None
    with pytest.warns(UserWarning, match='full precision'):                      # torch raises: the same
        assert D.autocast_for('fp16', 'cpu') is None


def test_a_tool_takes_the_device_and_precision_of_the_machine(monkeypatch):
    net = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.constant_(net.weight, 2.0)
    monkeypatch.setenv(D.ENVIRONMENT, 'cpu')
    tool = TorchPredictor(net)                                                    # no device named: the environment's
    assert tool.device == torch.device('cpu') and np.allclose(tool(torch.ones(1)), [[0.8807971]])       # sigmoid(2)
    monkeypatch.setattr(torch, 'autocast', Autocast)
    with pytest.warns(UserWarning, match='full precision'):                      # 'fp16' on a CPU: not there, so none; the answer is the same
        tool = TorchPredictor(net, autocast='fp16', device='cpu')
    assert tool.autocast is None and np.allclose(tool(torch.ones(1)), [[0.8807971]])


def test_sampled_passes_stay_passes_of_their_own_with_mixed_precision_by_name():
    # A network of one weight with the posterior N(0.5, 0.1^2): for the input 1 the logit of a pass is the weight. With 'bf16' asked for
    # by name on a CPU, the context is opened anew for every pass (or, where this CPU has none, not at all): either way the passes differ
    # as the posterior says. One context around all passes would give a standard deviation of 0.
    S = 4000
    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.constant_(model.weight, 0.5)
    GaussianWeights(model, {'weight': 0.1})
    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        z = TorchPredictor(model, samples=S, activation='none', autocast='bf16', device='cpu')(torch.ones(1))[:, 0]
    assert abs(z.mean() - 0.5) < 4 * 0.1 / S ** 0.5 + 0.005 and abs(z.std() - 0.1) < 4 * 0.1 / (2 * S) ** 0.5 + 0.005, (z.mean(), z.std())


def test_batches_for_calibration_give_what_single_cases_give():
    net = torch.nn.Linear(3, 2)
    tool = TorchPredictor(net, device='cpu')
    x = torch.arange(21, dtype=torch.float32).reshape(7, 3) / 10
    together = tool.batch(x, size=3)                                             # 7 cases in batches of 3, 3 and 1
    assert together.shape == (1, 7, 2) and np.allclose(together[:, 4], tool(x[4]), atol=1e-6)
    pair = TorchPredictor([net, net], samples=2, device='cpu').batch(x.numpy())  # an ensemble of 2, 2 passes each, from an array
    assert pair.shape == (4, 7, 2) and np.allclose(pair, together, atol=1e-6)


# ------------------------------------------------------------------ MedGemma on the machine there is
class FakeModel:
    def __init__(self):
        self.moved, self.evaluating = None, False

    def to(self, device):
        self.moved = device
        return self

    def eval(self):
        self.evaluating = True
        return self


@pytest.fixture
def loaded(monkeypatch):
    """transformers replaced by a stand-in that writes down how the model is loaded"""
    seen = {}

    def model(name, **how):
        seen.clear()
        seen.update(how, name=name, model=FakeModel())
        return seen['model']
    fake = types.ModuleType('transformers')
    fake.AutoModelForMultimodalLM = types.SimpleNamespace(from_pretrained=model)
    fake.AutoProcessor = types.SimpleNamespace(from_pretrained=lambda name, **how: 'processor of ' + name)
    monkeypatch.setitem(sys.modules, 'transformers', fake)
    return seen


def test_medgemma_is_loaded_for_the_machine_there_is(monkeypatch, loaded):
    from medgemma_tools import MedGemma
    machine(monkeypatch, cuda=True)                                              # an NVIDIA card: bfloat16, spread over the cards
    llm = MedGemma()
    assert (loaded['name'], loaded['dtype'], loaded['device_map'], loaded['use_kernels']) == ('google/medgemma-2-E4B-it', torch.bfloat16, 'auto', False)
    assert loaded['model'].moved is None and loaded['model'].evaluating and (llm.device, llm.dtype) == (torch.device('cuda'), torch.bfloat16)

    machine(monkeypatch, mps=True)                                               # a Mac: no device map; loaded, then moved to its GPU
    monkeypatch.setattr(D, 'computes_in', lambda dtype, device: True)
    llm = MedGemma()
    assert 'device_map' not in loaded and loaded['dtype'] is torch.bfloat16 and loaded['model'].moved == torch.device('mps') and loaded['model'].evaluating

    machine(monkeypatch)                                                         # no GPU: float32 on the CPU
    llm = MedGemma(local_files_only=True)
    assert 'device_map' not in loaded and loaded['dtype'] is torch.float32 and loaded['model'].moved == torch.device('cpu') and loaded['local_files_only'] is True

    llm = MedGemma(device='cuda:1', dtype=torch.float16)                         # asked for: one card and a format
    assert 'device_map' not in loaded and loaded['dtype'] is torch.float16 and loaded['model'].moved == torch.device('cuda', 1)
    assert llm.dtype is torch.float16

    machine(monkeypatch, cuda=True)
    monkeypatch.setenv(D.ENVIRONMENT, 'cpu')                                     # the environment's word against the card that is there
    llm = MedGemma()
    assert loaded['model'].moved == torch.device('cpu') and loaded['dtype'] is torch.float32

    loaded.clear()
    llm = MedGemma(weights=False)                                                # the processor alone: nothing is loaded
    assert loaded == {} and llm.model is None and llm.processor == 'processor of google/medgemma-2-E4B-it'
