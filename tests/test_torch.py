"""Torch networks as tools: every sampled pass must be a pass of its own. Skipped where torch is not installed."""
import numpy as np
import pytest

torch = pytest.importorskip('torch')

from medgemma_tools import ClassifierTool  # noqa: E402
from medgemma_tools.torch_tools import GaussianWeights, TorchPredictor, image_preprocess, mc_passes  # noqa: E402

logit = lambda p: np.log(p / (1 - p))  # noqa: E731
S = 4000


def one_weight():
    """A network of one weight with the posterior N(0.5, 0.1^2). For the input 1 the logit of a pass is the weight itself,
    so over the passes it has mean 0.5 and standard deviation 0.1."""
    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.constant_(model.weight, 0.5)
    GaussianWeights(model, {'weight': 0.1})
    return model.eval()


@pytest.mark.parametrize('autocast', [None, lambda: torch.autocast('cpu', dtype=torch.bfloat16)], ids=['full precision', 'mixed precision'])
def test_every_pass_draws_its_own_weights(autocast):
    torch.manual_seed(0)
    z = logit(mc_passes(one_weight(), torch.ones(1, 1), S, autocast)[:, 0, 0])
    # four standard errors: of the mean 0.1 / sqrt(S), of the standard deviation 0.1 / sqrt(2 S)
    assert abs(z.mean() - 0.5) < 4 * 0.1 / S ** 0.5 and abs(z.std() - 0.1) < 4 * 0.1 / (2 * S) ** 0.5, (z.mean(), z.std())


def test_one_autocast_context_around_all_passes_is_the_mistake():
    # The wrong version, kept here so that the test above is known to test something: with one context around all passes
    # every pass computes with the 16-bit copy of the first draw.
    model = one_weight()
    torch.manual_seed(0)
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        wrong = torch.stack([model(torch.ones(1, 1)) for _ in range(50)])
    assert float(wrong.float().std()) == 0.0, 'the wrong version is no longer wrong: the test above proves nothing'


def test_the_trained_weights_are_put_back_after_every_pass():
    model = torch.nn.Linear(3, 2)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    sampler = GaussianWeights(model, {'weight': 0.3, 'bias': torch.tensor([0.1, 0.2])})
    torch.manual_seed(0)
    passes = mc_passes(model.eval(), torch.ones(4, 3), 50)
    assert passes.shape == (50, 4, 2) and passes.std(0).min() > 0                    # the passes differ
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())      # the network is as it was
    sampler.remove()
    assert mc_passes(model, torch.ones(4, 3), 5).std(0).max() == 0                    # and deterministic again
    with pytest.raises(KeyError, match='no such parameters'):
        GaussianWeights(model, {'wieght': 0.1})


def test_monte_carlo_dropout():
    # dropout of one half before a weight of 2: for the input 1 a pass gives the logit 4 or 0, so sigmoid(4) = 0.9820 or 0.5
    make = lambda: torch.nn.Sequential(torch.nn.Dropout(0.5), torch.nn.Linear(1, 1, bias=False))  # noqa: E731
    net = make()
    torch.nn.init.constant_(net[1].weight, 2.0)
    torch.manual_seed(0)
    p = TorchPredictor(net, samples=200, mc_dropout=True, device='cpu')(torch.ones(1))
    values, counts = np.unique(np.round(p, 4), return_counts=True)
    assert p.shape == (200, 1) and values.tolist() == [0.5, 0.982] and counts.min() > 70
    assert net[0].training and not net[1].training                                    # only the dropout is switched on
    plain = make()
    torch.nn.init.constant_(plain[1].weight, 2.0)
    assert np.allclose(TorchPredictor(plain, device='cpu')(torch.ones(1)), [[0.8807971]])      # without it: sigmoid(2), one pass
    with pytest.raises(ValueError, match='no dropout layer'):
        TorchPredictor(torch.nn.Linear(1, 1), samples=5, mc_dropout=True, device='cpu')


def test_an_ensemble_gives_one_pass_per_member():
    members = [torch.nn.Linear(1, 1, bias=False) for _ in range(3)]
    for m, w in zip(members, (0.0, 1.0, 2.0)):
        torch.nn.init.constant_(m.weight, w)
    p = TorchPredictor(members, device='cpu')(torch.ones(1))
    assert np.allclose(p[:, 0], [0.5, 0.7310586, 0.8807971])


def test_activations():
    net = torch.nn.Linear(1, 3)
    with torch.no_grad():
        net.weight.zero_()
        net.bias.copy_(torch.tensor([0.0, np.log(2.0), np.log(3.0)]))
    assert np.allclose(TorchPredictor(net, activation='softmax', device='cpu')(torch.zeros(1)), [[1 / 6, 2 / 6, 3 / 6]])
    assert np.allclose(TorchPredictor(net, activation='sigmoid', device='cpu')(torch.zeros(1)), [[1 / 2, 2 / 3, 3 / 4]])
    assert np.allclose(TorchPredictor(net, activation='none', device='cpu')(torch.zeros(1)), [[0.0, np.log(2.0), np.log(3.0)]])
    with pytest.raises(ValueError, match='activation'):
        TorchPredictor(net, activation='tanh', device='cpu')


def test_a_network_with_one_output_per_case_without_its_own_dimension():
    class Flat(torch.nn.Module):
        def forward(self, x):
            return x.sum(1)                              # [n], not [n, 1]
    assert mc_passes(Flat(), torch.zeros(5, 2), 3).shape == (3, 5, 1)


def test_image_preprocess():
    # a white image: every channel is (1 - mean) / std
    x = image_preprocess(size=8)(np.full((20, 30, 3), 255, np.uint8))
    assert x.shape == (3, 8, 8) and x.dtype == torch.float32
    assert torch.allclose(x[:, 0, 0], torch.tensor([(1 - 0.485) / 0.229, (1 - 0.456) / 0.224, (1 - 0.406) / 0.225]), atol=1e-5)
    grey = image_preprocess(size=4, mean=(0, 0, 0), std=(1, 1, 1))(np.full((4, 4), 51, np.uint8))        # one channel becomes three
    assert grey.shape == (3, 4, 4) and torch.allclose(grey, torch.full((3, 4, 4), 0.2))


def test_a_torch_network_as_a_tool_from_end_to_end():
    net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 4 * 4, 2))
    with torch.no_grad():
        net[1].weight.zero_()
        net[1].bias.copy_(torch.tensor([2.0, -2.0]))
    tool = ClassifierTool.from_torch(net, 'classify_chest', 'Reads one chest radiograph.', ['Effusion', 'No Finding'], exclude=['No Finding'],
                                     preprocess=image_preprocess(size=4), device='cpu')
    answer, verdicts = tool.run({'id': '1', 'image': np.zeros((9, 9, 3), np.uint8)})
    assert answer['findings'] == [{'finding': 'Effusion', 'probability': 0.881, 'entropy_bits': 0.527}] and verdicts == {'Effusion': None}
