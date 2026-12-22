"""Torch networks as tools: every sampled pass must be a pass of its own. Skipped where torch is not installed."""
import threading
import time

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


def test_with_a_seed_every_case_meets_the_same_networks():
    # the logit of a pass is its weight times the input: for the inputs 1 and 2 it doubles in every pass if both were read with the same weights
    ask = lambda x, seed: logit(TorchPredictor(one_weight(), samples=8, device='cpu', seed=seed)(torch.full((1,), x)))[:, 0]  # noqa: E731
    first = ask(1.0, 5)
    assert np.array_equal(first, ask(1.0, 5)) and np.allclose(ask(2.0, 5), 2 * first)                  # read twice, a case gets the same answer twice
    assert len(np.unique(first)) == 8                                                                 # and yet every pass draws weights of its own
    assert not np.allclose(ask(1.0, 6), first) and not np.allclose(ask(1.0, None), ask(1.0, None))      # another seed; no seed: anew every time
    # a batch of cases, as `calibrate` reads them, meets the same networks as one case does
    together = TorchPredictor(one_weight(), samples=8, device='cpu', seed=5).batch(torch.tensor([[1.0], [2.0], [1.0]]), size=2)
    assert np.allclose(logit(together[:, :, 0]), first[:, None] * [1, 2, 1])


def test_with_a_seed_a_case_in_a_batch_gets_the_numbers_it_gets_alone():
    """Limits set on a batch are to hold for the tool as it is used, one case at a time. Dropout and noise are drawn for every
    case of a batch: the second case would meet other draws than it meets alone."""
    class Noise(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(3, 1)

        def forward(self, x):
            return self.linear(x + torch.randn_like(x))
    torch.manual_seed(0)
    x, sizes = torch.randn(20, 3), []
    dropout = lambda: torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.ReLU(), torch.nn.Dropout(0.5), torch.nn.Linear(16, 1))  # noqa: E731
    drawn, apart = torch.nn.Linear(3, 1), [Noise(), Noise()]
    GaussianWeights(drawn, {'weight': 0.5})
    for network, bias in zip(apart, (-20, 20)):                                                   # two that disagree far more than their passes do
        network.linear.bias.data.fill_(bias)
    for network, how, largest in ((dropout(), dict(mc_dropout=True), 1), ([dropout(), dropout()], dict(mc_dropout=True), 1), (Noise(), {}, 8), (apart, dict(activation='none'), 8), (drawn, {}, 20),
                                  (torch.nn.Linear(3, 1), {}, 20)):
        ask = TorchPredictor(network, samples=6, device='cpu', seed=3, **how)
        alone = np.stack([ask(case) for case in x], 1)
        hook, sizes[:] = ask.models[0].register_forward_hook(lambda module, inputs, out: sizes.append(len(inputs[0]))), []
        assert np.allclose(ask.batch(x, size=64), alone, atol=1e-6)
        assert max(sizes) == largest                                                              # dropout is known; else eight are tried, and only where a batch gives the same is all read in one
        hook.remove()
    free = TorchPredictor(dropout(), samples=6, device='cpu', mc_dropout=True)
    free.models[0].register_forward_hook(lambda module, inputs, out: sizes.append(len(inputs[0])))
    sizes[:] = []
    assert free.batch(x).shape == (6, 20, 1) and sizes == [20] * 6                               # no seed: nothing to keep to, so nothing is tried


@pytest.mark.parametrize('how', ['dropout', 'noise of its own'])
def test_clear_cases_in_front_do_not_speak_for_the_others(how):
    """In a table sorted by the diagnosis the first cases can be so clear that no draw moves their probability. The others behind them move."""
    class Read(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dropout = torch.nn.Dropout(0.5)

        def forward(self, x):
            return torch.sigmoid(x[:, :1] + (self.dropout(torch.ones_like(x)).sum(1, keepdim=True) - 4 if how == 'dropout' else torch.randn(len(x), 1)))
    x = torch.cat([torch.full((40, 4), -30.0), torch.zeros(40, 4)])
    ask = TorchPredictor(Read(), samples=6, activation='none', device='cpu', seed=3, mc_dropout=how == 'dropout')
    alone = np.stack([ask(case) for case in x], 1)
    assert alone[:, :40].max() < 1e-9 and alone[:, 40:].std(0).min() > 0.05
    assert np.allclose(ask.batch(x), alone, atol=1e-6)


@pytest.mark.parametrize('how', ['a tool', 'mc_passes'])
def test_two_threads_do_not_read_with_each_others_weights(how):
    """A pass changes the weights in place and puts them back. A thread that came in between would keep the drawn ones as the trained ones."""
    class Slow(torch.nn.Module):
        def forward(self, x):
            time.sleep(0.0005)                                                                   # the other thread gets its turn in the middle of the pass
            return x
    network = torch.nn.Sequential(Slow(), torch.nn.Linear(2, 1, bias=False), Slow())
    GaussianWeights(network, {'1.weight': 1.0})
    trained, tool = network[1].weight.detach().clone(), TorchPredictor(network, samples=3, device='cpu', seed=0)
    ask = tool.look if how == 'a tool' else lambda x: (mc_passes(network, x[None], 3, seed=0), x)
    cases = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    alone, wrong = [ask(x) for x in cases], []

    def read(i):
        for _ in range(25):
            try:
                p, features = ask(cases[i])
                if not (np.array_equal(p, alone[i][0]) and np.array_equal(features, alone[i][1])):
                    wrong.append(i)
            except Exception as error:
                wrong.append(repr(error))
    threads = [threading.Thread(target=read, args=(i,)) for i in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert wrong == [] and torch.equal(network[1].weight, trained)


def test_the_draws_of_a_seed_are_the_ones_of_the_posterior():
    z = logit(mc_passes(one_weight(), torch.ones(1, 1), S, seed=0)[:, 0, 0])
    assert abs(z.mean() - 0.5) < 4 * 0.1 / S ** 0.5 and abs(z.std() - 0.1) < 4 * 0.1 / (2 * S) ** 0.5, (z.mean(), z.std())


def test_a_seed_leaves_the_random_numbers_of_the_program_alone():
    model = one_weight()
    torch.manual_seed(3)
    expected = torch.rand(4)
    torch.manual_seed(3)
    mc_passes(model, torch.ones(1, 1), 3, seed=0)
    assert torch.equal(torch.rand(4), expected)


def test_the_members_of_an_ensemble_draw_weights_of_their_own():
    p = TorchPredictor([one_weight(), one_weight()], samples=4, device='cpu', seed=0)(torch.ones(1))
    assert p.shape == (8, 1) and len(np.unique(p)) == 8


def test_the_features_of_a_case_are_what_the_last_linear_layer_reads():
    def network():
        net = torch.nn.Sequential(torch.nn.Linear(1, 2, bias=False), torch.nn.Linear(2, 1, bias=False))
        with torch.no_grad():
            net[0].weight.copy_(torch.tensor([[3.0], [4.0]]))
            net[1].weight.copy_(torch.tensor([[0.1, 0.1]]))
        return net
    p, features = TorchPredictor(network(), device='cpu').look(torch.ones(1))
    assert np.allclose(features, [3, 4]) and np.allclose(p, [[1 / (1 + np.exp(-0.7))]])
    # with weights that are drawn anew at every pass they are still those of the trained weights, at every reading and on every kind of device, seed or no seed
    drawn = network()
    GaussianWeights(drawn, {'0.weight': 0.5})
    free, fixed = TorchPredictor(drawn, samples=6, device='cpu'), TorchPredictor(drawn, samples=6, device='cpu', seed=7)
    features = free.features(torch.ones(1))
    assert np.allclose(features, [3, 4]) and np.allclose(fixed.look(torch.ones(1))[1], [3, 4]) and np.allclose(free.features(torch.full((1,), 2.0)), [6, 8])
    p = fixed.look(torch.ones(1))[0]
    assert p.shape == (6, 1) and np.array_equal(p, fixed(torch.ones(1))) and len(np.unique(free.look(torch.ones(1))[0])) == 6      # the passes are as without the look
    assert not drawn[0]._forward_pre_hooks and not drawn[1]._forward_pre_hooks    # nothing is left on the network
    assert GaussianWeights.drawing

    class Noise(torch.nn.Module):                                            # a network that draws in a way of its own meets the same random numbers every time
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Linear(2, 1)

        def forward(self, x):
            return self.head(x + torch.randn_like(x))
    noisy = TorchPredictor(Noise(), samples=2, device='cpu')
    assert np.array_equal(noisy.features(torch.ones(2)), noisy.features(torch.ones(2)))


def test_the_features_of_a_tool_with_another_input_and_mixed_precision():
    network = torch.nn.Linear(2, 1)
    with torch.no_grad():
        network.weight.copy_(torch.tensor([[1.0, 0.5]]))
        network.bias.zero_()
    tool = ClassifierTool.from_torch(network, name='read_ecg', description='Reads one ECG.', labels=['AF'], input='ecg', autocast='bf16', device='cpu', version='stage 1')
    at = lambda degrees: torch.tensor([np.cos(np.radians(degrees)), np.sin(np.radians(degrees))])  # noqa: E731
    tool.learn_known([{'ecg': at(d)} for d in range(20)], refused=0.05)      # 16-bit numbers come out of the network, which NumPy does not know
    assert [tool.run({'id': '1', 'ecg': at(d)})[1]['AF'] for d in (9.5, 60)] == [None, 'refer']


def test_the_last_linear_layer_is_the_one_that_runs_last():
    class HeadFirst(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head, self.body, self.for_training_only = torch.nn.Linear(2, 1), torch.nn.Linear(1, 2, bias=False), torch.nn.Linear(2, 7)
            torch.nn.init.ones_(self.body.weight)

        def forward(self, x):
            return self.head(3 * self.body(x))
    assert np.allclose(TorchPredictor(HeadFirst(), device='cpu').features(torch.ones(1)), [3, 3])


def test_the_features_of_a_compiled_network():
    class Compiled(torch.nn.Module):                                         # as torch.compile makes it: the network inside, run without the hooks that came later
        def __init__(self, network):
            super().__init__()
            self._orig_mod = network

        def forward(self, x):
            return torch.nn.functional.linear(x, self._orig_mod.weight, self._orig_mod.bias)
    assert np.allclose(TorchPredictor(Compiled(torch.nn.Linear(2, 1)), device='cpu').features(torch.tensor([3.0, 4.0])), [3, 4])


def test_dropout_leaves_no_feature_out():
    # which ones it leaves out differs between an NVIDIA card, a Mac and a CPU: images shown on one would all look strange on the other
    net = torch.nn.Sequential(torch.nn.Dropout(0.5), torch.nn.Linear(64, 1))
    ask = TorchPredictor(net, samples=9, device='cpu', mc_dropout=True)
    assert np.array_equal(ask.features(torch.ones(64)), np.ones(64)) and net[0].training          # it is on again for the passes ...
    assert len(np.unique(ask.look(torch.ones(64))[0])) > 1
    plain = TorchPredictor(torch.nn.Sequential(torch.nn.Dropout(0.5), torch.nn.Linear(64, 1)), device='cpu')
    plain.features(torch.ones(64))
    assert not plain.models[0][0].training                                                        # ... and stays off where it was off


def test_a_network_without_a_linear_layer_to_look_at_says_so():
    class Unused(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 1)

        def forward(self, x):
            return x
    for network, why in ((torch.nn.Flatten(), 'the network has no linear layer'), (Unused(), 'no linear layer of the network was used')):
        with pytest.raises(ValueError, match=why):
            TorchPredictor(network, activation='none', device='cpu').features(torch.ones(1))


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


def test_two_tools_on_one_network_do_not_switch_each_others_dropout():
    # made the second time without dropout, to compare the two, the network stopped drawing for the first tool too: intervals of no width inside validated limits
    net = torch.nn.Sequential(torch.nn.Dropout(0.5), torch.nn.Linear(1, 1, bias=False))
    torch.nn.init.constant_(net[1].weight, 2.0)
    bayesian, plain = TorchPredictor(net, samples=60, mc_dropout=True, device='cpu'), TorchPredictor(net, samples=4, device='cpu')
    for _ in range(2):                                                               # sigmoid(0) or sigmoid(4) with it, sigmoid(2) without
        assert np.unique(np.round(bayesian(torch.ones(1)), 4)).tolist() == [0.5, 0.982] and np.allclose(plain(torch.ones(1)), 0.8807971)


def test_a_reading_in_the_middle_of_a_training_disturbs_neither():
    net = torch.nn.Sequential(torch.nn.BatchNorm1d(2), torch.nn.Dropout(0.5), torch.nn.Linear(2, 1))
    ask, x = TorchPredictor(net, device='cpu'), torch.ones(2)
    before = ask.look(x)
    net.train()
    net[1].eval()                                                                    # whatever the training has set
    assert all(np.array_equal(a, b) for a, b in zip(before, ask.look(x)))
    assert [m.training for m in net.modules()] == [True, True, False, True] and net[0].num_batches_tracked == 0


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


def test_the_usual_preprocessing_refuses_what_it_would_make_white():
    from PIL import Image
    prepare = image_preprocess(4, mean=(0, 0, 0), std=(1, 1, 1))
    assert np.allclose(prepare(np.full((8, 8), 51, dtype=np.uint8)), 0.2)
    with pytest.raises(ValueError, match='16 bits a pixel'):
        prepare(np.full((8, 8), 13107, dtype=np.uint16))                     # the same fifth, of 65535
    with pytest.raises(ValueError, match='16 bits a pixel'):
        prepare(Image.fromarray(np.full((8, 8), 0.2, dtype=np.float32)))
