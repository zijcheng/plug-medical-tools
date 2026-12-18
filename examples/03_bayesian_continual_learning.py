"""A Bayesian continual-learning classifier as a tool, and why its limits must be set again after every stage.

    python examples/03_bayesian_continual_learning.py          (needs torch; CPU, a few seconds)

A network is trained on hospital A, then on hospital B, where the finding shows in other features. After each stage it
keeps a Gaussian over its weights: a diagonal Laplace approximation, and stage 2 is pulled towards the weights of
stage 1 by their precision (the regularisation form of Bayesian continual learning). A network trained with variational
continual learning plugs in the same way: GaussianWeights takes the posterior's standard deviation per weight, wherever
it comes from. Every pass of the tool then draws new weights, and the spread of the passes is the tool's interval.

Limits belong to one version of the weights. The tool of stage 2 refuses the limits of stage 1; they are set again on
validation cases of both hospitals.
"""
import copy
import os
import tempfile

import numpy as np
import torch

from medgemma_tools import Agent, ClassifierTool, MockLLM
from medgemma_tools.evaluate import measure
from medgemma_tools.torch_tools import GaussianWeights, mc_passes

torch.set_num_threads(1)                    # a tiny network: more threads only get in each other's way
torch.manual_seed(0)
rng = np.random.default_rng(0)
DIRECTION = {'A': np.linspace(1, 0, 20), 'B': np.linspace(0, 1, 20)}               # the finding shows in other features at B
PASSES = 30


def make_cases(site, n):
    y = rng.random(n) < 0.4
    x = rng.standard_normal((n, 20)) + np.outer(y * rng.uniform(0.3, 1.5, n), DIRECTION[site])
    return torch.from_numpy(x.astype(np.float32)), y


def train(network, x, y, prior=None):
    """one stage; prior = (weights, their precision) after the stage before"""
    optimiser, target = torch.optim.Adam(network.parameters(), lr=0.01), torch.from_numpy(y).float()
    for step in range(400):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(network(x)[:, 0], target)
        if prior:
            loss = loss + sum((h * (p - mean) ** 2).sum() for p, mean, h in zip(network.parameters(), *prior)) / (2 * len(x))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()


def posterior(network, x, y, before=None):
    """diagonal Laplace: precision = what was known before (at the start: 1) + the squared gradient of every case of this stage"""
    precision = [torch.ones_like(p) if before is None else h.clone() for p, h in zip(network.parameters(), before or network.parameters())]
    target = torch.from_numpy(y).float()
    for i in range(len(x)):
        network.zero_grad()
        torch.nn.functional.binary_cross_entropy_with_logits(network(x[i:i + 1])[:, 0], target[i:i + 1]).backward()
        for h, p in zip(precision, network.parameters()):
            h += p.grad ** 2
    return [p.detach().clone() for p in network.parameters()], precision


def tool_of(network, precision, stage):
    """the network as a Bayesian tool: every pass draws its weights from N(trained weight, 1 / precision)"""
    sampled = copy.deepcopy(network).eval()
    GaussianWeights(sampled, {name: h.rsqrt() for (name, _), h in zip(sampled.named_parameters(), precision)})
    tool = ClassifierTool.from_torch(sampled, 'classify_lesion', 'Reads one scan and returns the probability of a lesion, with its uncertainty.',
                                     ['lesion'], samples=PASSES, modality='scan', device='cpu', trained_on=['A', 'B'][:stage], version='stage %d' % stage)
    return tool, lambda x: mc_passes(sampled, x, PASSES)                            # the tool, and its passes for many cases in one batch


def rule_alone(tool, passes, site):
    x, y = make_cases(site, 4000)
    m = measure(tool.verdicts(passes(x))['lesion'], y, np.arange(len(y)))
    return 'hospital %s: %4.1f %% reported without a doctor, missed %4.1f %%, false alarms %4.1f %%' % (site, 100 * m['automatic'], 100 * m['missed'], 100 * m['false_alarm'])


network = torch.nn.Sequential(torch.nn.Linear(20, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
limits_file = os.path.join(tempfile.mkdtemp(), 'limits.json')

# ---- stage 1: hospital A
x_a, y_a = make_cases('A', 2000)
train(network, x_a, y_a)
weights, precision = posterior(network, x_a, y_a)
stage1, passes = tool_of(network, precision, 1)
validation, y_validation = make_cases('A', 3000)
stage1.calibrate(passes(validation), y_validation, missed=0.05, false_alarm=0.05)
stage1.save_limits(limits_file)
print('after stage 1 (trained on A), limits set on validation cases of A:', stage1.limits['findings']['lesion']['limits']['interval'])
print('  ' + rule_alone(stage1, passes, 'A'))
print('  ' + rule_alone(stage1, passes, 'B') + '   <- a hospital it has not seen: nothing was promised here')

# ---- stage 2: hospital B, pulled towards the weights of stage 1
x_b, y_b = make_cases('B', 2000)
train(network, x_b, y_b, prior=(weights, precision))
weights, precision = posterior(network, x_b, y_b, before=precision)
stage2, passes = tool_of(network, precision, 2)
try:
    stage2.load_limits(limits_file)
except ValueError as refused:
    print('\nafter stage 2 (trained on A, then B) the limits of stage 1 are refused:\n  "%s"' % refused)
v_a, yv_a = make_cases('A', 1500)
v_b, yv_b = make_cases('B', 1500)
stage2.calibrate(passes(torch.cat([v_a, v_b])), np.concatenate([yv_a, yv_b]), missed=0.05, false_alarm=0.05)
print('limits set again, on validation cases of A and B:', stage2.limits['findings']['lesion']['limits']['interval'])
print('  ' + rule_alone(stage2, passes, 'A'))
print('  ' + rule_alone(stage2, passes, 'B'))

# ---- one case through the agent
case, _ = make_cases('B', 1)
result = Agent(MockLLM(), [stage2], see_image=False).run(case[0], site='B')       # the made-up "scan" is a row of features: no picture to show a model
told = result['tool_answers']['classify_lesion']
print('\none case of hospital B:', {k: told['findings'][0][k] for k in ('probability', 'interval_95', 'model_uncertainty_bits', 'verdict_of_the_validated_rule')})
print('from a hospital the network was trained on: %s -> %s (%s)' % (told['case_from_a_site_the_network_was_trained_on'], result['action'], result['why']))
