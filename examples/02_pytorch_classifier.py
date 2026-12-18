"""A PyTorch network as a tool: deterministic, and Bayesian by Monte Carlo dropout. CPU, a few seconds.

    python examples/02_pytorch_classifier.py          (needs torch)

Trains a small network on made-up images (a faint bright spot = the finding), wraps the SAME weights twice, sets both
tools' limits on validation cases, and compares on test cases: how much may each report without a doctor at the same
allowed error? Then the Bayesian tool goes through the agent, once with an obedient stand-in model and once with a
reckless one.
"""
import copy

import numpy as np
import torch

from medgemma_tools import Agent, ClassifierTool, MockLLM
from medgemma_tools.evaluate import measure
from medgemma_tools.torch_tools import mc_passes

torch.set_num_threads(1)                    # a tiny network: more threads only get in each other's way
torch.manual_seed(0)
rng = np.random.default_rng(0)


def make_cases(n):
    """16 x 16 images of noise; half of them carry a spot whose strength varies, so some are easy and some are not"""
    y = rng.random(n) < 0.5
    x = rng.standard_normal((n, 1, 16, 16)).astype(np.float32)
    x[y, :, 6:10, 6:10] += rng.uniform(0.2, 1.6, (int(y.sum()), 1, 1, 1)).astype(np.float32)
    return torch.from_numpy(x), y


network = torch.nn.Sequential(torch.nn.Conv2d(1, 8, 5), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                              torch.nn.Dropout(0.3), torch.nn.Linear(8, 1))
x, y = make_cases(4000)
optimiser = torch.optim.Adam(network.parameters(), lr=0.01)
for step in range(300):
    batch = rng.integers(0, len(x), 128)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(network(x[batch])[:, 0], torch.from_numpy(y[batch]).float())
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()

# The same weights, wrapped twice. `labels` names the network's outputs; the tool takes the case's image as it comes (here: a tensor).
# mc_dropout switches the dropout layers of the network it is given on, so the Bayesian tool gets a copy of its own.
how = dict(name='find_spot', description='Reads one image and returns the probability of a spot.', labels=['spot'], device='cpu')
deterministic = ClassifierTool.from_torch(network, **how)
bayesian = ClassifierTool.from_torch(copy.deepcopy(network), samples=30, mc_dropout=True, **how)

validation, y_validation = make_cases(3000)
test, y_test = make_cases(3000)
for name, tool, samples in (('deterministic', deterministic, 1), ('MC dropout, 30 passes', bayesian, 30)):
    # thousands of cases: run the network on them in one batch (mc_passes), and hand the probabilities to the tool
    passes = lambda images: mc_passes(tool.predict.models[0], images, samples)  # noqa: E731     [passes, cases, labels]
    limits = tool.calibrate(passes(validation), y_validation, missed=0.05, false_alarm=0.05)
    p_test = passes(test)
    m = measure(tool.verdicts(p_test)['spot'], y_test, np.arange(len(y_test)))                # the rule alone on the test cases
    print('%-22s limits by %-11s %s   reported without a doctor %4.1f %%, missed %.1f %%, false alarms %.1f %%' % (
        name, tool.by, limits['findings']['spot']['limits'][tool.by], 100 * m['automatic'], 100 * m['missed'], 100 * m['false_alarm']))

# Through the agent, case by case. The reckless model calls every case free of the finding; the guard lets out only what the rule supports.
# Both models get the same passes of the Bayesian tool (handed along with the case, so the network is not run again).
reckless = MockLLM(decide=lambda answers: dict(action='final_diagnosis', findings_present=[], findings_absent=['spot'], reason='Looks fine.'))
for name, llm in (('obedient model', MockLLM()), ('reckless model', reckless)):
    agent = Agent(llm, [bayesian], see_image=False)        # the cases are tensors, ready for the network: no picture to show a model
    results = [agent.run({'id': i, 'image': test[i], 'samples': {'find_spot': p_test[:, i]}}) for i in range(1000)]
    out = [r for r in results if r['action'] == 'report']
    wrong = sum(('spot' in r['findings_present']) != bool(y_test[int(r['case_id'])]) for r in out)
    alone = sum(r['model']['action'] == 'report' and 'spot' not in r['model']['findings_present'] and bool(y_test[int(r['case_id'])]) for r in results)
    print('%s: of 1000 cases %3d go out without a doctor, %2d of them wrong; without the guard it would have called %3d cases with a spot free of it'
          % (name, len(out), wrong, alone))
