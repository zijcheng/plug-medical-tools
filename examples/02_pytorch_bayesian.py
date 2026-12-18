"""A PyTorch network as a Bayesian tool: several findings, sampled passes, limits that belong to one set of weights.

    python examples/02_pytorch_bayesian.py          (needs torch; a few seconds on a CPU)

A small network is trained on made-up images with two findings (a bright square, a bright band) and wrapped as a tool.
Dropout left on at prediction time makes every pass differ: the tool reports an interval. After the network is trained
further, the old limits are refused and set again.
"""
import numpy as np
import torch

from medgemma_tools import Agent, ClassifierTool, MockLLM, show

torch.set_num_threads(1)                    # a tiny network: more threads only get in each other's way
torch.manual_seed(0)
rng = np.random.default_rng(0)
LABELS = ['No Finding', 'nodule', 'effusion']


def make_cases(n):
    """16 x 16 images of noise. A square in the middle is a nodule, a band at the bottom an effusion; both vary in strength."""
    y = rng.random((n, 2)) < 0.4
    x = rng.standard_normal((n, 1, 16, 16)).astype(np.float32)
    x[y[:, 0], :, 6:10, 6:10] += rng.uniform(0.3, 2.0, (int(y[:, 0].sum()), 1, 1, 1)).astype(np.float32)
    x[y[:, 1], :, 12:, :] += rng.uniform(0.2, 1.2, (int(y[:, 1].sum()), 1, 1, 1)).astype(np.float32)
    return torch.from_numpy(x), np.column_stack([~y.any(1), y]).astype(np.float32)        # one column per label


def train(network, steps):
    x, y = make_cases(4000)
    device = next(network.parameters()).device          # wherever the network is by now
    optimiser = torch.optim.Adam(network.parameters(), lr=0.01)
    for _ in range(steps):
        batch = rng.integers(0, len(x), 128)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(network(x[batch].to(device)), torch.from_numpy(y[batch]).to(device))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()


def as_tool(network, version):
    # samples=20 with mc_dropout: twenty passes per case that differ. torch_tools.GaussianWeights does the same for a
    # network with a Gaussian over its weights (variational continual learning, Laplace); a list of networks is an ensemble.
    return ClassifierTool.from_torch(network, name='read_image', description='Reads one image and returns the probability of each finding.',
                                     labels=LABELS, exclude=['No Finding'], samples=20, mc_dropout=True, version=version)


network = torch.nn.Sequential(torch.nn.Conv2d(1, 8, 5), torch.nn.ReLU(), torch.nn.AdaptiveMaxPool2d(2), torch.nn.Flatten(),
                              torch.nn.Dropout(0.2), torch.nn.Linear(32, 3))
train(network, 400)
tool = as_tool(network, version='stage 1')

# Calibrate: thousands of validation cases in batches, on whatever device the tool chose (an NVIDIA card, a Mac's GPU, the CPU).
validation, truth = make_cases(3000)
limits = tool.calibrate(tool.predict.batch(validation), truth, missed=0.05, false_alarm=0.05)
for finding, one in limits['findings'].items():
    print('%-9s absent up to %s, present from %s (held against the 95 %% interval)' % ((finding,) + tuple(
        'never' if limit is None else '%.3f' % limit for limit in one['limits']['interval'])))

# Run. The cases are tensors ready for the network, so the model is shown no picture (see_image=False).
agent = Agent(MockLLM(), [tool], see_image=False)
test, _ = make_cases(3)
for i, image in enumerate(test):
    show(agent.run(image, case_id='test-%d' % i))

# Limits belong to one set of weights. Trained further (the next stage of continual learning), the network needs new ones.
train(network, 100)
later = as_tool(network, version='stage 2')
try:
    later.use_limits(limits)
except ValueError as refused:
    print('\nstage 2: %s' % str(refused).split(': ', 1)[1].split(' (')[0])
later.calibrate(later.predict.batch(validation), truth, missed=0.05, false_alarm=0.05)
print('stage 2: limits set again on the same validation cases')
