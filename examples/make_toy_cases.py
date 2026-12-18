"""Made-up cases for the command-line walk-through: images on disk, tables of cases, and a small trained network.

    python examples/make_toy_cases.py          (needs torch; writes examples/toy_cases/, which git ignores)
    medgemma-tools calibrate examples/cards/spot_classifier.yaml --cases examples/toy_cases/validation.csv
    medgemma-tools run --tool examples/cards/spot_classifier.yaml --image examples/toy_cases/images/test_0.png --llm mock
    medgemma-tools evaluate --tool examples/cards/spot_classifier.yaml --cases examples/toy_cases/test.csv --out examples/toy_cases/results.jsonl --llm mock
"""
import csv
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cards'))
from toy_models import spot_network, to_tensor  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'toy_cases')
os.makedirs(os.path.join(OUT, 'images'), exist_ok=True)
torch.manual_seed(0)
rng = np.random.default_rng(0)


def make_images(n):
    """32 x 32 grey images of noise; half carry a brighter square whose strength varies"""
    y = rng.random(n) < 0.5
    x = rng.normal(128, 32, (n, 32, 32))
    x[y, 12:20, 12:20] += rng.uniform(10, 50, (int(y.sum()), 1, 1))
    return [Image.fromarray(np.clip(v, 0, 255).astype(np.uint8)) for v in x], y


images, y = make_images(3000)
x = torch.stack([to_tensor(image) for image in images])
network = spot_network()
optimiser = torch.optim.Adam(network.parameters(), lr=0.01)
for step in range(400):
    batch = rng.integers(0, len(x), 128)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(network(x[batch])[:, 0], torch.from_numpy(y[batch]).float())
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()
torch.save(network.state_dict(), os.path.join(OUT, 'weights.pt'))

for name, n in (('validation', 600), ('test', 200)):
    images, y = make_images(n)
    with open(os.path.join(OUT, name + '.csv'), 'w', newline='') as f:
        table = csv.writer(f)
        table.writerow(['id', 'image', 'person', 'spot'])
        for i, (image, truth) in enumerate(zip(images, y)):
            image.save(os.path.join(OUT, 'images', '%s_%d.png' % (name, i)))
            table.writerow(['%s-%d' % (name, i), 'images/%s_%d.png' % (name, i), '%s person %d' % (name, i), int(truth)])
print('written to %s: weights.pt, validation.csv (600 cases), test.csv (200 cases), images/' % OUT)
