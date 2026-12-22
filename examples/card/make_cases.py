"""Made-up cases for the command line: images on disk, tables of cases, and a small trained network.

    python examples/card/make_cases.py          (needs torch; writes examples/card/cases/, which git ignores)
    medgemma-tools calibrate examples/card/tool.yaml --cases examples/card/cases/validation.csv
    medgemma-tools run       --tool examples/card/tool.yaml --image examples/card/cases/images/test_0.png --llm mock
    medgemma-tools evaluate  --tool examples/card/tool.yaml --cases examples/card/cases/test.csv --out results.jsonl --llm mock
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import network, to_tensor  # noqa: E402

OUT = HERE / 'cases'
(OUT / 'images').mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)
rng = np.random.default_rng(0)


def make_images(n):
    """(grey images of noise, one at a time; which of them have a spot). The spot is a brighter square in the middle whose strength varies.
    Each is 32 x 32 squares drawn large: MedGemma 2 overlooks what is in an image of 32 x 32 pixels"""
    y = rng.random(n) < 0.5
    x = rng.normal(110, 32, (n, 32, 32))
    x[y, 12:20, 12:20] += rng.uniform(10, 110, (int(y.sum()), 1, 1))
    return (Image.fromarray(np.clip(v, 0, 255).astype(np.uint8)).resize((448, 448), Image.NEAREST) for v in x), y


images, y = make_images(3000)
x = torch.stack([to_tensor(image) for image in images])
model = network()
optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
for step in range(400):
    batch = rng.integers(0, len(x), 128)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x[batch])[:, 0], torch.from_numpy(y[batch]).float())
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()
torch.save(model.state_dict(), OUT / 'weights.pt')

for name, n in (('validation', 600), ('test', 200)):
    images, y = make_images(n)
    with open(OUT / (name + '.csv'), 'w', newline='', encoding='utf-8') as f:
        table = csv.writer(f)
        table.writerow(['id', 'image', 'person', 'spot'])
        for i, (image, truth) in enumerate(zip(images, y)):
            image.save(OUT / 'images' / ('%s_%d.png' % (name, i)))
            table.writerow(['%s-%d' % (name, i), 'images/%s_%d.png' % (name, i), '%s person %d' % (name, i), int(truth)])
print('written to %s: weights.pt, validation.csv (600 cases), test.csv (200 cases), images/' % OUT)
