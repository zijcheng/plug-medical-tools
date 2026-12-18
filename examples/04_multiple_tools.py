"""Several tools on one case, several findings per tool, and a label that is no finding. CPU, numpy only.

    python examples/04_multiple_tools.py

A chest radiograph classifier with four outputs, one of them 'No Finding', and an ECG classifier that reads another
field of the case. The model must call both tools and place every finding in exactly one of its two lists. A case goes
out as a whole or not at all: one finding outside its limits sends it to a doctor.
"""
import numpy as np

from medgemma_tools import Agent, MockLLM, medical_tool

rng = np.random.default_rng(0)


# Stand-ins for two networks. The radiograph "network" reads three stripes of the image, one per finding, and gives two passes; the ECG one
# reads how rough the signal is.
@medical_tool(name='classify_chest_radiograph', description='Reads one frontal chest radiograph and returns the probability of each finding, with its uncertainty.',
              modality='chest radiograph', labels=['No Finding', 'Effusion', 'Cardiomegaly', 'Pneumothorax'], exclude=['No Finding'])
def classify_chest_radiograph(image):
    regions = np.array([image[:, :21].mean(), image[:, 21:42].mean(), image[:, 42:].mean()]) / 255
    p = np.concatenate([[1 - regions.max()], regions])
    return np.clip([p - 0.02, p + 0.02], 0, 1)                    # two passes over the four labels: [passes, labels]


@medical_tool(name='classify_ecg', description='Reads one 12-lead ECG and returns the probability of atrial fibrillation.',
              modality='12-lead ECG', labels=['Atrial fibrillation'], input='ecg')
def classify_ecg(ecg):
    return [float(np.clip(np.abs(np.diff(ecg)).mean(), 0, 1))]


def radiograph(effusion, cardiomegaly, pneumothorax):
    """a made-up image: three stripes whose brightness (0 to 255) is how strongly each finding shows"""
    stripes = np.repeat(np.array([effusion, cardiomegaly, pneumothorax], np.uint8), 21)
    return np.repeat(stripes[None], 64, 0)[:, :, None].repeat(3, 2)


# Validation data: probabilities of every label and the answers, as arrays. Each finding gets its own limits; the tool's
# chance of wrong limits is shared between its findings. (In real use these arrays come from running the network on validation cases.)
def validation(labels, n=3000):
    y = rng.random((n, labels)) < 0.3
    return np.clip(np.where(y, 0.68, 0.32) + 0.15 * rng.standard_normal((n, labels)), 0.01, 0.99), y


p, y = validation(4)
classify_chest_radiograph.calibrate(np.stack([p - 0.02, p + 0.02]).clip(0, 1), y)
p, y = validation(1)
classify_ecg.calibrate(p, y)
for tool in (classify_chest_radiograph, classify_ecg):
    for finding, one in tool.limits['findings'].items():
        print('%-26s %-20s limits by %-11s %s' % (tool.name, finding, tool.by, one['limits'][tool.by]))

agent = Agent(MockLLM(), [classify_chest_radiograph, classify_ecg])
calm, rough = np.zeros(500), np.tile([0.0, 1.0], 250)
cases = {'clear effusion, calm ECG': (radiograph(245, 10, 10), calm),
         'nothing on the image, fibrillating ECG': (radiograph(10, 10, 10), rough),
         'effusion clear, heart size in doubt': (radiograph(245, 110, 10), calm)}
print()
for name, (image, ecg) in cases.items():
    r = agent.run(image, ecg=ecg, case_id=name)
    print('%-40s -> %-6s present: %-22s (%s)' % (name, r['action'], ', '.join(r['findings_present']) or '-', r['why']))
    print('   rule per finding: %s' % ', '.join('%s %s' % (f, v) for f, v in r['verdicts'].items()))
