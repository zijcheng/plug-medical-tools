"""The whole pipeline in three steps, on any machine in a few seconds: no GPU, no model to download.

    python examples/01_quickstart.py

MockLLM stands in for MedGemma: it calls the tool and decides as the tool says. Everything else is the real thing.
Put MedGemma() where MockLLM() stands and MedGemma 2 takes its place (examples/03_medgemma.py).
"""
import numpy as np

from medgemma_tools import Agent, MockLLM, medical_tool, show


# 1. Wrap your model: any function from the image to probabilities. This stand-in calls a radiograph the more
#    suspicious the brighter it is.
@medical_tool(name='classify_pneumonia', description='Reads one chest radiograph and returns the probability of pneumonia.',
              modality='chest radiograph', labels=['pneumonia'])
def classify_pneumonia(image):
    return [np.asarray(image).mean() / 255]


# 2. Calibrate (optional): validation cases with their answers set the limits within which the tool may report by
#    itself. Allowed here: 5 % of the cases with pneumonia reported as absent, 5 % of those without it as present.
rng = np.random.default_rng(0)
truth = rng.random(2000) < 0.3
probabilities = np.clip(np.where(truth, 0.68, 0.32) + 0.16 * rng.standard_normal(2000), 0.01, 0.99)
classify_pneumonia.calibrate(probabilities, truth, missed=0.05, false_alarm=0.05)

# 3. Run: the model calls the tool and hands in a decision; the guard lets a case out only if the limits agree.
agent = Agent(MockLLM(), [classify_pneumonia])
for name, brightness in (('dark', 50), ('grey', 128), ('bright', 210)):
    show(agent.run(np.full((64, 64, 3), brightness, np.uint8), case_id=name))
