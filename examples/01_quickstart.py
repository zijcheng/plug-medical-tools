"""A classifier as a tool of the agent, on a CPU in a few seconds: no GPU, no model to download.

    python examples/01_quickstart.py

The language model is replaced by a stand-in (MockLLM) that calls the tool and decides as the tool says. Everything
else is the real thing: the tool, its uncertainty, the validated rule, the guard. Put MedGemma() where MockLLM() stands
and MedGemma 2 takes its place (examples/05_medgemma2.py).
"""
import numpy as np

from medgemma_tools import Agent, MockLLM, medical_tool


# 1. Your classifier: any function from the image to probabilities. This stand-in calls a radiograph the more suspicious the brighter it is.
@medical_tool(name='classify_pneumonia', description='Reads one chest radiograph and returns the probability of pneumonia.',
              modality='chest radiograph', labels=['pneumonia'])
def classify_pneumonia(image):
    return [np.asarray(image).mean() / 255]


# 2. Validation cases with their answers set the limits within which the tool may report by itself.
#    Allowed here: 5 % of the cases with pneumonia reported as absent, 5 % of those without it reported as present.
rng = np.random.default_rng(0)
truth = rng.random(2000) < 0.3
probabilities = np.clip(np.where(truth, 0.68, 0.32) + 0.16 * rng.standard_normal(2000), 0.01, 0.99)
limits = classify_pneumonia.calibrate(probabilities, truth, missed=0.05, false_alarm=0.05)
t_out, t_in = limits['findings']['pneumonia']['limits']['probability']
print('validated limits (on the recalibrated probability): absent up to %.3f, present from %.3f, a doctor in between\n' % (t_out, t_in))

# 3. The agent: the model calls the tool, hands in a decision, and the guard checks it against the rule.
agent = Agent(MockLLM(), [classify_pneumonia])
for name, brightness in (('dark', 50), ('grey', 128), ('bright', 210)):
    result = agent.run(np.full((64, 64, 3), brightness, np.uint8), case_id=name)
    told = result['tool_answers']['classify_pneumonia']['findings'][0]
    print('%-7s probability %.3f -> %-6s %-22s (%s)' % (name, told['probability'], result['action'],
          'present: ' + ', '.join(result['findings_present']) if result['findings_present'] else '', result['why']))
