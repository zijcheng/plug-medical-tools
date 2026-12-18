"""MedGemma 2 itself with a tool. Needs the packages of `pip install -e ".[medgemma]"` and the model:

    hf auth login                                   once, after accepting the model's terms on its Hugging Face page
    hf download google/medgemma-2-E4B-it
    python examples/03_medgemma.py [--image scan.png] [--offline]

The model runs on the best device the machine has: an NVIDIA card, the GPU of a Mac, or (slowly) the CPU. Without
--image the cases are three made-up grey pictures, enough to see the model call the tool and hand in its decision.
The classifier is a stand-in (brightness); put your own network in its place.
"""
import argparse

import numpy as np

from medgemma_tools import Agent, MedGemma, medical_tool, show

ap = argparse.ArgumentParser()
ap.add_argument('--image', help='a picture of your own instead of the made-up ones')
ap.add_argument('--model', default='google/medgemma-2-E4B-it')
ap.add_argument('--device', help='cuda, mps or cpu; default: the best there is')
ap.add_argument('--offline', action='store_true', help='load the model from the local copy only; nothing is fetched')
a = ap.parse_args()


@medical_tool(name='classify_pneumonia', description='Reads one chest radiograph and returns the probability of pneumonia, with its uncertainty.',
              modality='chest radiograph', labels=['pneumonia'])
def classify_pneumonia(image):
    p = np.asarray(image.convert('L') if hasattr(image, 'convert') else image).mean() / 255
    return np.clip([[p - 0.03], [p], [p + 0.03]], 0, 1)             # three passes


classify_pneumonia.set_limits(absent_below=0.10, present_above=0.90)            # by hand: enough to try the pipeline, validated for nothing

llm = MedGemma(a.model, device=a.device, local_files_only=a.offline)
print('%s on %s, %s' % (a.model, llm.device, str(llm.dtype).replace('torch.', '')))
agent = Agent(llm, [classify_pneumonia])
cases = [(a.image, 'given')] if a.image else [(np.full((256, 256, 3), b, np.uint8), name) for b, name in ((8, 'T-101'), (128, 'T-102'), (250, 'T-103'))]
for image, name in cases:
    show(agent.run(image, case_id=name))
