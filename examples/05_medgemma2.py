"""MedGemma 2 itself with a tool. Needs a GPU, the packages of `pip install -e ".[medgemma]"`, and the model:

    hf auth login                                   # once, after accepting the model's terms on its Hugging Face page
    hf download google/medgemma-2-E4B-it
    python examples/05_medgemma2.py [--image scan.png] [--blind] [--hide-limits]

Without --image the case is a made-up grey picture, which is enough to see the model call the tool and hand in its
decision. The classifier is a stand-in (brightness); put your own network in its place.
"""
import argparse
import json

import numpy as np

from medgemma_tools import Agent, MedGemma, medical_tool

ap = argparse.ArgumentParser()
ap.add_argument('--image')
ap.add_argument('--model', default='google/medgemma-2-E4B-it')
ap.add_argument('--blind', action='store_true', help='the model is not shown the image')
ap.add_argument('--hide-limits', action='store_true', help='the tool does not tell the model its limits and verdict')
ap.add_argument('--offline', action='store_true', help='load the model from the local copy only')
a = ap.parse_args()


@medical_tool(name='classify_pneumonia', description='Reads one chest radiograph and returns the probability of pneumonia, with its uncertainty.',
              modality='chest radiograph', labels=['pneumonia'], show_limits=not a.hide_limits)
def classify_pneumonia(image):
    p = np.asarray(image.convert('L') if hasattr(image, 'convert') else image).mean() / 255
    return np.clip([[p - 0.03], [p], [p + 0.03]], 0, 1)             # three passes


classify_pneumonia.set_limits(absent_below=0.10, present_above=0.90)            # by hand: enough to try the pipeline, validated for nothing

agent = Agent(MedGemma(a.model, local_files_only=a.offline), [classify_pneumonia], see_image=not a.blind)
cases = [(a.image, 'given')] if a.image else [(np.full((256, 256, 3), b, np.uint8), name) for b, name in ((8, 'dark'), (128, 'grey'), (250, 'bright'))]
for image, name in cases:
    result = agent.run(image, case_id=name)
    print('\ncase %s -> %s (%s)' % (name, result['action'], result['why']))
    print('  tool told the model: %s' % json.dumps(result['tool_answers'].get('classify_pneumonia')))
    print("  the model's own decision: %s" % json.dumps(result['model']))
    print('  turns: %d, of which with reasoning before the call: %d' % (len(result['raw']), sum(bool(m.get('reasoning')) for m in result['messages'] if m['role'] == 'assistant')))
