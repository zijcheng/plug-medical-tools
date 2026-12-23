"""Tools and model answers whose results can be worked out by hand."""
import io
import time

import numpy as np
from PIL import Image

from medgemma_tools import ClassifierTool

near = lambda a, b, tol=1e-6: np.allclose(a, b, atol=tol, rtol=0)  # noqa: E731


def soon(true, seconds=60):
    """Whether it becomes true. Nobody waits longer than it takes: a slow machine makes a test slower, not wrong"""
    until = time.monotonic() + seconds
    while not true():
        if time.monotonic() > until:
            return False
        time.sleep(0.02)
    return True


def limits_for(tool, limits=(0.20, 0.71), validated=True, samples=2):
    """limits as `calibrate` writes them, with chosen numbers: no recalibration (slope 1, offset 0), the same limits by interval and by probability"""
    both = {'interval': list(limits), 'probability': list(limits)}
    return dict(made_from=tool.made_from(), validated=validated, cases=100, samples=samples, level=0.95, allowed=dict(missed=0.05, false_alarm=0.05, delta=0.05),
                findings={f: dict(recalibration=[1.0, 0.0], limits=both, ill=50, healthy=50) for f in tool.findings})


def toy_tool(name='classify', labels=('DR',), limits=(0.20, 0.71), **options):
    """A tool that reports absent up to 0.20 and present from 0.71. It has no network: its cases bring their samples along."""
    tool = ClassifierTool(None, name, 'Reads one photograph.', list(labels), **dict(dict(modality='photograph'), **options))
    if limits:
        tool.use_limits(limits_for(tool, limits))
    return tool


# two passes each: the mean is 0.93, 0.03 and 0.18. At the 95 % level the interval of two passes a < b is [a + 0.025 (b - a), b - 0.025 (b - a)]:
# [0.9015, 0.9585], [0.0205, 0.0395] and [0.0565, 0.3035]
SURE_ILL, SURE_HEALTHY, UNSURE = np.array([[0.90], [0.96]]), np.array([[0.02], [0.04]]), np.array([[0.05], [0.31]])


# A tool with a network, for cases that bring an image and nothing else (the MCP server, the page for a phone): the brightness of the image,
# in two passes 0.01 below and above it. Their 95 % interval reaches 0.0095 to each side of the mean. With the limits above:
#     brightness 230: 0.902, interval [0.892, 0.911]: present        128: 0.502: a doctor reads        10: 0.039, interval [0.030, 0.049]: absent
BRIGHT, MIDDLE, DARK = 230, 128, 10


def brightness_tool(name='classify_lesion', finding='lesion', limits=(0.20, 0.71), **options):
    def predict(image):
        p = np.asarray(image.convert('L')).mean() / 255
        return [[p - 0.01], [p + 0.01]]
    tool = ClassifierTool(predict, name, 'Reads one photograph of the skin.', [finding], **dict(dict(modality='photograph of the skin'), **options))
    if limits:
        tool.use_limits(limits_for(tool, limits))
    return tool


def png(brightness, size=(8, 8), **how):
    buffer = io.BytesIO()
    Image.new('L', size, brightness).save(buffer, 'PNG', **how)
    return buffer.getvalue()


def call(name, **arguments):
    """a turn of the model that holds one call"""
    return {'content': '', 'tool_calls': [{'name': name, 'arguments': arguments}]}


def decision(action, present=(), absent=(), **more):
    return call('submit_decision', action={'report': 'final_diagnosis', 'refer': 'doctor_reads'}.get(action, action),
                findings_present=list(present), findings_absent=list(absent), reason='r', **more)
