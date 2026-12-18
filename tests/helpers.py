"""Tools and model answers whose results can be worked out by hand."""
import numpy as np

from medgemma_tools import ClassifierTool

near = lambda a, b, tol=1e-6: np.allclose(a, b, atol=tol, rtol=0)  # noqa: E731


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


def call(name, **arguments):
    """a turn of the model that holds one call"""
    return {'content': '', 'tool_calls': [{'name': name, 'arguments': arguments}]}


def decision(action, present=(), absent=(), **more):
    return call('submit_decision', action={'report': 'final_diagnosis', 'refer': 'doctor_reads'}.get(action, action),
                findings_present=list(present), findings_absent=list(absent), reason='r', **more)
