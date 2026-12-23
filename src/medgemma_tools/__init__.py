"""medgemma-tools: medical classifiers, deterministic or Bayesian, as tools of MedGemma 2, with a validated rule for
which cases may go out without a doctor.

    from medgemma_tools import Agent, MedGemma, medical_tool

    @medical_tool(name='classify_pneumonia', description='Reads one chest radiograph ...', labels=['pneumonia'])
    def classify_pneumonia(image):
        return my_network(image)                  # probabilities: [labels], or [passes, labels] for a Bayesian network

    classify_pneumonia.calibrate(validation_probabilities, validation_labels)       # the validated rule
    result = Agent(MedGemma(), [classify_pneumonia]).run('scan.png')
    result['action']                              # 'report' or 'refer'

A network that marks WHERE lesions are is a tool too (SegmentationTool): the model calls it first, is shown the image with its
marks, and looks at the marked places before a classifier gives its number.

On a phone: medgemma_tools.phone is a page that sends its images to this pipeline; medgemma_tools.mcp_server gives the same
tools to Claude to call; medgemma_tools.offline makes a tool a web app that runs on the phone itself, without a network.

Research software. Not a medical device, and not for use in the care of patients.
"""
from .agent import Agent
from .cards import tool_from_card
from .display import result_card, result_text, show
from .llm import MedGemma, MockLLM, OpenAIServer
from .segment import SegmentationPredictor, SegmentationTool
from .tool import ClassifierTool, MedicalTool, medical_tool

__version__ = '0.2.0'
__all__ = ['Agent', 'ClassifierTool', 'MedGemma', 'MedicalTool', 'MockLLM', 'OpenAIServer', 'SegmentationPredictor', 'SegmentationTool', 'medical_tool',
           'result_card', 'result_text', 'show', 'tool_from_card']
