"""medgemma-tools: medical classifiers, deterministic or Bayesian, as tools of MedGemma 2, with a validated rule for
which cases may go out without a doctor.

    from medgemma_tools import Agent, MedGemma, medical_tool

    @medical_tool(name='classify_pneumonia', description='Reads one chest radiograph ...', labels=['pneumonia'])
    def classify_pneumonia(image):
        return my_network(image)                  # probabilities: [labels], or [passes, labels] for a Bayesian network

    classify_pneumonia.calibrate(validation_probabilities, validation_labels)       # the validated rule
    result = Agent(MedGemma(), [classify_pneumonia]).run('scan.png')
    result['action']                              # 'report' or 'refer'

Research software. Not a medical device, and not for use in the care of patients.
"""
from .agent import Agent, check_decision, guard
from .cards import load_card, tool_from_card
from .llm import MedGemma, MockLLM, OpenAIServer, ScriptedLLM
from .tool import ClassifierTool, MedicalTool, medical_tool

__version__ = '0.1.0'
__all__ = ['Agent', 'ClassifierTool', 'MedGemma', 'MedicalTool', 'MockLLM', 'OpenAIServer', 'ScriptedLLM', 'check_decision', 'guard',
           'load_card', 'medical_tool', 'tool_from_card']
