"""The same code against the real model. Skipped unless a model is named, because it needs the model on disk (and, for
the last test, a GPU):

    MEDGEMMA_TOOLS_MODEL=google/medgemma-2-E4B-it pytest tests/test_real_model.py -s

The first tests need the model's processor only (a CPU will do): what the model's own chat template writes for a call
must be what our parser reads, and the image must reach the model at the size asked for.
"""
import json
import os

import numpy as np
import pytest

MODEL = os.environ.get('MEDGEMMA_TOOLS_MODEL')
pytestmark = pytest.mark.skipif(not MODEL, reason='set MEDGEMMA_TOOLS_MODEL to a model that is on this machine')

from medgemma_tools import Agent, MedGemma, agent as A, llm as L, medical_tool  # noqa: E402

ARGUMENTS = {'action': 'final_diagnosis', 'findings_present': ['referable diabetic retinopathy'], 'findings_absent': [], 'reason': 'p = 0.9, interval [0.8, 0.95]: "sure"'}
ANSWER = {'findings': [{'probability': 0.9}]}
MESSAGES = [{'role': 'system', 'content': A.SYSTEM}, {'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': 'Case 7'}]},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'c0', 'type': 'function', 'function': {'name': 'submit_decision', 'arguments': ARGUMENTS}}]},
            {'role': 'tool', 'tool_call_id': 'c0', 'name': 'submit_decision', 'content': json.dumps(ANSWER)}]


@pytest.fixture(scope='module')
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL)


def test_the_template_writes_calls_as_the_parser_reads_them(tokenizer):
    text = tokenizer.apply_chat_template(MESSAGES, tools=[A.DECISION], tokenize=False, add_generation_prompt=True)
    body = text[text.index('<|turn>user'):]
    assert L.parse_output(body)['tool_calls'] == [{'name': 'submit_decision', 'arguments': ARGUMENTS}]
    assert 'declaration:submit_decision' in text and text.count('<|image|>') == 1
    assert body.index('<tool_call|>') < body.index('<|tool_response>response:submit_decision{') and json.dumps(ANSWER) in body      # the answer right after its call
    assert L.format_call('submit_decision', ARGUMENTS) in body                           # and the stand-in model writes calls as the template does


def test_reasoning_is_handed_back_within_a_chain_of_calls_only(tokenizer):
    chain = MESSAGES[:2] + [dict(MESSAGES[2], reasoning='the picture shows bleeding'), MESSAGES[3]]
    text = tokenizer.apply_chat_template(chain, tools=[A.DECISION], tokenize=False, add_generation_prompt=True)
    assert '<|channel>thought\nthe picture shows bleeding\n<channel|><|tool_call>call:submit_decision{' in text
    assert L.parse_output(text[text.index('<|turn>user'):])['reasoning'] == 'the picture shows bleeding'
    later = tokenizer.apply_chat_template(chain + [{'role': 'user', 'content': [{'type': 'text', 'text': 'Use the tools.'}]}], tools=[A.DECISION], tokenize=False, add_generation_prompt=True)
    assert 'the picture shows bleeding' not in later and '<|tool_call>call:submit_decision{' in later


@pytest.mark.parametrize('allowed, expected', [(280, 256), (1120, 1089)])
def test_the_image_reaches_the_model_at_the_size_asked_for(allowed, expected):
    # A 256 x 256 picture; patches of 16 pixels, 3 x 3 patches per token, so one token is 48 x 48 pixels, and the side is enlarged to the largest
    # multiple of 48 whose picture fits the tokens allowed. 280 tokens: 768 pixels, 16 x 16 = 256 tokens. 1120 tokens: 1584 pixels, 33 x 33 = 1089.
    # If the number is not handed to the processor at the call, both give the processor's own.
    from PIL import Image
    case = [{'role': 'user', 'content': [{'type': 'image', 'image': Image.fromarray(np.zeros((256, 256, 3), np.uint8))}, {'type': 'text', 'text': 'Case 7'}]}]
    llm = MedGemma(MODEL, image_tokens=allowed, weights=False)
    assert int((llm.prepare(case, [A.DECISION])['input_ids'] == llm.processor.image_token_id).sum()) == expected


def test_the_model_itself_calls_a_tool_and_hands_in_a_decision():
    pytest.importorskip('torch')
    from medgemma_tools.devices import pick_device
    if pick_device().type == 'cpu':
        pytest.skip('needs a GPU: an NVIDIA card or the GPU of a Mac')

    @medical_tool(name='classify_pneumonia', description='Reads one chest radiograph and returns the probability of pneumonia, with its uncertainty.',
                  modality='chest radiograph', labels=['pneumonia'])
    def classify_pneumonia(image):
        p = np.asarray(image).mean() / 255
        return np.clip([[p - 0.03], [p], [p + 0.03]], 0, 1)

    classify_pneumonia.set_limits(absent_below=0.10, present_above=0.90)
    agent = Agent(MedGemma(MODEL, local_files_only=True), [classify_pneumonia])
    whole_way = 0
    for name, brightness, verdict in (('T-101', 8, 'absent'), ('T-102', 128, 'refer'), ('T-103', 250, 'present')):
        r = agent.run(np.full((256, 256, 3), brightness, np.uint8), case_id=name)
        print('\n%s: %s (%s)\n  model: %s\n  turns: %s' % (name, r['action'], r['why'], json.dumps(r['model']), ' || '.join(t[:700].replace('\n', ' | ') for t in r['raw'])))
        # What holds whatever the model does. It does not always do as it is told (a case id of its own making, a finding in both lists, a
        # decision written as text; and not in the same cases on another kind of GPU): such a case must be referred, never reported.
        assert r['action'] in ('report', 'refer') and r['verdicts'] in ({}, {'pneumonia': verdict})
        assert not (r['action'] == 'report' and verdict == 'refer')
        if r['model'] is None:
            assert (r['action'], r['why']) == ('refer', 'no valid decision from the model')
        if r['action'] == 'report':
            assert r['model']['action'] == 'report' and r['findings_present'] == (['pneumonia'] if verdict == 'present' else [])
        asked = L.parse_output(r['raw'][0])['tool_calls'][:1] == [{'name': 'classify_pneumonia', 'arguments': {'case_id': name}}]
        whole_way += bool(asked and r['model'] is not None and r['verdicts'] == {'pneumonia': verdict})
    # and the path itself works: at least once the model called the tool for the right case in its first turn, was answered, and handed in
    # a valid decision
    assert whole_way >= 1, 'in no case did the model call the tool and hand in a valid decision'
