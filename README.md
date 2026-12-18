# plug-medical-tools

Plug a medical classifier into [MedGemma 2](https://huggingface.co/google/medgemma-2-E4B-it) as a tool, in a few
lines. The model calls your classifier, reads its probability and its uncertainty, and decides one thing for every
case: can this reading **go out as it is**, or must **a doctor read it**?

The repository is `plug-medical-tools`; the Python package it installs is `medgemma_tools`, with the command
`medgemma-tools`.

- **Any classifier**: a function, a PyTorch network, or a tool card in YAML. One finding or many; sigmoid or softmax.
- **Deterministic or Bayesian**: a Bayesian network (variational continual learning, Laplace, Monte Carlo dropout, an
  ensemble) gives several sampled passes per case; the tool turns them into a 95 % interval and the uncertainty of the
  model itself.
- **A validated rule and a guard**: limits set on validation cases bound the two errors that matter. The guard lets a
  case out only when the model's decision and the rule agree, so the language model can add referrals but never
  remove one.
- **Several tools on one case**, a command line, scoring, and a stand-in model so that everything runs on a CPU
  without downloading anything.

> **Research software. Not a medical device, and not for use in the care of patients.** The limits it sets hold for
> cases of the same kind as the validation cases and promise nothing for another hospital, scanner or population.
> The allowed errors in the examples (5 % and 5 %) are placeholders: which errors are acceptable is a clinical decision.

## How a case goes through

```
            the case (image, ECG, ...)
                     |
              MedGemma 2  ---- calls ---->  your tools
                     |                        probability, entropy, 95 % interval, model uncertainty,
                     |                        verdict of the validated rule: absent | present | a doctor reads
                     |
       submit_decision: final_diagnosis (every finding in "present" or in "absent")  or  doctor_reads
                     |
                the guard:  out only if the decision is well formed AND the rule reports the same findings
                     |
        report without a doctor            or            refer: a doctor reads
```

## Install

```bash
git clone https://github.com/zijcheng/plug-medical-tools && cd plug-medical-tools
pip install -e .                  # numpy, scipy, pyyaml, pillow: enough for the quickstart
pip install -e ".[torch]"         # + torch networks as tools
pip install -e ".[medgemma]"      # + MedGemma 2 itself (transformers, accelerate; needs a GPU)
pip install -e ".[test]"          # + pytest
```

On an old Linux (glibc 2.17, as on many clusters) add `--only-binary=:all:`, or pip tries to build the newest numpy
from source.

MedGemma 2 is a gated model. Accept its terms on its Hugging Face page (they are accepted per model), then:

```bash
hf auth login
hf download google/medgemma-2-E4B-it        # 16 GB
```

## Quickstart: on a CPU, without the model

`MockLLM` stands in for MedGemma: it calls every tool and decides as the tools say. Everything else is the real thing.

```python
import numpy as np
from medgemma_tools import Agent, MockLLM, medical_tool

@medical_tool(name='classify_pneumonia', description='Reads one chest radiograph and returns the probability of pneumonia.',
              modality='chest radiograph', labels=['pneumonia'])
def classify_pneumonia(image):                       # your classifier: image -> probabilities
    return [np.asarray(image).mean() / 255]

classify_pneumonia.calibrate(validation_probabilities, validation_truth, missed=0.05, false_alarm=0.05)

agent = Agent(MockLLM(), [classify_pneumonia])
result = agent.run('scan.png')                       # a path, a PIL image or an array
print(result['action'], result['findings_present'], result['why'])
```

`python examples/01_quickstart.py` runs this with made-up data:

```
validated limits (on the recalibrated probability): absent up to 0.088, present from 0.662, a doctor in between

dark    probability 0.004 -> report                        (model and validated rule agree)
grey    probability 0.303 -> refer                         (the model refers)
bright  probability 0.984 -> report present: pneumonia     (model and validated rule agree)
```

## With MedGemma 2

```python
from medgemma_tools import Agent, MedGemma

agent = Agent(MedGemma(), [classify_pneumonia])      # google/medgemma-2-E4B-it, most likely word, image at 1,120 tokens
result = agent.run('scan.png')
```

`result` holds `action` (`'report'` or `'refer'`), `findings_present`, `findings_absent`, `why` (the guard's reason),
`validated`, `model` (the model's own decision), `verdicts` (the rule's, per finding), `tool_answers`, and the
conversation (`messages`, and `raw`: the model's turns word for word).

The E4B model needs more than 16 GB of GPU memory. Runs without the image fitted on 24 GB; our runs with the image
at 1,120 tokens were made on cards of 40 and 48 GB (24 GB was not tried for them), and a case takes about half a
minute there.
Set `HF_HUB_OFFLINE=1` (or `MedGemma(local_files_only=True)`) once the model is downloaded, so that nothing is fetched
while patients' images are in memory. A server with the OpenAI interface can take the model's place
(`OpenAIServer(url, model)`); give it only an address of your own.

## Add your own medical tool

A tool needs a name the model can call, a description, and one label per output of the network.

**1. A function** (above). It gets the case's image and returns probabilities:

| it returns | read as |
|---|---|
| `[labels]` | one pass of a deterministic network |
| `[passes, labels]` | sampled passes of a Bayesian network (for one label, `[passes]` will do) |

Logits are refused; pass them through a sigmoid or softmax first.

**2. A PyTorch network**

```python
from medgemma_tools import ClassifierTool
from medgemma_tools.torch_tools import GaussianWeights, image_preprocess

tool = ClassifierTool.from_torch(
    network, name='classify_chest_radiograph',
    description='Reads one frontal chest radiograph and returns the probability of each finding, with its uncertainty.',
    labels=['No Finding', 'Atelectasis', 'Cardiomegaly', 'Effusion'],
    exclude=['No Finding'],                          # labels that are no findings are not reported
    modality='chest radiograph',
    preprocess=my_preprocess,                        # image -> tensor of one case, EXACTLY as in training
    activation='sigmoid',                            # 'softmax' for one class per case, 'none' if it returns probabilities
    samples=30)                                      # passes per case; 1 = deterministic
```

Ways to make the passes differ, so that the tool has an interval:

| | |
|---|---|
| `GaussianWeights(network, std)` | a Gaussian over the weights: variational continual learning, IVON, a diagonal Laplace approximation, SWAG's diagonal. Every pass draws new weights and puts the trained ones back. |
| `mc_dropout=True` | Monte Carlo dropout: dropout stays on, everything else in eval mode. Give the tool a copy of the network if the same network is also used deterministically. |
| a list of networks | an ensemble: every member is one more pass |
| nothing | a network that samples by itself in `forward` |

Mixed precision (`autocast='bf16'`) is opened anew for every pass; see [Design notes](#design-notes).
`examples/03_bayesian_continual_learning.py` trains a small network over two stages and plugs it in.

**3. A tool card**: no code besides a loader function.

```yaml
name: classify_diabetic_retinopathy
description: Reads one colour photograph of the retina and returns the probability of diabetic retinopathy, with its uncertainty.
modality: colour fundus photograph
labels: ["diabetic retinopathy, moderate or worse"]
loader: my_package.models:load              # module:function -> the network
checkpoint: ${MY_WEIGHTS}/stage3.pt         # ${NAME} is read from the environment: no paths of one machine in the card
samples: 30
missed: 0.05
false_alarm: 0.05
```

```python
from medgemma_tools import tool_from_card
tool = tool_from_card('fundus.yaml')
```

All keys are listed in [`cards.py`](src/medgemma_tools/cards.py). A card names Python code that is imported and run:
load cards only from people you trust. [`examples/cards`](examples/cards) holds a card that runs as it is;
[`examples/continual_learning_benchmark`](examples/continual_learning_benchmark) holds the card and loader for the
Bayesian continual-learning classifiers this package was built around; it needs that benchmark's code and weights,
which the card finds through two environment variables.

**Other inputs, other tools.** `input='ecg'` makes a tool read `case['ecg']` (`agent.run(ecg=signal)`); the model is
then shown no image. Anything that is not a classifier subclasses `MedicalTool` and returns what the model is told and
a verdict per finding; a tool without findings (image quality, a measurement) only informs.

## The validated rule

For every finding the tool has two limits, set on validation cases:

- **absent** when even the high end of the case is at most the lower limit,
- **present** when even the low end is at least the upper limit,
- otherwise **a doctor reads**.

The ends are those of the 95 % interval of the sampled passes (`by='interval'`, the default for a Bayesian tool) or the
probability itself (`by='probability'`, any tool). So deterministic and Bayesian tools follow one rule and can be
compared: at the same allowed error, which reports more cases by itself?

```python
from medgemma_tools.torch_tools import mc_passes
p = mc_passes(network, validation_images, samples=30)           # [passes, cases, labels]: many cases in one batch
limits = tool.calibrate(p, y, people=patient_ids, missed=0.05, false_alarm=0.05)
tool.save_limits('chest.limits.json')
```

What is limited, each as a share of the people it can happen to:

- `missed`: of the cases **with** the finding, the share reported as absent;
- `false_alarm`: of the cases **without** it, the share reported as present.

A limit is taken only if the error is *shown* to stay below the allowed share (a one-sided Clopper-Pearson bound), so
a limit that merely looks good on few cases is not. With too few validation cases a side stays closed and every such
case is referred. Before the limits are set, the probabilities are recalibrated on the same cases.
[`calibration.py`](src/medgemma_tools/calibration.py) says exactly what follows from this and what does not.

Three things to know:

- **Limits belong to one version of the weights.** After the network is trained further (the next stage of continual
  learning) the old limits say nothing. Give the tool a `version`, or use a card (the checkpoint's checksum is its
  version): limits of another version are refused, and `calibrate` makes new ones.
- **Without limits** a tool still works, for trying things out: its findings then go out on the model's word alone,
  the agent warns, and the result says `'validated': False`. `tool.set_limits(absent_below=0.05, present_above=0.9)`
  sets limits by hand; the guard holds them, and the answer names them as not validated.
  `Agent(..., require_validated=True)` refers every case that does not stand under validated limits.
- **One person, one case.** Pass `people` and one case per person is kept, because the bound needs independent cases.

## The guard

| the model ... | the case |
|---|---|
| hands in a final diagnosis that the rule reports too | **report** |
| chooses `doctor_reads` | refer: `the model refers` |
| reports a case with a finding outside its limits | refer: `outside the validated limits` |
| places a finding otherwise than the rule | refer: `model and tool disagree` |
| names a finding in both lists, in neither, or one no tool knows | refer: `no valid decision from the model` |
| decides before it has called every tool, or uses the result of another case | the decision is sent back |
| writes its decision as text, without a call | it is reminded to call; only a call counts |
| hands in nothing within its turns | refer: `no valid decision from the model` |

## Several tools, several findings

```python
agent = Agent(MedGemma(), [chest_tool, ecg_tool])
result = agent.run(radiograph, ecg=signal)
```

The model must call every tool and place every finding of every tool in exactly one of its two lists. A case goes out
**as a whole or not at all**: one finding outside its limits refers the case. With many findings few cases are certain
in all of them; `report=[...]` restricts a tool to the findings the report is about. A tool's chance of wrong limits is
shared between its findings. `examples/04_multiple_tools.py` shows all of this.

## Command line

```bash
python examples/make_toy_cases.py                    # made-up images, tables of cases and a small trained network
medgemma-tools calibrate examples/cards/spot_classifier.yaml --cases examples/toy_cases/validation.csv
medgemma-tools run       --tool examples/cards/spot_classifier.yaml --image examples/toy_cases/images/test_0.png --llm mock
medgemma-tools evaluate  --tool examples/cards/spot_classifier.yaml --cases examples/toy_cases/test.csv --out results.jsonl --llm mock
medgemma-tools score     results.jsonl
medgemma-tools compare   results.jsonl other_run.jsonl
```

Leave out `--llm mock` to run MedGemma 2. `--tool` can be given several times. `--blind` hides the image from the
model, `--hide-limits` hides the limits and verdicts from it (the guard still uses them): two ways to find out what the
model itself contributes. A file of cases is a `.csv` with the columns `image`, optionally `id`, `person`, `site`, and
one column per label (`medgemma-tools --help`).

`evaluate` scores four arms on the same cases: the **network** at 0.5 with nothing referred, the **rule** alone, the
**model**'s own decision, and the model with the guard (**guarded**: the system as built). For each: the share of
cases reported without a doctor, `missed`, `false_alarm`, with intervals that draw people, not cases.

## What is where

| | |
|---|---|
| [`tool.py`](src/medgemma_tools/tool.py) | `MedicalTool`, `ClassifierTool`, `@medical_tool`: what a tool answers |
| [`uncertainty.py`](src/medgemma_tools/uncertainty.py) | probability, entropy, interval and model uncertainty from sampled passes |
| [`calibration.py`](src/medgemma_tools/calibration.py) | recalibration, the limits, the rule |
| [`torch_tools.py`](src/medgemma_tools/torch_tools.py) | sampled passes of torch networks, `GaussianWeights`, Monte Carlo dropout |
| [`cards.py`](src/medgemma_tools/cards.py) | tools described in YAML or JSON |
| [`agent.py`](src/medgemma_tools/agent.py) | the instructions, the decision form, the agent's loop, the guard |
| [`llm.py`](src/medgemma_tools/llm.py) | `MedGemma`, `OpenAIServer`, `MockLLM`; MedGemma's call syntax read and written |
| [`evaluate.py`](src/medgemma_tools/evaluate.py), [`cli.py`](src/medgemma_tools/cli.py) | scores; the command line |

## Design notes

What the defaults rest on. Most of it was learned in a pilot with one tool (diabetic retinopathy on fundus photographs,
a Bayesian continual-learning classifier) and 200 test cases, with MedGemma 2 E4B and with Gemma 4 E4B, which shares
its chat template.

- **The guard holds the error, not the model.** Shown the rule's verdict, MedGemma 2 passed it on. Left to decide from
  the numbers alone, it applied a limit of its own, about twice as lax as the validated one, and let more ill cases
  out; the guard brought that back to the rule's level. With the guard the system reported about as many cases as the
  rule alone. The language model is the interface and the second reader; it did not improve on the rule.
- **The most likely word, not drawn words.** `MedGemma(sample=False)` is the default. The runs with the model card's
  sampling settings had more malformed decisions. (Those runs also handed the reasoning back, see below, so this is an
  observation and not a controlled comparison.)
- **The image at 1,120 tokens.** That is what MedGemma 2's own processor uses for a single image; Gemma 4's uses 280.
  The number must be handed to the processor at every call, or a 256-pixel image arrives as 256 tokens instead of 1,089.
- **Two lists, every finding in exactly one.** With a list of the present findings only, a model named a finding there
  while its own reason said "very low probability" (37 of 200 cases with Gemma 4). Silence about a finding is no
  statement.
- **The question is whether the reading is certain, not whether to refer.** Asked whether to "refer", a model referred
  every clearly ill patient, because the ill need a doctor. The words of the form are `final_diagnosis` and
  `doctor_reads`. A test pins the instructions: change them on purpose, and run the model again.
- **The verdict in words as well as the limits.** Left to compare the numbers itself, a model placed 0.009 "between
  0.041 and 0.501".
- **Reasoning is handed back.** MedGemma 2 writes a few hundred tokens of reasoning before every call, also with
  thinking switched off. Its chat template takes that reasoning back with the call within a chain of tool calls; the
  agent does so. A call that only stands inside the reasoning is not carried out. `Agent(hand_back_reasoning=False)`
  switches it off: the pilot's full runs were made that way, and which of the two gives fewer malformed decisions has
  not been measured.
- **A turn can end without a decision.** Now and then the reasoning runs in a circle up to the limit of tokens (7 of
  200 cases in one run, and not the same cases on another kind of GPU). Such a case is referred.
- **A decision written as text is no decision.** In one case MedGemma 2 wrote its decision out in words instead of
  calling `submit_decision`, and after the reminder spent its four remaining turns reasoning that it had handed in
  already; the case was referred. A reminder that says outright that nothing was handed in changed nothing in that
  case, so the reminder is still the pilot's. Such a case costs the remaining turns; `Agent(max_turns=...)` bounds them.
- **The template writes a call's arguments in alphabetical order**, whatever order the form declares: the model fills
  `findings_absent` before `findings_present`. `MockLLM` writes its calls the same way, and a test against the model's
  own template holds it to that. In the two decisions with a finding in both lists that we read, a clearly present
  finding had been written into the absent list first and then into the present list as well. Whether other names for
  the two lists would avoid this has not been tried.
- **A new autocast context for every sampled pass.** While one is open it keeps the 16-bit copies of the weights it
  has made. A network that draws its weights by changing them in place then computes every pass with the first draw:
  no error, and intervals several times too narrow. `mc_passes` opens the context per pass, and a test shows the wrong
  version failing.
- **In the pilot the interval added little over the probability** for choosing which cases to report. The rule can be
  held to either, so this can be measured for any tool.

**What has not been run.** The default setting as it stands (most likely word, reasoning handed back, 1,120 tokens)
has been run from end to end on a few cases only: six fundus photographs with the Bayesian tool, on three kinds of
GPU, and three made-up images. With the photographs MedGemma 2 called the tool in its first turn, for the right case,
every time, and no valid decision left the rule. On each kind of GPU one of the six ended without a valid decision
(not always the same one) and was referred. How often that happens in this setting is not measured: the pilot's full
runs, with 1 to 7 of 200 cases without a valid decision, were made without handing the reasoning back. No tool with several findings
has been run with MedGemma 2. The 26B model has not been tried. `OpenAIServer` is tested against a stand-in server,
not a real one. Not built: segmentation tools (only the summary of sampled masks, `uncertainty.summarise_masks`),
outputs that are grades or numbers, and reports that go out for some findings of a case while others go to a doctor.

## Tests

```bash
pip install -e ".[test,torch]"
pytest                             # everything, offline, on a CPU: three to four minutes
pytest -m "not mutation"           # without the wrong-version checks: about a minute
MEDGEMMA_TOOLS_MODEL=google/medgemma-2-E4B-it pytest tests/test_real_model.py -s        # against the model itself
```

The expected results are worked out by hand in the comments, and reached through the same code a run uses. The
`mutation` tests change one piece of the code at a time (the guard accepts a disagreement, the limits lose their
safety margin, one autocast context spans all passes, ...) and require the suite to fail on each. Tests that need
torch are skipped without it.

## Licence

MIT, see [LICENSE](LICENSE). MedGemma 2 has terms of its own; this repository holds no model weights and no patients' data.
