# plug-medical-tools

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zijcheng/plug-medical-tools/blob/main/notebooks/quickstart_colab.ipynb)

Plug your own medical classifier into [MedGemma 2](https://huggingface.co/google/medgemma-2-E4B-it) as a tool.
The model calls it, reads its probability and its uncertainty, and decides one thing for every case:
**report it as it is**, or **send it to a doctor**.

> Research software. Not a medical device, and not for use in the care of patients.

## Three steps

```python
from medgemma_tools import Agent, MedGemma, medical_tool, show

# 1. Wrap your model: any function from the image to probabilities
@medical_tool(name='classify_pneumonia', description='Reads one chest radiograph and returns the probability of pneumonia.',
              modality='chest radiograph', labels=['pneumonia'])
def classify_pneumonia(image):
    return my_network(image)              # [labels], or [passes, labels] for a Bayesian model

# 2. Calibrate (optional): validation cases set the limits within which the tool may report by itself
classify_pneumonia.calibrate(validation_probabilities, validation_truth, missed=0.05, false_alarm=0.05)

# 3. Run with MedGemma
result = Agent(MedGemma(), [classify_pneumonia]).run('scan.png')
show(result)
```

`show` draws the result as a card in a notebook and prints it in a terminal. From `examples/01_quickstart.py`:

```
Case bright: Reported: pneumonia
  Model and validated rule agree.
  pneumonia: Present. Probability 0.984, one pass: no interval.
    Validated limits: absent if the probability stays at or below 0.088, present at or above 0.662.
  The model: Probabilities: pneumonia 0.984.
```

No GPU at hand? Put `MockLLM()` where `MedGemma()` stands. It calls the tool and decides as the tool says, and
everything else is the real thing. That is how the notebook and the first two examples run.

## Install

Python 3.9 or newer. The package installs as `medgemma_tools`, with the command `medgemma-tools`.

**macOS**

```bash
git clone https://github.com/zijcheng/plug-medical-tools
cd plug-medical-tools
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[torch]"
python examples/01_quickstart.py
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/zijcheng/plug-medical-tools
cd plug-medical-tools
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[torch]"
python examples\01_quickstart.py
```

For an NVIDIA card on Windows, install the CUDA build of torch first, with the command
[pytorch.org](https://pytorch.org/get-started/locally/) gives for your card. If PowerShell refuses to run the
activation script, allow it for this window: `Set-ExecutionPolicy -Scope Process RemoteSigned`.

**Google Colab**

```python
%pip install -q "git+https://github.com/zijcheng/plug-medical-tools"
```

Or open the [notebook](notebooks/quickstart_colab.ipynb) with the badge above. Linux follows the macOS steps.

### MedGemma 2

```bash
pip install -e ".[medgemma]"
hf auth login                         # once, after accepting the model's terms on its Hugging Face page
python examples/03_medgemma.py
```

The model runs on the best device the machine has. Nothing is assumed: a machine without a GPU gets the CPU.

| Machine | Device | Weights loaded as |
|---|---|---|
| NVIDIA card | `cuda` | bfloat16 |
| Mac with Apple silicon | `mps` | bfloat16 where this macOS and torch compute in it, otherwise float32 |
| No GPU | `cpu` | float32 (slow, and twice the memory) |

`MedGemma(device='cpu')`, or `MEDGEMMA_TOOLS_DEVICE=cpu` in the environment, chooses by hand. Your own PyTorch tools
follow the same order.

MedGemma 2 E4B is a 16 GB download. Measured with this package on an NVIDIA RTX A6000 under Linux, it took 15.4 GiB
of GPU memory at its peak and 30 to 50 seconds a case. It has been run only on NVIDIA cards of 40 GB and more. The Mac
and Windows paths are covered by tests that stand in for those machines; the model itself has not been run there.

## Your model as a tool

| You have | You write |
|---|---|
| A function | `@medical_tool(name=..., description=..., labels=[...])` above it |
| A PyTorch network | `ClassifierTool.from_torch(network, name=..., description=..., labels=[...], preprocess=...)` |
| Weights and a loader | A YAML card, then `tool_from_card('tool.yaml')` ([example](examples/card/tool.yaml)) |

A tool returns `[labels]` for one deterministic pass, or `[passes, labels]` for a Bayesian model. From several passes
it reports a 95 % interval. Four ways to get them from a PyTorch network (`GaussianWeights` is in
`medgemma_tools.torch_tools`):

| | |
|---|---|
| `samples=20, mc_dropout=True` | Monte Carlo dropout |
| `GaussianWeights(network, std)` | A Gaussian over the weights: variational continual learning, Laplace, SWAG |
| A list of networks | An ensemble |
| `samples=20` alone | A network that samples by itself in `forward` |

`labels` names every output of the network; `exclude=['No Finding']` leaves out those that are no findings.
`input='ecg'` makes a tool read `case['ecg']` instead of the image. Several tools go in one list,
`Agent(MedGemma(), [chest_tool, ecg_tool])`, and a case then goes out as a whole or not at all.

## Limits and the guard

`calibrate` sets two limits per finding on validation cases. A finding is **absent** at or below the lower limit and
**present** at or above the upper one; in between, **a doctor reads**. For a Bayesian tool the whole 95 % interval has
to lie on one side. The limits are taken only where the two errors are shown to stay within what you allow: `missed`
(cases with the finding reported as absent) and `false_alarm` (cases without it reported as present).

- The **guard** lets a case out only when the model's decision and the limits agree. The model can add referrals; it
  cannot remove one.
- Limits belong to **one version of the weights**. After further training they are refused; calibrate again.
- **Without limits** a tool still runs, for trying things out. Its findings then go out on the model's word alone,
  and the result says so.

The limits hold for cases like the validation cases. They promise nothing for another hospital, scanner or
population, and which errors are acceptable is a clinical decision: 5 % is a placeholder.

## Results

`agent.run(image)` returns a dict: `action` (`'report'` or `'refer'`), `findings_present`, `findings_absent`, `why`
(the guard's reason), `findings` (per finding: probability, interval, limits, verdict), and the whole conversation.
`show(result, image=image)` draws it as a card in a notebook, in light or dark as the system is, and prints it as
text in a terminal. `result_card(result)` gives the card as HTML for a page of your own.

## On a phone

The phone as screen and camera, the pipeline unchanged on your machine:

```bash
python examples/card/make_cases.py        # the example tool: made-up images and a small trained network
medgemma-tools calibrate examples/card/tool.yaml --cases examples/card/cases/validation.csv
medgemma-tools phone --tool examples/card/tool.yaml --llm mock
```

Leave out `--llm mock` to run MedGemma 2, and put a card of your own in the place of the example. It prints an
address. Open it on a phone in the same network as the machine (the same Wi-Fi), choose or take a picture, and the page
shows the result card when the agent has read it: MedGemma 2 calls the tool and decides, the guard has the last word,
as with `medgemma-tools run`. From Python: `from medgemma_tools.phone import serve`, then
`serve(Agent(MedGemma(), [classify_pneumonia]))`.

- **The image goes from the phone to your machine and no further.** It is held in memory, never written to a file,
  and dropped when it has been read. Within the network it travels without https: use a network you trust.
- **The key in the address is the only lock.** A new one is made at every start; `--key` keeps one. A case and its
  result are forgotten an hour after the image came.
- **One image is read at a time**, in the order they came. The page waits and draws itself anew.
- **The first start** may bring a question from macOS or Windows whether Python may accept connections. Allow it, or
  the phone cannot reach the page.

It needs nothing beyond the package. It has been run with the stand-in model and a browser the size of a phone, not
yet with MedGemma 2 behind it or from a phone.

## From Claude, on a phone

The same tools and the same guard with Claude in the place of MedGemma: the Claude app on a phone, the desktop app or
claude.ai calls your classifier through a connector (an MCP server).

```bash
pip install -e ".[mcp]"
medgemma-tools serve --tool tool.yaml --public-url https://the-address-of-your-machine
```

`tool.yaml` is a card of yours, [calibrated](#command-line). From Python: `from medgemma_tools.mcp_server import serve`,
then `serve([classify_pneumonia], public_url=...)`.

1. **An address on the internet.** Claude's servers call the connector, not the phone, so your machine needs an
   address they can reach, over https: a tunnel to it (`cloudflared tunnel --url http://localhost:8000`, ngrok), or a
   host that has one. Start the tunnel first and give its address to `--public-url`.
2. **The connector.** `serve` prints its address. Add it to Claude as a custom connector on claude.ai or in the
   desktop app (Settings, Connectors); the phone app then has it too.
3. **A case.** Ask Claude to read an image. A button appears in the conversation: choose the image, and Claude calls
   the tool and hands in its decision. The result card appears in the conversation too. Where the app draws no button,
   Claude gives you the address of a page that does the same.

Claude gets three kinds of tool: `new_case`, yours, and `submit_decision`.

- **The image goes through the button, not the attachment.** An image attached in the chat does not reach a tool:
  Claude hands attachments only to connectors of its directory, not to one you add by its address. From the button it
  goes to your server and no further: Claude is told the numbers, not shown the picture. It is held in memory, never
  written to a file, and dropped when the case is decided. `--show-image` sends Claude a copy to look at, as the agent
  shows MedGemma the image; the picture then leaves your machine.
- **The guard is the agent's.** A case goes out only when Claude's decision and the limits agree. The first decision
  on a case is final, and a tool asked twice gives its first answer again, so asking again changes nothing.
- **The key in the address is the only lock.** Whoever has the connector's address can run the tools. A new key is
  made at every start; set `MEDGEMMA_TOOLS_MCP_KEY` (16 characters or more) to keep one. A case and its page are
  forgotten an hour after the case began.
- **What Claude writes in the chat is Claude's.** The server decides what `submit_decision` returns and what the page
  shows, and that is the outcome that counts.

It has been run against the MCP client of the `mcp` package, and the button and the card against the host side of the
MCP Apps library in a browser the size of a phone; not yet from the Claude apps themselves. It needs Python 3.10 or
newer and version 2 of `mcp`.

## Command line

```bash
python examples/card/make_cases.py        # made-up images, tables of cases and a small trained network
medgemma-tools calibrate examples/card/tool.yaml --cases examples/card/cases/validation.csv
medgemma-tools run       --tool examples/card/tool.yaml --image examples/card/cases/images/test_0.png --llm mock
medgemma-tools evaluate  --tool examples/card/tool.yaml --cases examples/card/cases/test.csv --out results.jsonl --llm mock
```

Leave out `--llm mock` to run MedGemma 2. `medgemma-tools phone` and `medgemma-tools serve` are above
([on a phone](#on-a-phone), [from Claude](#from-claude-on-a-phone)), and `medgemma-tools --help` lists the rest.

## Examples

| | |
|---|---|
| [`notebooks/quickstart_colab.ipynb`](notebooks/quickstart_colab.ipynb) | The three steps in Colab, with result cards; then MedGemma 2 on a GPU |
| [`examples/01_quickstart.py`](examples/01_quickstart.py) | The three steps on any machine, in seconds |
| [`examples/02_pytorch_bayesian.py`](examples/02_pytorch_bayesian.py) | A PyTorch network with Monte Carlo dropout; limits after further training |
| [`examples/03_medgemma.py`](examples/03_medgemma.py) | MedGemma 2 itself |
| [`examples/card/`](examples/card) | A tool described in YAML, for the command line |

## Tests

```bash
pip install -e ".[test,torch,mcp]"   # leave out mcp on Python 3.9: its tests are then skipped
pytest                          # offline, on a CPU
pytest -m "not mutation"        # the quick part
```

Expected results are worked out by hand in the tests' comments. The `mutation` tests break the code one piece at a
time and require the suite to notice.

## Licence

MIT, see [LICENSE](LICENSE). MedGemma 2 has terms of its own. This repository holds no model weights and no
patients' data.
