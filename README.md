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
python -m pip install --upgrade pip   # the one that comes with macOS is too old for the next line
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

This needs Python 3.11 or newer, because the `transformers` it asks for does. The way with llama.cpp, further down, does not.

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
and Windows paths are covered by tests that stand in for those machines; the full model has not been run there.

**On a machine with less memory**, such as a Mac with 16 GB, a build with 4 bits a weight takes its place: a 6.6 GB
download, run by [llama.cpp](https://github.com/ggml-org/llama.cpp) (macOS: `brew install llama.cpp`). Start it in one
terminal and leave it running:

```bash
llama-server -hf ggml-org/medgemma-2-E4B-it-GGUF:Q4_K_M --image-min-tokens 1120 --image-max-tokens 1120 --reasoning on --reasoning-budget 512 -np 1 -c 12288 -cram 0 --cors-origins localhost --port 8080
```

In another terminal, name it to `medgemma-tools run`, `evaluate` or `phone`:

```bash
medgemma-tools phone --tool tool.yaml --llm server --url http://127.0.0.1:8080/v1 --model medgemma-2-E4B-it
```

- On a Mac with an M3 and 16 GB, on battery in Low Power Mode, a case took 1.5 to 2.5 minutes.
- llama.cpp gives an image 280 tokens unless told otherwise; MedGemma 2 was trained with 1120.
- The reasoning ends after 512 tokens, because now and then it runs in a circle.
- `--cors-origins localhost` keeps the web pages open in your browser away from the model.
- **The compressed model is not the full one.** In its makers' test it chose another next word in 7 of 100 places. Here it
  now and then put a finding into both lists of its decision, "present" and "absent", which is no decision and refers the
  case. `--second-try`, for the same three commands, tells the model once what is wrong; the guard has the last word all the
  same.

## Your model as a tool

| You have | You write |
|---|---|
| A function | `@medical_tool(name=..., description=..., labels=[...])` above it |
| A PyTorch network | `ClassifierTool.from_torch(network, name=..., description=..., labels=[...], preprocess=..., version='stage 3')` |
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
- Limits belong to **one version of the weights**. After further training they are refused; calibrate again. A card knows
  its weights by the checksum of their file. In code, `version` names them: give every stage a name of its own.
- **Without limits** a tool still runs, for trying things out. Its findings then go out on the model's word alone,
  and the result says so.
- **The same image, the same numbers.** A Bayesian tool draws new weights at every reading, so a case near a limit can
  come out differently the second time. With `seed: 0` on the card, or `seed=0` in `from_torch`, it draws the same ones
  for every case. Take any number, and never the one that scores best. Choose it before `calibrate`: limits made without
  it are refused. From the same number an NVIDIA card, a Mac's GPU and a CPU draw different weights, so limits set on one
  of them are refused on another: calibrate on the kind of machine that will read the cases, or leave `seed` out. What the
  model writes can still differ: it is told the number of the case, and every upload is a case of its own.
- **Interval or probability?** `calibrate` sets limits for both, at the same allowed errors, and prints how many of the
  validation cases each decides without a doctor: for each finding, and for all of them in one case, because a case goes
  out as a whole. The interval is used unless the card says `by: probability`. If the averaged probability is right, no
  other rule decides more cases at the same errors: passes that disagree draw it towards the middle, so the uncertainty
  is in it already. Picking the rule with the better share on these same cases can double the chance (5 %) that a limit
  is wrong.

The limits hold for cases like the validation cases. They promise nothing for another hospital, scanner or
population, and which errors are acceptable is a clinical decision: 5 % is a placeholder.

### Images of another kind

A network answers every image, also one that shows nothing it was trained on, and the uncertainty of its weights does not
reliably notice: the passes can agree on a picture of anything. So show the tool images of the kind it is for, one for
each of a few hundred people (100 at least), such as its validation images. Nobody has to say what is on them:

```bash
medgemma-tools known tool.yaml --images folder
```

From then on it refers every case that is unlike all of them, whatever its probability, and about 1 % of the usual ones
with it (`--refused`).

- **It stops most pictures of other things, not all**, and the more people it has seen, the fewer pass. It is no check of
  quality: an image of the right kind that is too dark or cut off can pass. And it sees no more than the network does: to
  the small one of `examples/card`, some empty grey pictures look like an image it knows.
- **Not the images it was trained on.** The network has fitted those, and new ones lie further out: in a small test 9 to
  24 % of the usual images were then refused, not 1 %.
- **Where a person has several images, say so**: `--cases table.csv` with the columns `image` and `person`. A folder counts
  every image as another person's; the images of one would vouch for each other, and most new people would be refused.
- **Limits set before still hold**, because the check only adds referrals.
- It measures how far a case lies from its nearest known one in what the last layer of the network reads
  ([deep nearest neighbours](https://arxiv.org/abs/2204.06507)), so it needs a PyTorch network, and like the limits it
  belongs to one version of the weights. Those numbers are kept beside the card, in `tool.known.npz`; the images are not.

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
as with `medgemma-tools run`. Under the card stands everything the model wrote, turn by turn: its reasoning, its
text, each call with its arguments, what each tool answered, and every turn word for word. From Python: `from medgemma_tools.phone import serve`, then
`serve(Agent(MedGemma(), [classify_pneumonia]))`.

- **The image goes from the phone to your machine and no further** (online it takes [another way](#online-from-any-network)).
  It is held in memory, never written to a file, and dropped when it has been read. A small copy for the result card
  (112 pixels) and what the model wrote stay until the case is forgotten. Within the network it travels without https:
  use a network you trust.
- **The key in the address is the only lock.** A new one is made at every start; `--key` keeps one. A case and its
  result are forgotten an hour after the image came.
- **One image is read at a time**, in the order they came. The page shows what the model has written so far, and the
  result when it is there.
- **The first start** may bring a question from macOS or Windows whether Python may accept connections. Allow it, or
  the phone cannot reach the page.
- **The stand-in model writes two lines, not a reading.** With `--llm mock` the page shows what a model would be
  shown and answered, but only MedGemma 2 looks at the image and reasons about it.
- **An image of another kind than the tool was trained on** gets numbers all the same, and they mean nothing. Its passes
  may scatter or agree, so the interval is no reliable warning. [Show the tool the images it
  knows](#images-of-another-kind), and it refers most of the others.

It needs nothing beyond the package. With `pip install -e ".[phone]"` the terminal also shows the address as a code for
the phone's camera, which saves typing it. It has been run with MedGemma 2 behind it (the build with 4 bits a weight, on
a Mac), near by and online, in a browser the size of a phone, and its page has been opened on an iPhone.

### Online, from any network

```bash
medgemma-tools phone --tool examples/card/tool.yaml --llm mock --online
```

The same page at an address on the internet, over https, for a phone anywhere. A quick tunnel of Cloudflare leads from
that address to your machine. The program `cloudflared` opens it, without an account and without a change to your router
(macOS: `brew install cloudflared`; [other systems](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/)).

- **The image passes through Cloudflare**, where it is in the clear between two stretches of https. The page says so
  before an image is chosen. For the images of patients, ask first whoever answers for them.
- **Whoever has the address can use the tools.** Online the key in it has 24 letters, and your machine answers the tunnel
  alone, not its own network.
- **The address lasts as long as the command runs**; the next start brings another one, and Cloudflare promises nothing
  about how long such a tunnel stays up. An address that stays needs a tunnel or a host of your own, which leads to
  `http://127.0.0.1:8000` on your machine (`--port` for another number): `--public-url https://eyes.example.org --key ...`
  in the place of `--online`, with a key of 16 characters or more.
- **Your machine does the work, so it has to stay awake.** On a Mac: `caffeinate -i medgemma-tools phone ...`, and leave
  the lid open.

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

## On the phone itself, without a network

The classifier and its validated rule as a web app: the phone runs the network itself, and after the first visit it
needs neither a network nor your machine. Nothing is taken from an app store. MedGemma 2 is not part of it (it is too
large for a phone's browser): the validated rule alone decides, so a case is reported only when every finding is inside
its limits, and every other case is referred to a doctor. What MedGemma 2 writes about a case is on the page of
`medgemma-tools phone`, [above](#on-a-phone).

```bash
pip install -e ".[offline]"
python examples/card/make_cases.py        # the example tool: made-up images and a small trained network
medgemma-tools offline examples/card/tool.yaml --cases examples/card/cases/validation.csv --out app
medgemma-tools offline --out app --serve
```

The first command makes the folder `app`; the second shows it at `http://localhost:8000/`, which is enough to try it in
a browser on the same machine. A phone keeps an app only from an `https` address:

1. While `--serve` runs, give it such an address with a tunnel on the same machine, for example
   `cloudflared tunnel --url http://localhost:8000`.
2. Open the address the tunnel prints in Safari on the iPhone, then Share, **Add to Home Screen**.
3. Open it from the Home Screen once while the tunnel still runs, and wait until the page says "Kept on this device".
   From then on it opens without a network: stop the tunnel and `--serve`.

A card of your own needs one more entry, because Python preprocessing cannot run on a phone. It declares the
preprocessing in the one form the phone can do: scaled to 0..1, resized (antialiased bilinear), then `(x - mean) / std`.

```yaml
offline:
  size: 224                           # the side the network takes, or [height, width]
  colour: rgb                         # rgb or grey
  mean: [0.485, 0.456, 0.406]
  std: [0.229, 0.224, 0.225]
```

What the export does so that the phone gives what your machine gives:

- **The randomness is moved with the network.** Dropout that is left on, and weights that are drawn at every pass
  (`GaussianWeights`, or a posterior kept as a precision next to every weight, as in variational continual learning),
  are written into the ONNX file as random draws. A plain conversion freezes both: every pass then agrees and the
  interval collapses, with no error. The export compares the passes of the file with the passes of the network and
  refuses a file that does not match.
- **The declared preprocessing is checked** against the tool's own on the validation cases; a declaration that gives
  other numbers is refused.
- **The limits are set anew**, on the validation cases run through exactly what the phone runs. They are the app's
  own; the limits of the card are not touched.
- **The phone checks itself** at its first start: made-up images through the whole chain, and the rule and the result
  card on fixed numbers. A phone that computes something else reads nothing.

- **The image stays on the phone.** The page may fetch only its own files and sends nothing.
- **The folder holds the weights.** Whoever can open its address can copy them: a tunnel's address is public for as
  long as the tunnel runs. No validation image goes into the folder.
- **What the phone cannot do:** anything before the network other than the declared steps (a crop to the organ, a
  segmentation), images that are not 8-bit PNG or JPEG, the [check for images of another kind](#images-of-another-kind),
  and the same draws for every case (`seed`). A JPEG is decoded by the phone's own decoder, whose pixels
  can differ from your machine's by a grey level or two.
- **Size and speed** are those of the network: the folder is the ONNX file (in parts of 32 MB where it is larger)
  plus 15 MB for the runtime ([onnxruntime-web](https://www.npmjs.com/package/onnxruntime-web), fetched from the npm
  registry at the export and checked against its checksum; `--runtime` takes a copy where the machine has no network).
  Every pass is one run of the network on the phone's processor. A network with drawn weights is twice its size (a mean
  and a spread per weight) and needs several times that in memory.
- **A large network may be too much for a phone.** A ViT-B/14 with a Gaussian over each of its 86 million weights
  (random weights, to measure) made a folder of 700 MB; a desktop browser kept it, opened it without a network and
  took 3 s a pass, but used 2.5 GB of memory and more, which a phone's browser does not give a page.
- **The export takes its time on a large network**: it runs every validation case through the ONNX file, with
  onnxruntime on this machine (on an NVIDIA card where `onnxruntime-gpu` is installed; that path has not been run).

It has been run with small networks (dropout, drawn weights, an ensemble) in a browser the size of a phone, with the
network cut after the first visit, and with the ViT-B/14 above in the same browser on a computer; not yet on an iPhone.
From Python: `from medgemma_tools.offline import export`.

## Command line

```bash
python examples/card/make_cases.py        # made-up images, tables of cases and a small trained network
medgemma-tools calibrate examples/card/tool.yaml --cases examples/card/cases/validation.csv
medgemma-tools known     examples/card/tool.yaml --cases examples/card/cases/validation.csv
medgemma-tools run       --tool examples/card/tool.yaml --image examples/card/cases/images/test_0.png --llm mock
medgemma-tools evaluate  --tool examples/card/tool.yaml --cases examples/card/cases/test.csv --out results.jsonl --llm mock
```

Leave out `--llm mock` to run MedGemma 2. `medgemma-tools phone`, `medgemma-tools serve` and `medgemma-tools offline`
are above ([on a phone](#on-a-phone), [from Claude](#from-claude-on-a-phone),
[on the phone itself](#on-the-phone-itself-without-a-network)), and `medgemma-tools --help` lists the rest.

## Examples

| | |
|---|---|
| [`notebooks/quickstart_colab.ipynb`](notebooks/quickstart_colab.ipynb) | The three steps in Colab, with result cards; then MedGemma 2 on a GPU |
| [`examples/01_quickstart.py`](examples/01_quickstart.py) | The three steps on any machine, in seconds |
| [`examples/02_pytorch_bayesian.py`](examples/02_pytorch_bayesian.py) | A PyTorch network with Monte Carlo dropout; limits after further training |
| [`examples/03_medgemma.py`](examples/03_medgemma.py) | MedGemma 2 itself |
| [`examples/card/`](examples/card) | A tool described in YAML, for the command line |
| [`examples/fundus/`](examples/fundus) | A real one: a Bayesian ViT-B/14 for fundus photographs, with the preparation of its images (its weights are not public) |

## Tests

```bash
pip install -e ".[test,torch,mcp,offline,fundus,phone]"   # leave out mcp and offline on Python 3.9: their tests are then skipped
pytest                          # offline, on a CPU
pytest -m "not mutation"        # the quick part
```

Expected results are worked out by hand in the tests' comments. The `mutation` tests break the code one piece at a
time and require the suite to notice.

## Licence

MIT, see [LICENSE](LICENSE), with one exception: [`examples/fundus/fundus_crop.py`](examples/fundus/fundus_crop.py) follows
code that is for non-commercial use only, and so is it (CC BY-NC-SA 4.0). MedGemma 2 has terms of its own. This
repository holds no model weights and no patients' data.
