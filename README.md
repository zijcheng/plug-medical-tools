# plug-medical-tools

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zijcheng/plug-medical-tools/blob/main/notebooks/quickstart_colab.ipynb)

**[MedGemma 2](https://huggingface.co/google/medgemma-2-E4B-it), a selective binary lesion localizer, and your own calibrated Bayesian classifier, in one app on your own laptop.**
In a **MedRAX-style triage-first workflow** (inspired by [MedRAX](https://arxiv.org/abs/2502.02673) and [MedAgent-Pro](https://arxiv.org/abs/2503.18968)), the Bayesian classifier measures the image (probability mean and 95 % credible interval) first; MedGemma 2 then inspects the image and classifier output and decides itself whether to call a public MIT-licensed pretrained binary lesion localizer to outline suspicious regions (no hardcoded localization threshold). At the end it decides one thing: **the result goes out as it is**, or **a doctor reads the image**.

> Research software. Not a medical device, and not for use in the care of patients.

<p align="center"><img src="docs/app.png" width="860" alt="The two pages of the app. Left: a button to choose an image, and three practice pictures to try. Right: the report on one of them, with what MedGemma saw, what the classifier measured, and what follows"></p>

## Install the app

One line. It fetches everything, makes an icon, and opens the page in your browser.

**Mac with an Apple chip, or Linux.** Open the Terminal (on a Mac: press ⌘ and the space bar, type `Terminal`, press Return).
Copy this line with the button at its right end, paste it there and press Return:

```bash
curl -fsSL https://raw.githubusercontent.com/zijcheng/plug-medical-tools/main/install.sh | sh
```

A newer Mac may answer *Possible malware, Paste blocked*. It says so of any line from a web page when the Terminal is
rarely used ([Apple](https://support.apple.com/en-us/127377)). [`install.sh`](install.sh) is there to be read first; if you
trust it, press **Paste Anyway**.

**Windows 10 or 11.** Open PowerShell (press Start, type `PowerShell`, press Enter). Copy this line, paste it there and press Enter:

```powershell
irm https://raw.githubusercontent.com/zijcheng/plug-medical-tools/main/install.ps1 | iex
```

| | |
|---|---|
| **It needs** | 16 GB of memory, 9 GB of free room, and a Mac with an Apple chip (M1 or newer) and macOS 14 or newer, or a PC with an Intel or AMD chip. Windows also needs Microsoft's Visual C++ runtime; most PCs have it, and the install says where it is if yours has not |
| **It takes** | a download of 7 GB, nearly all of it MedGemma 2: 6 minutes at 20 MB/s. If it breaks off, the same line goes on from there |
| **Start** | the icon **Plug Medical Tools**. On a Mac: press ⌘ and the space bar, type `Plug`, press Return |
| **Update** | **Update** at the foot of the first page, or the same line again. It takes less than a minute |
| **End** | **Quit** at the foot of the first page |
| **Remove** | [one line](#remove-the-app). Everything lies in one folder, but for the icon |

- **Your images stay on your laptop.** The page and MedGemma answer this laptop alone, and no image is sent anywhere or written to
  a file. It works without the internet once it is installed.
- **A report is kept for an hour**, or until Quit or Update. Print the page to keep it.
- **It costs nothing and asks for no password and no account.**
- **You can read what it does before you run it:** [`install.sh`](install.sh), [`install.ps1`](install.ps1), and
  [`install.py`](src/medgemma_tools/install.py), which does the work. MedGemma 2, llama.cpp and uv come in fixed versions and are
  checked against their checksums; the Python packages come in the versions of [`laptop.txt`](laptop.txt).
- **MedGemma 2 is Google's**, under [terms of its own](https://developers.google.com/health-ai-developer-foundations/terms).
  Installing it means that you accept them.
- **Where it has been run:** on one Mac with an Apple chip and 16 GB, and on GitHub's machines with Windows Server 2025 and
  Ubuntu 26.04, each from this line to a report of MedGemma 2 and an update. Not yet on somebody's own PC. If it fails, please
  [say so](https://github.com/zijcheng/plug-medical-tools/issues), with the last lines it wrote.

### The classifier in it

The app comes with a **practice classifier**: it finds a brighter square in grey noise and knows nothing of medicine. Three
pictures on its page are there to try: one with a clear square, one without, and one that is hard to tell. Another classifier
takes its place:

**Your own.** Describe it in [a card](#your-model-as-a-tool), [set its limits](#limits-and-the-guard), and name the card once; the
app keeps it. The app takes from the limits file how the probabilities are recalibrated, and applies no limit.

```bash
~/.medgemma-tools/venv/bin/medgemma-tools app --tool my_classifier/tool.yaml
```

In PowerShell: `& "$env:LOCALAPPDATA\medgemma-tools\venv\Scripts\medgemma-tools.exe" app --tool my_classifier\tool.yaml`

PyTorch is there already. Another package it needs is added with
`~/.medgemma-tools/uv pip install --python ~/.medgemma-tools/venv NAME`, in PowerShell with
`& "$env:LOCALAPPDATA\medgemma-tools\uv.exe" pip install --python "$env:LOCALAPPDATA\medgemma-tools\venv" NAME`.

**The eye classifier and pretrained binary lesion localizer** of [`examples/fundus`](examples/fundus). It looks at photographs of the retina for one disease, diabetic
retinopathy, moderate or worse, and is for non-commercial use only. Beside it comes a public MIT-licensed **pretrained binary fundus lesion localizer**
([`lesions.yaml`](examples/fundus/lesions.yaml), using [`ClementP/fundus-lesions-segmentation-unet_seresnext50_32x4d`](https://huggingface.co/ClementP/fundus-lesions-segmentation-unet_seresnext50_32x4d), downloaded automatically during install/Update) that outlines suspicious lesion regions to guide MedGemma 2 where to look whenever the Bayesian classifier flags a case as positive or uncertain (and is skipped on clearly normal eyes). Optional 4-class continual-learning cards ([`lesions_bayesian.yaml`](examples/fundus/lesions_bayesian.yaml), [`lesions_deterministic.yaml`](examples/fundus/lesions_deterministic.yaml)) are also included. The classifier weights are not public. Whoever may read
them names the place on Hugging Face where they are, or a folder, and is asked to sign in (on a Mac it needs macOS 15):

```bash
curl -fsSL https://raw.githubusercontent.com/zijcheng/plug-medical-tools/main/install.sh | sh -s -- --eye OWNER/NAME
```

In PowerShell: `& ([scriptblock]::Create((irm https://raw.githubusercontent.com/zijcheng/plug-medical-tools/main/install.ps1))) --eye OWNER/NAME`

The app remembers that `--eye` source so future clicks on **Update** (or re-runs of the install line) automatically fetch updated classifier and segmentator weights while you remain signed in. If you installed before the lesion segmentator was added, run the `--eye OWNER/NAME` line once to pull its weights. The sign-in stays on the laptop, where every program of Hugging Face looks for it: `token` and `stored_tokens` in the folder
`.cache/huggingface` in your home folder. Delete both files to end it.

### Remove the app

Press **Quit** first. Then, on a Mac:

```bash
rm -rf ~/.medgemma-tools ~/Applications/"Plug Medical Tools.app"
```

On Linux:

```bash
rm -rf ~/.medgemma-tools ~/.local/share/applications/plug-medical-tools.desktop
```

On Windows, in PowerShell:

```powershell
Remove-Item -Recurse -Force "$env:LOCALAPPDATA\medgemma-tools"
'Desktop', 'Programs' | ForEach-Object { Remove-Item (Join-Path ([Environment]::GetFolderPath($_)) 'Plug Medical Tools.lnk') }
```

## How a case goes

1. **MedGemma looks at the image**, before any number is known, and notes what it sees and where.
2. **The classifier reads the same image** several times, each time a little differently (a Bayesian network), and gives the mean
   as a probability, with a 95 % interval, and the variance where its card asks for it.
3. **MedGemma weighs both**, with the image still in front of it.
4. **It writes [the report](#the-report)**: what it saw, what was measured, and what follows from both.

**In the app MedGemma decides.** It is told the probability, its interval and its variance, and no threshold: no limit chooses for it
whether to mark lesions, and none overrules its decision. How often that decision is right has not been measured. A doctor reads the
image where MedGemma asks for one or hands in no valid decision, where the image is unlike all those the classifier knows, and
where MedGemma saw a sign clearly and then calls the disease absent.

On the command line and in Python a fixed rule has the last word, unless `Agent(..., model_decides=True)` says otherwise: a result
goes out only when the whole interval lies on one side of [limits](#limits-and-the-guard) that were set on validation cases, and
when MedGemma agrees. On a Mac with an M3 chip a practice picture takes about two minutes, on a PC with four processors and no graphics
card six to seven. An older laptop, or an image with more to describe, takes longer.

**With a network that marks lesions** the case begins one step earlier. MedGemma asks that network first. It draws a line round
every place where it finds a lesion, and says how certain it is of each. MedGemma then looks at the image with these lines in it,
at the marked places and at the rest, still before the classifier has given a number. The marks show where to look and decide
nothing: [a tool that marks where to look](#a-tool-that-marks-where-to-look).

## Other ways to use it

They need [the package](#install-the-package), in a folder of its own. The app alone does not bring its commands to your terminal.

| | |
|---|---|
| [From Python](#three-steps-in-python) | three steps, in a script or a notebook |
| [On a phone](docs/phone.md) | the phone as screen and camera, your computer does the work: in the same network, or from anywhere |
| [From Claude](docs/claude.md) | Claude in the place of MedGemma calls your classifier |
| [On the phone itself](docs/offline.md) | your classifier alone, without a network and without MedGemma |
| [On the command line](#command-line) | single cases, and whole sets with their scores |

## Three steps in Python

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

## Install the package

For use from Python and on the command line. The app above brings its own copy.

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

- On a Mac with an M3 and 16 GB, on battery in Low Power Mode, a case without [the report](#the-report) took 1.5 to 2.5 minutes.
- llama.cpp gives an image 280 tokens unless told otherwise; MedGemma 2 was trained with 1120.
- The reasoning ends after 512 tokens, because now and then it runs in a circle.
- `--cors-origins localhost` keeps the web pages open in your browser away from the model.
- **The compressed model is not the full one.** In its makers' test it chose another next word in 7 of 100 places. Here it
  now and then put a finding into both lists of its decision, "present" and "absent", which is no decision and refers the
  case. `--second-try`, for the same three commands, tells the model once what is wrong; the guard has the last word all the
  same. With a report it also asks once for the list of lesions, where the model described the image and ended its turn
  before the list.

## Your model as a tool

| You have | You write |
|---|---|
| A function | `@medical_tool(name=..., description=..., labels=[...])` above it |
| A PyTorch network | `ClassifierTool.from_torch(network, name=..., description=..., labels=[...], preprocess=..., version='stage 3')` |
| Weights and a loader | A YAML card, then `tool_from_card('tool.yaml')` ([example](examples/card/tool.yaml)) |
| A network that marks lesions | `SegmentationTool(...)`, or a card with `kinds` ([below](#a-tool-that-marks-where-to-look)) |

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

### A tool that marks where to look

A segmentation network says where lesions are, not whether a disease is there. As a tool it goes first and shows the model where
to look:

```python
from medgemma_tools import Agent, MedGemma, SegmentationTool

mark_lesions = SegmentationTool(my_maps, name='mark_lesions', description='Marks the lesions in one photograph of the retina.',
                                kinds=['haemorrhages', 'hard exudates'],                      # one per map of the network
                                looks={'haemorrhages': 'dark red blots'})                     # how each looks, for the model
result = Agent(MedGemma(), [mark_lesions, classify_retinopathy], report=True).run('eye.png')
```

`my_maps(image)` returns the probability maps of one image: `[kinds, height, width]` for one pass, `[passes, kinds, height, width]`
for a Bayesian network. `SegmentationPredictor(network, prepare, samples=10)` makes that function from a PyTorch network.

- **A mark** is a patch of pixels that touch, where the mean probability of one kind reaches the cut (0.5). The tool tells its kind,
  its place in words, its probability and, from several passes, the 95 % interval of the mark as a whole.
- **The order is fixed.** The model has to call the marking tool before any other. It is then shown the image with a line round
  every mark, and notes what it sees there and elsewhere. Only then is the classifier asked. An image without a mark gets no
  second picture, and the model is told that nothing was marked and that this proves nothing.
- **After the marks, the model reasons before it writes.** A turn in words is otherwise written without reasoning before it.
  Once the marking tool has answered or refused a call, `OpenAIServer` leaves the reasoning on, as before a call: kept from
  it, the compressed MedGemma 2 planned inside its answer ("The user wants me to ...") and ended five of six looks at the
  marks before its list of lesions. With it, five photographs of five came with description, list and report as asked for,
  in 13 to 16 minutes each on 8 processor cores, where they had taken 15 to 22.
- **One marking tool at a time.** The model is shown one image with marks, and what it is asked speaks of one. An `Agent` given
  two marking tools refuses them when it is made.
- **The marks decide nothing.** Such a tool has no finding and no verdict. What goes out without a doctor is decided by the tools
  with limits, the model and the guard. The marks reach the decision through what the model notes at the marked places: a lesion
  it saw clearly there counts like one it found by itself.
- **Certain or possible.** `tool.calibrate` sets one limit per kind on validation images in which people drew the lesions. A mark is
  certain (a full line) when the low end of its interval reaches the limit, and possible (a broken line) otherwise. The limit is
  taken where at most 5 % of the validation images (`false_mark`) can be shown to carry a certain mark of that kind on no drawn
  lesion of it. That holds kind by kind, and for images like those of the validation: with four kinds, more than 5 % of the
  images can carry a false certain mark of one kind or another. It promises nothing about the lesions that get no mark. A
  network that marks overlooks lesions. The limits belong to the level of the intervals they were set on (95 %), and to the cut
  and the smallest mark of that day: what a card does not name of these two, it takes from its limits file.
- **Validation images from several sources.** The bound over all validation images lets a few of them carry a false certain
  mark, and those few may all be of one small clinic, camera or data set. Give `calibrate` the source of every image
  (`sources=[...]`, one name per image): a limit then also keeps every source by itself within the share, as counted on its
  own images (of 11 images: none), the limits file names the sources, and the tool tells the model that nothing is known of
  images from another source. That is a guard and no promise: a few images cannot show a share of 5 %.
- **Limits and the seed.** Limits set with a seed belong to the networks that seed draws on that kind of device, and are refused
  elsewhere, as a classifier's are. Limits set without a seed, with new weights for every validation image, hold on average over
  the draws and are taken with any seed, on every kind of device. A seed gives an image the same marks every time, and lets all
  images share the luck of its networks: the retina marker of [`examples/fundus`](examples/fundus#where-the-lesions-are) made
  17 % fewer marks of one kind with the ten networks one kind of machine drew for a seed than with those of another.

The result holds the marks (`result['marks']`), and `show` and the pages draw the picture. [`examples/fundus`](examples/fundus#where-the-lesions-are)
has a real one, with a card.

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
  quality: an image of the right kind that is too dark or cut off can pass. And it sees no more than the network does: a
  network with few features can take an empty picture for an image it knows.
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

### The report

`Agent(MedGemma(), [tool], report=True)`, `--report` on the command line, and the app and the page for a phone by themselves. The
order of a case is then:

1. **MedGemma looks at the image**, before any tool has spoken, and notes each lesion with its place: clear or possible.
2. **Your classifier reads the same image**, never the notes, and answers with its probability (the mean of the passes),
   their variance and the interval.
3. **MedGemma weighs both**, the image still in front of it, and hands in its decision.
4. **MedGemma writes the report** on the case as it was decided: what it saw, what was measured, what follows from both.

With [a tool that marks where to look](#a-tool-that-marks-where-to-look) the marks come before step 1, and MedGemma's look is
at the image with the marks in it. The report may quote the numbers of the marks, like those of the classifier, and no others.
A whole number without a per cent sign is read as a count there, not as a percentage.

The look comes first because a number pulls what a language model sees: with a wrong result in the prompt, an earlier
MedGemma called 43 % of the eyes without the disease free of it, and 76 % without that result
([arXiv 2509.13234](https://arxiv.org/html/2509.13234)). Two rules hold it to its notes. A lesion it saw clearly while every
tool says absent sends the case to a doctor, also when it gives in to the number later. And the program checks the report: a
number nobody measured, a lesion it had not noted, one it left out, a word on treatment, and that part is written by the
program instead, and says so.

`agent.run` then also returns `seen` (the notes) and `report` (each part with who wrote it). What to look for is up to you:

```python
@medical_tool(name='classify_retinopathy', ..., variance=True,                 # tell the model the variance too
              signs={'haemorrhages': 'dark red blots', 'drusen': 'dull yellow spots'},     # the lesions, each with its look
              questions=['Where are the optic disc and the macula?'],          # what it describes first
              mild=['drusen'])                                                 # may be there although the tool says absent
```

A card has the same four keys. **The lesions are the weak part.** Earlier versions of MedGemma, not trained further, named
very few lesions and places right in photographs of the retina ([arXiv 2605.22414](https://arxiv.org/html/2605.22414)); for
MedGemma 2 nothing is published yet. It overlooks some, and now and then takes the macula for a haemorrhage. That is why its
notes can send a case to a doctor and never keep one from it. A case takes about twice as long as without the report.

## Command line

```bash
python examples/card/make_cases.py        # made-up images, tables of cases and a small trained network
medgemma-tools calibrate examples/card/tool.yaml --cases examples/card/cases/validation.csv
medgemma-tools known     examples/card/tool.yaml --cases examples/card/cases/validation.csv
medgemma-tools run       --tool examples/card/tool.yaml --image examples/card/cases/images/test_0.png --llm mock
medgemma-tools evaluate  --tool examples/card/tool.yaml --cases examples/card/cases/test.csv --out results.jsonl --llm mock
```

Leave out `--llm mock` to run MedGemma 2. `medgemma-tools phone`, `medgemma-tools serve` and `medgemma-tools offline`
have pages of their own ([on a phone](docs/phone.md), [from Claude](docs/claude.md),
[on the phone itself](docs/offline.md)), and `medgemma-tools --help` lists the rest.

## Examples

| | |
|---|---|
| [`notebooks/quickstart_colab.ipynb`](notebooks/quickstart_colab.ipynb) | The three steps in Colab, with result cards; then MedGemma 2 on a GPU |
| [`examples/01_quickstart.py`](examples/01_quickstart.py) | The three steps on any machine, in seconds |
| [`examples/02_pytorch_bayesian.py`](examples/02_pytorch_bayesian.py) | A PyTorch network with Monte Carlo dropout; limits after further training |
| [`examples/03_medgemma.py`](examples/03_medgemma.py) | MedGemma 2 itself |
| [`examples/card/`](examples/card) | A tool described in YAML, for the command line |
| [`examples/fundus/`](examples/fundus) | A real one: a Bayesian ViT-B/14 for fundus photographs and a network that marks the lesions in them, with the preparation of their images (the weights are not public) |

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
