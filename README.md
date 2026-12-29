# plug-medical-tools

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zijcheng/plug-medical-tools/blob/main/notebooks/quickstart_colab.ipynb)

**Your classifier, a tool that marks lesions, and [MedGemma 2](https://huggingface.co/google/medgemma-2-E4B-it), in one app on your own laptop.**
For every image one decision: the result goes out as it is, or a doctor reads it.

[Install the app](#install-the-app) · [How a case goes](#how-a-case-goes) · [Three steps in Python](#three-steps-in-python) · [All pages](#all-pages)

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
| **Remove** | [one line](docs/app.md#remove-the-app). Everything lies in one folder, but for the icon |


Your images stay on your laptop, it costs nothing, and it needs no account. What it fetches, where it has been run, how to put your own classifier in and how to
remove it: [the app](docs/app.md).

## How a case goes

1. **MedGemma looks at the image**, before any number is known, and notes what it sees and where.
2. **The classifier reads the same image** several times, each time a little differently (a Bayesian network), and gives the mean
   as a probability, with a 95 % interval, and the variance where its card asks for it.
3. **MedGemma weighs both**, with the image still in front of it.
4. **It writes [the report](docs/results.md#the-report)**: what it saw, what was measured, and what follows from both.

**In the app MedGemma decides.** It is told the probability, its interval and its variance, and no threshold. How often that decision is right has not been
measured. A doctor reads the image where MedGemma asks for one or hands in no valid decision, where the image is unlike all those the classifier knows, and where
MedGemma saw a sign clearly and then calls the disease absent.

**On the command line and in Python a fixed rule has the last word**, unless `Agent(..., model_decides=True)` says otherwise: a result goes out only when the whole
interval lies on one side of [limits](docs/limits.md) set on validation cases, and when MedGemma agrees.

**With a network that marks lesions** MedGemma, in the app, first looks and reads the classifier's numbers, and then decides itself whether to ask for the marks; no
threshold decides for it. In Python and on the command line the marks come first, unless `triage_first=True` (`--triage-first`) asks for the app's order. The marks
show where to look and decide nothing: [a tool that marks where to look](docs/tools.md#a-tool-that-marks-where-to-look).

A practice picture takes about two minutes on a Mac with an M3 chip, and six to seven on a PC with four processors and no graphics card. An older laptop, or an
image with more to describe, takes longer. The workflow follows ideas of [MedRAX](https://arxiv.org/abs/2502.02673) and
[MedAgent-Pro](https://arxiv.org/abs/2503.18968).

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

## All pages

| | |
|---|---|
| [The app](docs/app.md) | what it does with your images, your own classifier in it, how to remove it |
| [The package](docs/install.md) | install it on macOS, Windows, Linux or Colab; MedGemma 2 and the machines it runs on; the command line |
| [Your model as a tool](docs/tools.md) | a function, a PyTorch network, a card; networks that mark lesions |
| [Limits and the guard](docs/limits.md) | when a case may go out without a doctor; images of another kind |
| [Results and the report](docs/results.md) | what a case gives back, and how the report is written |
| [On a phone](docs/phone.md) | the phone as screen and camera, your computer does the work: in the same network, or from anywhere |
| [From Claude](docs/claude.md) | Claude in the place of MedGemma calls your classifier |
| [On the phone itself](docs/offline.md) | your classifier alone, without a network and without MedGemma |

## Examples

| | |
|---|---|
| [`notebooks/quickstart_colab.ipynb`](notebooks/quickstart_colab.ipynb) | The three steps in Colab, with result cards; then MedGemma 2 on a GPU |
| [`examples/01_quickstart.py`](examples/01_quickstart.py) | The three steps on any machine, in seconds |
| [`examples/02_pytorch_bayesian.py`](examples/02_pytorch_bayesian.py) | A PyTorch network with Monte Carlo dropout; limits after further training |
| [`examples/03_medgemma.py`](examples/03_medgemma.py) | MedGemma 2 itself |
| [`examples/card/`](examples/card) | A tool described in YAML, for the command line |
| [`examples/fundus/`](examples/fundus) | A real one: networks that mark retinal lesions in fundus photographs, with the preparation of their images |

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
