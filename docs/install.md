# The package

[plug-medical-tools](../README.md). For use from Python and on the command line; the app brings its own copy.

## Install the package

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

Or open the [notebook](../notebooks/quickstart_colab.ipynb) with the badge above. Linux follows the macOS steps.

## MedGemma 2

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

- On a Mac with an M3 and 16 GB, on battery in Low Power Mode, a case without [the report](results.md#the-report) took 1.5 to 2.5 minutes.
- llama.cpp gives an image 280 tokens unless told otherwise; MedGemma 2 was trained with 1120.
- The reasoning ends after 512 tokens, because now and then it runs in a circle.
- `--cors-origins localhost` keeps the web pages open in your browser away from the model.
- **The compressed model is not the full one.** In its makers' test it chose another next word in 7 of 100 places. Here it
  now and then put a finding into both lists of its decision, "present" and "absent", which is no decision and refers the
  case. `--second-try`, for the same three commands, tells the model once what is wrong; the guard has the last word all the
  same. With a report it also asks once for the list of lesions, where the model described the image and ended its turn
  before the list.

## Command line

```bash
python examples/card/make_cases.py        # made-up images, tables of cases and a small trained network
medgemma-tools calibrate examples/card/tool.yaml --cases examples/card/cases/validation.csv
medgemma-tools known     examples/card/tool.yaml --cases examples/card/cases/validation.csv
medgemma-tools run       --tool examples/card/tool.yaml --image examples/card/cases/images/test_0.png --llm mock
medgemma-tools evaluate  --tool examples/card/tool.yaml --cases examples/card/cases/test.csv --out results.jsonl --llm mock
```

Leave out `--llm mock` to run MedGemma 2. `medgemma-tools phone`, `medgemma-tools serve` and `medgemma-tools offline`
have pages of their own ([on a phone](phone.md), [from Claude](claude.md),
[on the phone itself](offline.md)), and `medgemma-tools --help` lists the rest.
