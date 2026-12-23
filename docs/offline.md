# On the phone itself, without a network

[plug-medical-tools](../README.md). The commands here need [the package](../README.md#install-the-package), in its folder; the app for a
laptop does not bring them.

The classifier and its validated rule as a web app: the phone runs the network itself, and after the first visit it
needs neither a network nor your machine. Nothing is taken from an app store. MedGemma 2 is not part of it (it is too
large for a phone's browser): the validated rule alone decides, so a case is reported only when every finding is inside
its limits, and every other case is referred to a doctor. What MedGemma 2 writes about a case is on the page of
`medgemma-tools phone`, [above](phone.md). A tool that marks lesions is no part of it either: its marks are for a model that
looks at them, and `medgemma-tools offline` says so to its card.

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
  segmentation), images that are not 8-bit PNG or JPEG, the [check for images of another kind](../README.md#images-of-another-kind),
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
