# A fundus photograph as a case

A Bayesian DINOv2 ViT-B/14 that reads one colour photograph of the retina for diabetic retinopathy, moderate or worse.
Every pass draws all 86 million weights; 30 passes give the 95 % interval. The draws are the same 30 for every photograph,
so one that is read twice on the same machine gets the same numbers.

**The weights are not in this repository.** The files here show what such a tool needs, and run it for whoever has the
weights: a folder with `weights_s3.pt` and `limits.json`.

```bash
pip install -e ".[fundus]"
export FUNDUS_DR=/the/folder/of/the/weights        # Windows (PowerShell): $env:FUNDUS_DR = "C:\the\folder"
python examples/fundus/limits.py                    # once: the limits that came with the weights, as this package reads them
medgemma-tools known examples/fundus/tool.yaml --images /a/folder/of/fundus/photographs      # once: what the classifier knows, one photograph each of 100 people or more that it was not trained on
medgemma-tools phone --tool examples/fundus/tool.yaml --llm mock
```

Leave out `--llm mock` to run MedGemma 2, once [it is installed](../../README.md#medgemma-2), and add `--online` for an
address on the internet ([On a phone](../../docs/phone.md)). One command does both on a machine with 16 GB (macOS,
Linux):

```bash
sh examples/fundus/online.sh                       # needs llama.cpp and cloudflared; Ctrl-C ends the page and the model
```

| | |
|---|---|
| [`tool.yaml`](tool.yaml) | The card |
| [`fundus.py`](fundus.py) | The loader, and the preparation of an image: the crop to the round field, then the sizes the network was trained on |
| [`fundus_crop.py`](fundus_crop.py) | The crop. **For non-commercial use only** ([why](#licence-of-the-crop)) |
| [`limits.py`](limits.py) | Copies the limits that came with the weights. It refuses them where the file name of the weights, the passes, the finding or the allowed errors are others than the card's |
| [`online.sh`](online.sh) | Starts [MedGemma 2 with 4 bits a weight](../../README.md#medgemma-2), then the page at an address on the internet |

## What a result says

- **A report from two readers.** MedGemma 2 looks at the photograph first and notes the lesions it sees and where
  (`signs` and `questions` in the card). Then the network reads the same photograph and gives the mean and the variance of its
  30 passes. MedGemma weighs both and writes the report ([how](../../README.md#the-report)). Haemorrhages it saw clearly send
  the photograph to a doctor, whatever the network says; microaneurysms or drusen alone do not.
- **One disease only.** "Reported: nothing found" means: no moderate or worse diabetic retinopathy. An eye with another
  disease, such as macular degeneration, can get the same answer.
- **The limits hold for photographs like those of the validation, prepared in the same way.** `fundus.py` repeats that
  preparation from its description. Where the original photographs of the validation are, set the limits through this
  card, which replaces the copied ones: `medgemma-tools calibrate examples/fundus/tool.yaml --cases validation.csv`. If
  they are on another kind of machine than the one that will read the cases, say on an NVIDIA card and not on a Mac, take
  the line `seed` off the card on both: the same seed draws other weights there, and its limits are refused here.
- **Any picture gets numbers**, and the uncertainty of the weights does not reliably notice that it shows no eye: 3 of 24
  pictures of other things came back as free of the disease. That is what the step `known` above is for ([Images of
  another kind](../../README.md#images-of-another-kind)). With 1,094 photographs of 828 people as the known ones it stopped
  all 24, and with them 7 of 459 photographs of eyes from another hospital
  ([Castillo Benítez et al. 2021](https://zenodo.org/records/4647952)). It is no check of quality: most photographs that
  were too dark or half covered passed.

## Licence of the crop

`fundus_crop.py` repeats step M0 of [AutoMorph](https://github.com/rmaphoh/AutoMorph) (Zhou et al. 2022; Apache License
2.0, [a copy](AUTOMORPH_LICENSE)), which took it from [EyeQ](https://github.com/HzFu/EyeQ) (Fu et al. 2019). EyeQ's code is
under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): for non-commercial use only, and its authors
want to be asked before any commercial use. So this file is under the same terms. The other files here are under the MIT
licence of the repository.
