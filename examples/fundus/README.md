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
| [`lesions.yaml`](lesions.yaml) | Default **pretrained binary lesion localizer** (`ClementP/fundus-lesions-segmentation-unet_seresnext50_32x4d`, MIT, public): outlines suspicious regions to guide MedGemma 2 under `--triage-first` |
| [`lesions_bayesian.yaml`](lesions_bayesian.yaml) | Optional 4-class continual-learning Bayesian segmentator (10 passes, private weights) |
| [`lesions_deterministic.yaml`](lesions_deterministic.yaml) | Optional 4-class continual-learning deterministic segmentator (1 pass, private weights) |
| [`lesions.py`](lesions.py) | Loaders for both the pretrained binary localizer (`load_pretrained`) and the 4-class continual-learning models (`load`) |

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

## Where the lesions are

By default (`lesions.yaml`), the app uses a public MIT-licensed **pretrained binary fundus lesion localizer**
([`ClementP/fundus-lesions-segmentation-unet_seresnext50_32x4d`](https://huggingface.co/ClementP/fundus-lesions-segmentation-unet_seresnext50_32x4d),
trained on DDR, FGADR, IDRiD, MESSIDOR and Retinal-Lesions at 1,024 × 1,024 with Dice loss, collapsing `1 - p(background)` into a single
binary `"suspicious lesion"` map — 0.728 pooled binary Dice / 0.573 IoU on IDRiD test samples, 0 false blobs on clean normal eyes).
Under the **uncertainty-guided triage-first workflow** (`--triage-first`, enabled by default in `medgemma-tools app` and `online.sh`; inspired by
tool-using agents such as [MedRAX](https://arxiv.org/abs/2502.02673) and [MedAgent-Pro](https://arxiv.org/abs/2503.18968), neither of which prescribes this order),
the Bayesian DR classifier runs first: **clearly normal eyes and out-of-distribution images skip localization completely** (keeping healthy eyes clean and avoiding spurious marks on non-fundus images), while in-distribution positive
or uncertain cases trigger the binary localizer to show MedGemma 2 where to look. The calibrated Bayesian classifier's 95 % credible
interval and safety guard decide whether to report or refer to a doctor.

```bash
export FUNDUS_DR=/the/folder/of/the/weights        # with fundus_lesions_pretrained.safetensors (fetched automatically by install.py)
medgemma-tools phone --tool examples/fundus/lesions.yaml --tool examples/fundus/tool.yaml --triage-first --llm mock
```

`online.sh` and the app (`medgemma-tools app`) pick up `lesions.yaml` automatically whenever `fundus_lesions_pretrained.safetensors` is
present (and `install.py` downloads it automatically from Hugging Face during install or Update with SHA-256 verification).

Optional 4-class continual-learning cards (`lesions_bayesian.yaml` and `lesions_deterministic.yaml`) are also kept below for comparison:

- **The marks decide nothing.** Report or refer stays with the classifier's limits, MedGemma and the guard. A mark tells
  MedGemma where to look; a lesion it then sees clearly there counts like one it found by itself.
- **The network** is a U-Net on a ResNet-34 with 24 million weights. It reads the round field of the photograph at 1,024 x 1,024
  pixels and gives one map per kind of lesion. A mark is a patch of pixels that touch, where the mean probability reaches the
  cut; a patch of fewer pixels than the smallest mark is left out. Both numbers were chosen on the validation photographs and
  come with the limits file. A card may name its own (`cut`, `smallest`); it then takes only limits that were set with them.
- **Trained on one source after the other**, as a hospital's network would be: on 383 photographs from China
  ([DDR](https://github.com/nkicsl/DDR-dataset)), then 43 from India ([IDRiD](https://idrid.grand-challenge.org/)), then 87
  from France ([MAPLES-DR](https://github.com/LIV4D/MAPLES-DR)). The three sources hold 757, 81 and 162 photographs with drawn
  lesions; the others were set apart. The test photographs are those their makers set apart (of MAPLES-DR's 60, the 53 that
  were at hand); where the makers gave no validation photographs, a fifth of the training ones were set apart for that.
  MAPLES-DR's photographs are copies of 512 pixels brought up to 1,024, so its smallest lesions are tested least fairly. The
  Bayesian network learns by variational continual learning with replay: what it knows after a source, a Gaussian over every
  weight, is the prior for the next, and a quarter of each source's training photographs (95, 10 and 21) are kept and
  trained on again (optimiser: [IVON](https://github.com/team-approx-bayes/ivon)). The prior is that Gaussian raised to the
  power 0.3, which holds the network less tightly to what it knew than the power 1 of the plain rule. Six such runs were
  trained (the powers 1 and 0.3, three seeds each), and the tool is the one that scored highest on the validation photographs
  (AUPR by pixel, the mean over the four kinds and the three sources: 0.601; the others 0.591 to 0.599). The deterministic
  one learns by replay alone, with AdamW: of its three seeds the one that scored highest on the validation photographs
  (0.591; the others 0.589 and 0.573). Both leads over the next run are 0.002, less than what the other kind of 16-bit float on
  the scoring machine moves such a score (0.004): the choice says which run was taken, not that it is the better one.
- **Certain or possible.** A mark is certain (a full line) when the low end of its 95 % interval over the 10 passes reaches the
  limit of its kind, and possible (a broken line) otherwise. For the deterministic network the probability of the mark takes
  the place of the low end. The limits were set on the 182 validation photographs of the three sources (149 of DDR, 11 of IDRiD,
  22 of MAPLES-DR), so that for each kind at most 5 % of such photographs carry a certain mark of the kind on no drawn lesion
  of it, and so that no source by itself has more than 5 % of its own photographs with one: of IDRiD's 11 none, of
  MAPLES-DR's 22 one. The rule for every source was added after the limits of the first release, which the bound over all
  182 alone had set, failed on IDRiD's test photographs: 13 of the 27 carried a certain mark on no drawn haemorrhage. No number
  of the rule comes from a test photograph, but the test photographs told that a rule was needed.
- **The limits and the seed.** The card's `seed` makes the 10 passes draw the same weights for every photograph, so one that is
  read twice gets the same marks. The limits were set without a seed, with new weights for every validation photograph: they
  are taken with any seed and on every kind of machine.

What the marks are worth, counted on the 305 test photographs of the three sources, which no stage of the training saw.
A drawn lesion counts as found when a mark of its kind lies on it; a mark counts as false when it lies on no drawn lesion of its
kind.

`lesions.yaml`, the Bayesian network: 10 passes, a pixel belongs to a mark from a mean probability of 0.3, the smallest mark is
8 pixels of the 1,024 x 1,024 field, and the limits of certain are 0.533 / 0.711 / 0.673 / 0.576 (microaneurysms / haemorrhages / hard
exudates / cotton-wool spots).

| | lesions drawn | found | marks | on a lesion | false marks a photograph | certain marks | of them on a lesion |
|---|---:|---:|---:|---:|---:|---:|---:|
| microaneurysms | 4,150 | 54 % | 5,239 | 42 % | 10.0 | 5 | 40 % |
| haemorrhages | 6,995 | 40 % | 3,923 | 68 % | 4.1 | 94 | 96 % |
| hard exudates | 12,300 | 70 % | 10,403 | 69 % | 10.5 | 551 | 96 % |
| cotton-wool spots | 296 | 55 % | 534 | 28 % | 1.3 | 45 | 89 % |

`lesions_deterministic.yaml`: one pass, from a probability of 0.2, smallest mark 16 pixels, limits 0.615 / 0.663 / 0.714 / 0.696.

| | lesions drawn | found | marks | on a lesion | false marks a photograph | certain marks | of them on a lesion |
|---|---:|---:|---:|---:|---:|---:|---:|
| microaneurysms | 4,150 | 50 % | 4,737 | 43 % | 8.8 | 52 | 90 % |
| haemorrhages | 6,995 | 44 % | 4,514 | 62 % | 5.6 | 312 | 96 % |
| hard exudates | 12,300 | 67 % | 8,856 | 72 % | 8.0 | 239 | 93 % |
| cotton-wool spots | 296 | 54 % | 631 | 23 % | 1.6 | 21 | 76 % |

The Bayesian network's counts are those of the ten networks that seed 0 draws on the graphics card they were counted on (an
RTX 2080 Ti). Another kind of machine draws ten others for the same seed, and its counts differ. The one such count there is,
the same weights and seed on CPUs: 3,264 marks for haemorrhages against 3,923 (36 % of the drawn haemorrhages found against
40 %), 5,558 for microaneurysms against 5,239, 488 for cotton-wool spots against 534, 10,275 for hard exudates against 10,403.
With new weights for every photograph, as the validation photographs were read, the two kinds of machine agree within 1 %
(1,509 haemorrhage marks against 1,507). So the difference is that of one fixed set of ten networks against another: a seed
makes a photograph's marks the same every time, and makes all photographs share the luck of its ten networks.

- **It overlooks lesions, and many marks are false.** The Bayesian network finds 58 % of the 23,741 drawn lesions and the
  deterministic one 57 %. Of their marks 61 % and 61 % lie on a drawn lesion of their kind, which leaves 26 and 24 false marks a
  photograph. Haemorrhages are overlooked most (40 % and 44 % of them are found). The marks for cotton-wool spots and
  microaneurysms are false most often (28 % and 42 % of them lie on a lesion; deterministic 23 % and 43 %). The validation
  photographs chose a smallest mark of
  8 pixels for the Bayesian network and of 16, the largest that was tried, for the deterministic one: what a network sees
  smaller than that gets no mark, and the smallest microaneurysms are among it.
- **"Certain" is counted by photograph, and holds for photographs like those it was set on.** Of the Bayesian network's
  695 certain marks 95 % lie on a drawn lesion of their kind (deterministic: 94 % of 624). A certain mark of a kind on no drawn
  lesion of that kind is carried by 1.0 % / 1.3 % / 2.6 % / 1.6 % of the test photographs (microaneurysms / haemorrhages / hard exudates /
  cotton-wool spots; deterministic 1.6 % / 3.6 % / 1.6 % / 1.6 %), and by 6.2 % of them for one kind or another (8.5 %). By
  source that is 4.4 % of DDR's test photographs, 3.8 % of MAPLES-DR's and 25.9 % of IDRiD's (deterministic 6.7 %, 7.5 %,
  25.9 %). These shares are counted on the test photographs that showed the need of the rule for every source (above); the
  limits themselves come from validation photographs alone.
  - Kind by kind, which is what a limit holds, the test photographs of a source are above 5 % in four places. Bayesian
    network: IDRiD's haemorrhages (4 of 27 photographs) and IDRiD's cotton-wool spots (2 of 27). Deterministic network: IDRiD's
    haemorrhages (6 of 27) and MAPLES-DR's microaneurysms (4 of 53).
  - On IDRiD a certain haemorrhage mark is wrong more often, not only met more often. Of the Bayesian network's 20 certain
    haemorrhage marks there, 4 lie on no drawn haemorrhage; of its 65 on DDR, none. Deterministic: 7 of 77 against 5 of 224.
    Over all kinds together the share of certain marks on a drawn lesion is as high on IDRiD as on DDR (96 % and 95 %;
    deterministic 95 % and 94 %), because most of IDRiD's certain marks are hard exudates and those are nearly all right (142
    of 143). IDRiD's photographs also carry more certain marks each (6.4 against 2.2 in DDR's; deterministic 5.7 and 1.8),
    which by itself raises the share of photographs with a false one.
  - Limits cannot hold what the validation photographs do not show. IDRiD gave 11 of the 182, and at the limits that the
    bound over all 182 alone would set, 2 of them had such a haemorrhage mark for the Bayesian network and 0 for the
    deterministic one.
  - What the rule for every source changed: for the Bayesian network the limits for microaneurysms (0.522 to 0.533) and
    haemorrhages (0.582 to 0.711), for the deterministic one those for microaneurysms (0.575 to 0.615) and cotton-wool spots
    (0.680 to 0.696).
  - How much hangs on the draws. The same weights were exported a second time, on CPUs: with other weights drawn for the
    validation photographs, and with ten other networks for the test photographs. That export set the limits 0.556 / 0.729 /
    0.659 / 0.671 and counted such a mark in 3.0 % of the test photographs, and in none of IDRiD's 27. Both things differ at
    once (its ten networks also make 17 % fewer haemorrhage marks), so this does not say what other limits alone would do. It
    says that on so few photographs the share of one source is that uncertain.
  With photographs of another camera or clinic, set the limits again on photographs of that kind. For one source to hold 5 %
  by itself with the bound that is used here, 86 of its photographs without such a mark are needed.
- **What people drew differs from source to source**, so a "false" mark can be a lesion nobody drew, or one that was drawn as
  another kind: of the Bayesian network's 7,868 false marks, 2,541 (32 %) lie on a drawn lesion of another kind, and of its
  false marks for microaneurysms 2,029 of 3,035 (deterministic: 2,547 of 7,340, and 1,712 of 2,698).
- **The posterior is nearly flat.** IVON's estimate of the Hessian, which gives every weight its variance, moved the same way
  for nearly every weight: from its starting value of 1 to between 0.746 and 0.771 after the last stage, for all 24 million
  weights. Their standard deviations (0.0021) are within 2 % of each other. The ten passes therefore differ by a change of the
  same small size in every weight: the interval of a mark says how much the mark depends on such a change, not which weights the
  photographs left open. The mean of the ten passes still scores higher than one pass at the mean weights: AUPR 0.544 against
  0.525 as the mean over the three sources' test photographs (most on DDR's, 0.497 against 0.462) and 0.601 against 0.589 on
  the validation photographs. Two settings that let the variances differ (a starting value of 0.1 with a faster average of
  the estimate; the second also with the squared gradient in place of IVON's estimate of the Hessian) lost 0.11 and 0.13
  AUPR on DDR's validation photographs in the first stage and were not used.
- **Licences of the photographs.** DDR is under CC BY-NC-SA 4.0 and IDRiD under CC BY 4.0. The drawings of MAPLES-DR are under
  CC BY 4.0; its photographs are those of Messidor, which may not be passed on and not be used commercially without leave.
  Take weights trained on them as for non-commercial research only. This is research software, no medical device.

## Licence of the crop

`fundus_crop.py` repeats step M0 of [AutoMorph](https://github.com/rmaphoh/AutoMorph) (Zhou et al. 2022; Apache License
2.0, [a copy](AUTOMORPH_LICENSE)), which took it from [EyeQ](https://github.com/HzFu/EyeQ) (Fu et al. 2019). EyeQ's code is
under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): for non-commercial use only, and its authors
want to be asked before any commercial use. So this file is under the same terms. The other files here are under the MIT
licence of the repository.
