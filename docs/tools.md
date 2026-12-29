# Your model as a tool

[plug-medical-tools](../README.md). Three steps in Python: [README](../README.md#three-steps-in-python).

| You have | You write |
|---|---|
| A function | `@medical_tool(name=..., description=..., labels=[...])` above it |
| A PyTorch network | `ClassifierTool.from_torch(network, name=..., description=..., labels=[...], preprocess=..., version='stage 3')` |
| Weights and a loader | A YAML card, then `tool_from_card('tool.yaml')` ([example](../examples/card/tool.yaml)) |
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

## A tool that marks where to look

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
- **The marks come first**, unless `triage_first=True` asks for the order of the app, where the model looks, reads the classifier's
  numbers and then decides whether to ask for marks. The model has to call the marking tool before any other. It is then shown the image with a line round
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
  images share the luck of its networks: the retina marker of [`examples/fundus`](../examples/fundus#where-the-lesions-are) made
  17 % fewer marks of one kind with the ten networks one kind of machine drew for a seed than with those of another.

The result holds the marks (`result['marks']`), and `show` and the pages draw the picture. [`examples/fundus`](../examples/fundus#where-the-lesions-are)
has a real one, with a card.
