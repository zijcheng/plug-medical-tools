# Limits and the guard

[plug-medical-tools](../README.md). What lets a case out without a doctor.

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

## Images of another kind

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
