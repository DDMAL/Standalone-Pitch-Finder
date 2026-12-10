# v5 multi-note glyphs: Hufnagel notation

**Status: second round done** (issue #7). Moves v3's staff-free neume model to
Hufnagel notation, on v4's dataset; single-note glyphs are in
`../v4-hfngl-single/`. The second round adds v4's synthetic staff lines for
5-line staves ([below](#second-round-5-line-staves)).

v3 (`../v3-square-multi/`) reads a whole neume from its box: how many notes it
has and the stave step of each, without staff lines. On square notation it gets
92.4% of multi-note test neumes entirely right, and 88.3% on Salzinnes, a
manuscript it never saw. In the Hufnagel data, 646 of the 1,855 usable glyphs
have more than one note, and they hold 1,378 of the 2,587 notes (53%). v5 asks
of v3's model what v4 asked of v2's, with the same three ways to get a Hufnagel
model:

- **zero-shot:** v3's final model as it is;
- **from scratch:** v3's model trained on Hufnagel only;
- **fine-tuned:** v3's final model, trained on further on Hufnagel.

All three are tested on manuscripts they were not trained on, and only
cross-validation scores are reported, as in v4. v5 reads every
glyph, single-note ones included, so it can be compared with v4 on those; the
two are then put together, v4 for single-note glyphs and v5 for the rest.

Stave step, as in v1 to v4: the bottom staff line is 0, each line up adds 2,
and spaces are odd.

## Layout

| File | Purpose |
|---|---|
| `paths.py` | v5's paths; puts v4, v3, v2 and the repo's `scripts/` on the import path |
| `dataset/build_neume_crops_multi.py` | one crop per usable glyph of v4's `glyphs.csv`, cut as v3 cuts a neume, with its synthetic variants (v4's `extra_line.py`), and the training pseudo-neumes, into `data/v5_hfngl_neumes/` |
| `pretrain_square_5line.py` | second round: v3's final model retrained on square notation with synthetic 5-line staves (v4's `dataset/build_square_5line.py`) |
| `train_multi.py` | every configuration below, leave one manuscript out; `--final` trains on every manuscript |
| `eval_multi.py` | scores, per manuscript and on 4- vs 5-line staves; next to v4 on single-note glyphs; v4 and v5 together |
| `make_readme_figures.py` | the figure below (`figures/readme/`) |

Committed checkpoints: `neume_pairs_w02_c16_5line.pt`, the square-notation
model of the second round, and `v5-hfngl-multi-ft_all.pt`, the first round's
fine-tuned model trained on every manuscript. The cross-validation models are
rebuilt by `train_multi.py`, and their predictions are in
`results/multi_predictions.csv`. As in v4, the second round has no model
trained on every manuscript.

## Data

v4's dataset (`../v4-hfngl-single/README.md`): 13 hand-labelled pages with IC
glyph boxes, and NZ-Wt MSR-03 001v's MEI, whose neume boxes are the union of
their notes' boxes. Every usable glyph is used:

| Notes in the glyph | 1 | 2 | 3 |
|---|---|---|---|
| Glyphs | 1,209 | 560 | 86 |

Multi-note glyphs by manuscript: MS025 323, MS234 95, Antiphonal 65, NZ-Wt
MSR-03 80, Cantus MA 1537 71, Antiphonale Windeshemense 12. 394 of the 646 are
on 5-line staves, 323 of them in MS025.

**Pseudo-neumes**, as in v3: two neighbouring glyphs on one stave, at most 1
unit apart, become one training glyph (the union of their boxes, their notes in
order). There are 1,005 of them, 486 from MS025. A fold trains only on those of
its training manuscripts.

## Input and output

![Multi-note Hufnagel glyphs: model input, label and predictions](figures/readme/multi_examples.png)

v3's, unchanged, with v4's unit (0.5 × the page's median glyph-box width):

- **Input:** the glyph's box, 10 units above and below its centre. Its width is
  kept at true scale, left-aligned on a 10-unit canvas, 128 × 64. No staff is
  used.
- **Output:** 8 slots in reading order, each one of the 13 steps (−3 to +9) or
  "none". The number of notes is the number of slots before the first "none".
- **Model:** `NeumeCNN` with 16 columns (2.15 M parameters), cross-entropy
  summed over the slots.

## Training and evaluation

v3's final recipe: v2's augmentation, shift ±1.5 steps, margin jitter (each
side −0.25 to +0.6 units), spacing jitter (×0.7 to ×1.4), pseudo-neumes, and
each epoch's glyphs drawn with weight (contour count)^−0.2.

| | Starts from | Learning rate | Epochs |
|---|---|---|---|
| zero-shot | v3's final model | – | – |
| from scratch | random weights | 1e-3 | 120 |
| fine-tuned | v3's final model | 1e-4 | 50 |

Adam, weight decay 1e-4, batch 32. Leave one manuscript out, as in v4; 15% of
the training glyphs (real ones only) pick the epoch kept, the one with the most
glyphs entirely right. A fold takes about 1.5 minutes from scratch and 40
seconds fine-tuned, on a Mac GPU (MPS). `train_multi.py --final` trains the
fine-tuned configuration once more on all 6 manuscripts; as in v4, that model
has no test set, and the scores below are the cross-validation ones.

Metrics, as in v3: **notes right** (position by position; a note the model
leaves out is wrong), **note count right**, and **glyphs entirely right**.

## Results

**Multi-note glyphs** (646 glyphs, 1,378 notes):

| | Notes right | Note count right | Glyphs entirely right |
|---|---|---|---|
| zero-shot | 50.4% | 61.9% | 25.5% |
| from scratch | 42.5% | 79.6% | 23.2% |
| **fine-tuned** | **64.9%** | 73.7% | **46.7%** |

Glyphs entirely right, by test manuscript:

| Test manuscript | Multi-note glyphs | Zero-shot | From scratch | Fine-tuned |
|---|---|---|---|---|
| 4-line staves | 252 | 37.7% | 38.1% | **69.4%** |
| 5-line staves | 394 | 17.8% | 13.7% | **32.2%** |
| MS025 | 323 | 13.0% | 12.4% | 28.2% |
| MS234 | 95 | 34.7% | 30.5% | 62.1% |
| Antiphonal | 65 | 46.2% | 38.5% | 81.5% |
| NZ-Wt MSR-03 | 80 | 35.0% | 50.0% | 65.0% |
| Cantus MA 1537 | 71 | 39.4% | 19.7% | 50.7% |
| Windeshemense | 12 | 33.3% | 16.7% | 91.7% |

- **Unlike v2's model, v3's does not transfer as it is.** Zero-shot, it gets a
  quarter of the glyphs entirely right, and only 37.7% on 4-line staves, where
  v2's model reads 92.7% of single notes. It mostly drops notes: 218 glyphs
  are read with too few, 28 with too many. A Hufnagel neume does not look
  like a square one (figure above).
- **Fine-tuning nearly doubles it** (25.5% → 46.7%; 69.4% on 4-line staves).
  Trained from scratch, the model learns to count the notes (79.6%) but not
  to read their steps (42.5% of notes right): 646 multi-note glyphs are too
  few for that, and the square-notation model brings it.
- **5-line staves, as in v4.** Among the two-note glyphs on 5-line staves
  that the fine-tuned model counts right but reads wrong (109), 30 are two
  steps low on both notes and 38 on one of them.
- **MS025 loses notes.** The fine-tuned model gets the note count right for
  55.7% of MS025's multi-note glyphs, against 85.0% to 100% elsewhere; 143 of
  its 323 are read with a note missing. Its two-note glyphs are also the
  narrowest (median 2.3 units wide, against 2.6 to 3.3 elsewhere). Whether
  that is the cause has not been tested.
- **By shape** (fine-tuned, entirely right): two notes 50.9%, three notes
  19.8%. Podatus 59% to 65%, clivis with a second 51%, torculus 27% to 32%,
  clivis with a third 14% to 29%. Distropha, two notes on one step, 2 of 16:
  repeated steps were already v3's weakest point.

**Single-note glyphs**, v5 against v4 (exact step):

| | v4 | v5 |
|---|---|---|
| zero-shot | 70.5% | 49.1% |
| from scratch | 69.1% | 55.8% |
| fine-tuned | **75.8%** | 71.3% |

v4 is better on every configuration, so single-note glyphs go to v4.

**v4 and v5 together**, per note over all 2,587 notes: v4 reads the
single-note glyphs, v5 the multi-note ones.

| Test manuscript | Notes | Zero-shot | From scratch | Fine-tuned |
|---|---|---|---|---|
| **all** | 2,587 | 59.8% | 54.9% | **70.0%** |
| 4-line staves | 1,167 | 79.9% | 74.3% | **88.5%** |
| 5-line staves | 1,420 | 43.3% | 39.0% | **54.8%** |
| MS025 | 1,110 | 42.6% | 38.6% | 53.5% |
| MS234 | 384 | 76.3% | 70.8% | 84.9% |
| Antiphonal | 303 | 85.1% | 76.2% | 92.7% |
| NZ-Wt MSR-03 | 399 | 79.4% | 77.4% | 87.7% |
| Cantus MA 1537 | 310 | 45.8% | 40.6% | 59.4% |
| Windeshemense | 81 | 79.0% | 67.9% | 93.8% |

Here the glyphs are told apart by their labelled note count. In the pipeline,
IC's class name would tell them apart: a class with one note in the repo's
neume table goes to v4, the rest to v5. That routes 160 single-note glyphs to
v5 (mostly IC calling them clivis or torculus) and 24 multi-note glyphs to v4
(16 of them distrophas, which the table reads as one note). Routed that way,
the fine-tuned pair gets 69.1% (87.8% on 4-line staves, 53.7% on 5-line), with
the notes of the 24 counted wrong.

## Second round: 5-line staves

The synthetic staves, how they are used, and how the choices were made are in
`../v4-hfngl-single/README.md` (Second round). v5 uses them the same way, with
every other setting as in the first round:

- **lines added** (`v5-hfngl-multi-ft-5line`), and **both ways**
  (`v5-hfngl-multi-ft-45line`), fine-tuning v3's final model. A real training
  glyph is swapped for a variant with probability 0.5; pseudo-neumes have no
  variants. 861 of the 894 glyphs on 4-line staves have a 5-line variant, and
  942 of the 961 on 5-line staves a 4-line one.
- **pretrained with 5-line staves** (`*-sq5`, `pretrain_square_5line.py`):
  v3's final model retrained on square notation, its configuration unchanged,
  with each real training neume swapped with probability 0.5 for its 5-line
  variant (130,217 of 130,977 have one). The epoch kept is still the one with
  the most real, 4-line validation neumes entirely right. On v3's
  square-notation test set it gets 91.1% of multi-note neumes entirely right,
  against 92.4% for v3's final model. It is then used as it is (zero-shot) or
  fine-tuned, with or without both ways.

The variants keep the real crop's box columns, so v3's margin and spacing
jitter apply to them unchanged. The from-scratch model was not retrained with
them.

**Multi-note glyphs** (646 glyphs, 1,378 notes), leave one manuscript out:

| Starts from | Hufnagel training | Notes right | Note count right | Entirely right | 4-line staves | 5-line staves |
|---|---|---|---|---|---|---|
| v3's final model | none (zero-shot) | 50.4% | 61.9% | 25.5% | 37.7% | 17.8% |
| v3's final model | fine-tuned | 64.9% | 73.7% | 46.7% | 69.4% | 32.2% |
| v3's final model | fine-tuned, lines added | 69.7% | 73.8% | 49.1% | 65.5% | 38.6% |
| v3's final model | fine-tuned, both ways | 72.1% | 75.1% | 53.3% | **71.8%** | 41.4% |
| pretrained with 5-line staves | none (zero-shot) | 59.6% | 75.9% | 29.9% | 35.7% | 26.1% |
| pretrained with 5-line staves | fine-tuned | 70.6% | 75.2% | 49.5% | 68.7% | 37.3% |
| pretrained with 5-line staves | fine-tuned, both ways | **74.9%** | **79.4%** | **56.2%** | 68.7% | **48.2%** |

The last three columns are glyphs entirely right.

- **The same order as in v4**, smaller steps. Both ways, then pretraining
  with 5-line staves, raise multi-note glyphs entirely right from 46.7% to
  56.2%, and on 5-line staves from 32.2% to 48.2%.
- **Pretrained, the model counts notes better but needs Hufnagel for their
  steps.** Zero-shot, it gets the note count right for 75.9% of the glyphs
  (61.9% before), but only 29.9% entirely right: as in the first round, a
  square-notation model does not read Hufnagel neumes as they are.
- **Fewer notes dropped.** The best model leaves a note out of 114 glyphs,
  against 160 for the first round's fine-tuned model; on MS025, the note count
  is right for 71.2% of the multi-note glyphs, against 55.7%.
- **4-line staves do not gain.** The best model gets 68.7% of their
  multi-note glyphs entirely right, against 69.4% in the first round; fine-tuned
  both ways from v3's own model, 71.8%.
- **By note count** (best model, entirely right): two notes 60.9% (first
  round 50.9%), three notes 25.6% (19.8%).

**Where the best model still goes wrong** (`eval_multi.py`, 283 of the 646
multi-note glyphs):

| Kind of error | Glyphs |
|---|---|
| right count, first note right, a later one off | 96 |
| too few notes, the first ones right (the last note dropped) | 82 |
| right count, first note off | 44 |
| too few notes, other | 32 |
| too many notes | 19 |
| right count, whole glyph shifted (mostly one line low) | 10 |

- **The later notes are the problem, more than the count.** When a later note
  is off, it is mostly pulled towards the first: a clivis descends too little,
  a podatus rises too little. Decoding the cross-validation models with the
  labelled note count instead of their own gets 65.8% entirely right, and with
  the note count IC's class name gives, 58.2% (measured once from the fold
  models' outputs; not part of `eval_multi.py`). So even a perfect count leaves
  a third of the glyphs wrong.
- **Dropped notes are concentrated**: 92 of the 114 glyphs with too few notes
  are in MS025, and glyphs under 2 units wide are 36% right. Distrophas, two
  notes on one step, are 4 of 16.
- **The 5-line problem is mostly gone** for multi-note glyphs: 10 whole-glyph
  shifts.
- IC's class name agrees with the labelled note count on 88.1% of the 624
  multi-note glyphs that have one, the model on 78.8%. Where the class's contour and the labels disagree, the
  page mostly shows IC misclassifying the glyph, not a wrong label.

**Single-note glyphs**, v5 against v4, exact step: the best configuration
gets 78.6% in v5 and 86.5% in v4, so single-note glyphs still go to v4.

**v4 and v5 together**, per note over all 2,587 notes, each version trained
the same way:

| Test manuscript | Notes | First round, fine-tuned | Fine-tuned, both ways | Pretrained, zero-shot | Pretrained, fine-tuned | Pretrained, fine-tuned both ways |
|---|---|---|---|---|---|---|
| **all** | 2,587 | 70.0% | 76.7% | 71.1% | 77.6% | **80.3%** |
| 4-line staves | 1,167 | **88.5%** | 88.1% | 78.1% | 87.7% | 88.0% |
| 5-line staves | 1,420 | 54.8% | 67.3% | 65.4% | 69.3% | **74.0%** |
| MS025 | 1,110 | 53.5% | 64.1% | 60.8% | 65.9% | 69.6% |
| MS234 | 384 | 84.9% | 84.1% | 75.3% | 83.6% | 83.1% |
| Antiphonal | 303 | 92.7% | 93.1% | 82.8% | 92.7% | 93.1% |
| NZ-Wt MSR-03 | 399 | 87.7% | 87.5% | 78.4% | 88.0% | 90.0% |
| Cantus MA 1537 | 310 | 59.4% | 78.7% | 81.9% | 81.6% | 89.7% |
| Windeshemense | 81 | 93.8% | 91.4% | 71.6% | 86.4% | 82.7% |

Routed by IC's class name instead of the labelled note count, the best pair
gets 78.9% (first round: 69.1%).

## Takeaways

- Fine-tuning is the way to bring the square-notation models to Hufnagel
  notation. Together, the fine-tuned v4 and v5 read 70% of the notes on
  manuscripts they were not trained on, and 88.5% on 4-line staves.
- On 4-line staves, single notes transfer with no Hufnagel training (v4);
  neumes need it, since Hufnagel draws them differently.
- Two problems remained after the first round, both from the data: 5-line
  staves, read one line low by both models, and multi-note shapes, of which
  there are 646 to learn from.
- Synthetic staff lines, in pretraining on square notation and in
  fine-tuning, fix most of the first: v4 and v5 together go from 70.0% to
  80.3% of notes, and on 5-line staves from 54.8% to 74.0%. Multi-note glyphs
  are now the main weakness: 56.2% entirely right.

## Limitations and next steps

- **5-line staves**, **little data** and **no held-out test**, as in v4. MS025
  alone holds half of the multi-note glyphs, so its fold has only the other
  323 to learn from.
- **Multi-note glyphs**: 56.2% entirely right, against 86.5% of single notes
  (v4); three-note glyphs 25.6%.
- **Note count on MS025**: right for 71.2% of its multi-note glyphs with the
  best model (55.7% in the first round). Its two-note glyphs are the narrowest
  of the 6 manuscripts; whether that is why has not been tested.
- **Labels follow IC's glyphs.** A glyph IC merged or split is labelled as IC
  drew it; v5 is tested on IC's segmentation, not the MEI's neumes.
- **Small shortcuts**, as in v4: the unit's factor was measured on all pages,
  and the epoch is picked on glyphs drawn at random from the training pages.
  The learning rates and epochs were set once, not tuned.

## Reproducing

Needs numpy, opencv-python, torch and Pillow. Uses v3's code and its final
checkpoint (committed in `../v3-square-multi/checkpoints/`), and v4's dataset
(`../v4-hfngl-single/dataset/`, built by `build_hfngl.py`). From this folder:

```
cd dataset
python build_neume_crops_multi.py  # with the synthetic variants
cd ..
python train_multi.py              # every configuration; --only <name> for some
python train_multi.py --final --only v5-hfngl-multi-ft
python eval_multi.py               # needs ../v4-hfngl-single/results/ for the comparison
python make_readme_figures.py
```

The `*-sq5` configurations start from `checkpoints/neume_pairs_w02_c16_5line.pt`,
which is committed. To rebuild it, build the square-notation variants as in
v4's README, then run `python pretrain_square_5line.py` (~40 min on a 16 GB
Mac, whose memory it fills).

`results/` already holds every fold's predictions, so `eval_multi.py` runs
without retraining.
