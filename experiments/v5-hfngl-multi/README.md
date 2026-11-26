# v5 multi-note glyphs: Hufnagel notation

**Status: first round done** (issue #7). Moves v3's staff-free neume model to
Hufnagel notation, on v4's dataset; single-note glyphs are in
`../v4-hfngl-single/`.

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

All three are tested on manuscripts they were not trained on. v5 reads every
glyph, single-note ones included, so it can be compared with v4 on those; the
two are then put together, v4 for single-note glyphs and v5 for the rest.

Stave step, as in v1 to v4: the bottom staff line is 0, each line up adds 2,
and spaces are odd.

## Layout

| File | Purpose |
|---|---|
| `paths.py` | v5's paths; puts v4, v3, v2 and the repo's `scripts/` on the import path |
| `dataset/build_neume_crops_multi.py` | one crop per usable glyph of v4's `glyphs.csv`, cut as v3 cuts a neume, and the training pseudo-neumes, into `data/v5_hfngl_neumes/` |
| `train_multi.py` | the three configurations, leave one manuscript out; `--final` trains on every manuscript |
| `eval_multi.py` | scores, per manuscript and on 4- vs 5-line staves; next to v4 on single-note glyphs; v4 and v5 together |
| `make_readme_figures.py` | the figure below (`figures/readme/`) |

Of the checkpoints, only the fine-tuned model trained on every manuscript
(`v5-hfngl-multi-ft_all.pt`) is committed. The 12 cross-validation models are
rebuilt by `train_multi.py`, and their predictions are in
`results/multi_predictions.csv`.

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
fine-tuned configuration once more on all 6 manuscripts: the model to use on
new pages.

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

## Takeaways

- Fine-tuning is the way to bring the square-notation models to Hufnagel
  notation. Together, the fine-tuned v4 and v5 read 70% of the notes on
  manuscripts they were not trained on, and 88.5% on 4-line staves.
- On 4-line staves, single notes transfer with no Hufnagel training (v4);
  neumes need it, since Hufnagel draws them differently.
- Two problems remain, both from the data: 5-line staves, read one line low
  by both models, and multi-note shapes, of which there are 646 to learn from.

## Limitations and next steps

- **5-line staves** and **little data**, as in v4. MS025 alone holds half of
  the multi-note glyphs, so its fold has only the other 323 to learn from.
- **Note count on MS025**: 143 glyphs with a note missing. Next: check whether
  the glyph's width is the cause, by rescaling MS025's crops horizontally.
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
python build_neume_crops_multi.py
cd ..
python train_multi.py
python train_multi.py --final --only v5-hfngl-multi-ft
python eval_multi.py               # needs ../v4-hfngl-single/results/ for the comparison
python make_readme_figures.py
```

`results/` already holds every fold's predictions, so `eval_multi.py` runs
without retraining.
