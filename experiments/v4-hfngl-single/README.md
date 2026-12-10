# v4 single-note glyphs: Hufnagel notation

**Status: second round done** (issue #7). Moves v2's staff-free single-note
model to Hufnagel notation; multi-note glyphs are in `../v5-hfngl-multi/`. The
second round fixes most of the first round's errors on 5-line staves with
synthetic staff lines ([below](#second-round-5-line-staves)).

v2 (`../v2-square/`) reads the stave step of a single-note neume from a crop
around its box, without staff lines. It gets 98.8% on square-notation test
pages, after training on 76,218 single-note neumes. Hufnagel has 1,209
single-note glyphs with ground truth, about 60 times fewer, from 6
manuscripts. So v4 compares three ways to get a Hufnagel model:

- **zero-shot:** v2's final model as it is;
- **from scratch:** v2's model trained on Hufnagel only;
- **fine-tuned:** v2's final model, trained on further on Hufnagel.

All three are tested on manuscripts they were not trained on, and only
cross-validation scores are reported (see Training and evaluation).

Stave step, as in v1 to v3: the bottom staff line is 0, each line up adds 2,
and spaces are odd. On a 5-line staff the top line is 8.

## Layout

| File | Purpose |
|---|---|
| `paths.py` | v4's paths; puts v2, v3 and the repo's `scripts/` on the import path |
| `dataset/build_hfngl.py` | the Hufnagel dataset, shared with v5: one row per glyph in `glyphs.csv`, one per page in `pages.csv`, `stats.txt` |
| `dataset/check_hfngl.py` | the two checks behind it, in `checks.txt`: MEI against the hand labels, and the page scale |
| `dataset/mei/`, `dataset/images/` | NZ-Wt MSR-03 001v's MEI and image; 109v's MEI (its image is the hand-labelled page's) |
| `dataset/build_single_crops.py` | one crop per single-note glyph, cut as v2 cuts one, into `data/v4_hfngl_single/` |
| `dataset/extra_line.py` | second round: synthetic staves, a line added to a 4-line stave or cut out of a 5-line one |
| `dataset/build_square_5line.py` | second round: a 5-line variant of every square-notation training crop of v2 and v3, into `data/v4_square_5line/` and `data/v5_square_5line/` |
| `pretrain_square_5line.py` | second round: v2's final model retrained on square notation with those variants |
| `train_single.py` | every configuration below, leave one manuscript out; `--final` trains on every manuscript |
| `eval_single.py` | scores, per manuscript and on 4- vs 5-line staves |
| `make_readme_figures.py` | the figures below (`figures/readme/`) |

Committed checkpoints: `cls_aug_bbox128_shift15_5line.pt`, the square-notation
model of the second round, and `v4-hfngl-single-ft_all.pt`, the first round's
fine-tuned model trained on every manuscript. The cross-validation models are
rebuilt by `train_single.py`, and their predictions are in
`results/single_predictions.csv`. The second round has no model trained on
every manuscript: it would have no test set until new pages are labelled.

## Data

All the Hufnagel pages in the repo that have stave-step ground truth:

- **13 hand-labelled pages** (the page folders at the repo root, each with
  `labels/human_annotated_stave_steps.json`): IC's glyph boxes, from the real
  pipeline, and the list of steps of each glyph's notes.
- **NZ-Wt MSR-03 001v**, a Neon MEI file checked by a colleague: a box and a
  pitch per note. A neume's box is the union of its notes' boxes, and its
  pitches become steps through the clef, as in v2.

The two agree. NZ-Wt MSR-03 109v has both, on the same image
(`check_hfngl.py`): 79 of the 83 glyphs holding MEI notes have exactly the
labelled steps, and every glyph given as many MEI notes as labelled ones does.
The other 4 come from overlapping boxes sending a note to the wrong glyph. Only
the labels are used for 109v.

| Manuscript | Pages | Staff lines | Glyphs | Single-note | Multi-note | Notes |
|---|---|---|---|---|---|---|
| MS025 | 3 | 5 | 731 | 408 | 323 | 1,110 |
| MS234 | 2 | 4 | 285 | 190 | 95 | 384 |
| Antiphonal (hfngl) | 3 | 4 | 230 | 165 | 65 | 303 |
| NZ-Wt MSR-03 | 3 + 001v | 4 | 311 | 231 | 80 | 399 |
| Cantus MA 1537 | 1 | 5 | 230 | 159 | 71 | 310 |
| Antiphonale Windeshemense | 1 | 4 | 68 | 56 | 12 | 81 |
| **Total** | **14** | | **1,855** | **1,209** | **646** | **2,587** |

Left out (`exclude` in `glyphs.csv`): 135 glyphs the annotator skipped; 86 on
staves with fewer detected lines than the rest of their page, mostly on the
Windeshemense page; 23 on no stave; 1 step outside −3 to 9. The labels count
from the lowest *detected* line, so a missed bottom line would shift every step
on its staff.

55% of the notes are on 5-line staves (MS025, Cantus MA 1537). All of v2's and
v3's square-notation pages have 4-line staves.

## Input

![Single-note Hufnagel glyphs: model input, label and predictions](figures/readme/single_examples.png)

v2's staff-free crop, unchanged: centred on the glyph's IC box, 10 units above
and below, as wide as the box, 128 × 32. No staff lines are used.

What changes is the unit. v2 takes the page's median note-box height, which
is one step to within a few percent on square notation. Hufnagel boxes often
run down a virga's stem. On the 14 pages, the measure that follows the step
best (`check_hfngl.py`) is the median glyph-box **width**. Its ratio to half a
staff line gap varies 12% across pages, against 14% for the median box height
and 30% for single-note glyphs' height. Half a line gap is 0.50 × that width on
average, so the unit is 0.5 × the page's median glyph-box width. Its ratio to
the true step is 0.86 to 1.14 on 12 pages, 0.73 on the Windeshemense page and
1.21 on 001v (`pages.csv`); v2's augmentation already varies the window's
height by ±20%.

## Training and evaluation

**Model:** v2's classifier, unchanged (57 k parameters, 13 classes, steps −3
to 9).

**Augmentation:** v2's final model's: window height ±20%, shift ±1.5 steps,
rotation ±4°, brightness, noise.

| | Starts from | Learning rate | Epochs |
|---|---|---|---|
| zero-shot | v2's final model | – | – |
| from scratch | random weights | 1e-3 | 150 |
| fine-tuned | v2's final model | 1e-4 | 60 |

Adam, weight decay 1e-4, batch 32 (~1,000 training glyphs a fold).

**Leave one manuscript out:** each of the 6 manuscripts is the test set once,
and the other 5 train the model. Every glyph is tested once, by a model that
has never seen its manuscript, the same question v2 asked of Salzinnes. 15% of
the training glyphs, drawn at random, pick the epoch kept. A fold takes about
40 seconds from scratch and 15 seconds fine-tuned, on a Mac GPU (MPS).

`train_single.py --final` trains the fine-tuned configuration once more on all
6 manuscripts. That model has no test set: 15% of its glyphs pick its epoch,
but they come from the same pages as its training glyphs, so their score
(87.8%) says little. The scores below are the cross-validation ones: they
estimate how a model trained the same way reads a manuscript it has not seen.

## Results

Two metrics, both over single-note glyphs:

- **Exact:** the predicted step is the labelled one. This is the main
  metric, as in v2.
- **Within one step:** the predicted step is the labelled one or next to it,
  one step above or below: a line read as the space beside it, or a space as
  the line beside it. A glyph two or more steps off, which includes one read
  a whole line too low or too high, is wrong under both metrics. The gap
  between the two columns is the share of glyphs that are near misses.

| Test manuscript | Glyphs | Zero-shot: exact | Zero-shot: within one step | From scratch: exact | From scratch: within one step | Fine-tuned: exact | Fine-tuned: within one step |
|---|---|---|---|---|---|---|---|
| **all** | 1,209 | 70.5% | 75.7% | 69.1% | 76.9% | **75.8%** | 79.3% |
| 4-line staves | 642 | **92.7%** | 97.2% | 85.2% | 91.6% | 91.9% | 95.0% |
| 5-line staves | 567 | 45.3% | 51.3% | 50.8% | 60.3% | **57.7%** | 61.6% |
| MS025 | 408 | 50.0% | 58.1% | 51.0% | 63.7% | 58.3% | 63.7% |
| MS234 | 190 | 88.9% | 94.2% | 81.6% | 90.0% | 87.9% | 92.6% |
| Antiphonal | 165 | 97.0% | 100.0% | 90.9% | 93.9% | 95.2% | 95.8% |
| NZ-Wt MSR-03 | 231 | 94.4% | 98.7% | 86.1% | 90.9% | 92.6% | 96.1% |
| Cantus MA 1537 | 159 | 33.3% | 34.0% | 50.3% | 51.6% | 56.0% | 56.0% |
| Windeshemense | 56 | 85.7% | 92.9% | 76.8% | 92.9% | 92.9% | 96.4% |

- **On 4-line staves, v2 transfers as it is.** Zero-shot, it reads 92.7% of
  glyphs right, and fine-tuning keeps that (91.9%). Training from scratch on
  ~1,000 glyphs is clearly worse (85.2%). Most of the remaining errors are
  near misses: within one step, the zero-shot model gets 97.2%.
- **5-line staves are the problem, and the error is systematic.** Of the
  zero-shot model's 310 wrong glyphs on 5-line staves, 239 are exactly two
  steps (one line) low: it reads the staff as starting at its second line, as
  a 4-line staff would. These are not near misses, so within one step adds
  little (45.3% → 51.3%; on Cantus MA 1537, 33.3% → 34.0%). Fine-tuning helps
  (45.3% → 57.7% exact), but each 5-line manuscript's fold has only the other
  one (1 or 3 pages) to learn from.
- **Fine-tuning is best overall** (75.8%), and never far behind the best on
  any manuscript.

## Second round: 5-line staves

**Why the model reads them one line low.** Every staff in v2's training data
has 4 lines: all 1,406 square-notation MEI files in `data/mei/` (Einsiedeln,
MS73 and Salzinnes) declare `lines="4"`. On them, a model never has to count
lines: "the top line is step 6" is right on every page, and is a simpler rule
to learn. On a 5-line staff, that rule counts from the second line.
Fine-tuning on Hufnagel teaches little more: only MS025 and Cantus MA 1537
have 5-line staves, each fold trains on one of them at most, and the number of
lines always goes with the manuscript's look.

**Synthetic staves** (`dataset/extra_line.py`). A 4-line stave becomes a
5-line one by repeating its bottom (or top) line one line gap further out, and
what lies beyond moves out of its way. A 5-line stave becomes a 4-line one by
cutting its bottom (or top) line out, and what lies beyond moves in. The
labels follow the bottom line: a line added below raises every step on the
staff by 2, one cut out below lowers it by 2, and a line added or cut out
above changes nothing.

![A Hufnagel stave given a line, and one losing a line](figures/readme/extra_line.png)

The band repeated or cut out, one line gap tall around the line, is chosen
column by column to take as little ink besides the line as it can, moving by
at most a pixel from one column to the next. Where a column of the band still
holds other ink (a stem through the line, a note on it), the added copy takes
that column from the nearest clean one within a line gap, so only the line is
copied; a stroke that goes on through the row where the page splits (a
decorated initial) is stretched instead. A glyph whose box crosses the band
gets no such variant. Nearly every glyph has one:

| Glyphs | With a 5-line variant (4-line staves) | With a 4-line variant (5-line staves) |
|---|---|---|
| Hufnagel, single-note (v4) | 615 of 642 | 552 of 567 |
| Hufnagel, every glyph (v5) | 861 of 894 | 942 of 961 |
| Square notation, v2's single-note training neumes | 75,846 of 76,218 | – |
| Square notation, v3's training neumes | 130,217 of 130,977 | – |

**Three ways to use them**, every other setting as in the first round:

- **lines added** (`*-5line`): each epoch, a Hufnagel training glyph on a
  4-line staff is swapped, with probability 0.5, for one of its 5-line
  variants.
- **both ways** (`*-45line`): glyphs on 5-line staves are also swapped for one
  of their 4-line variants, so that about half of the training glyphs are on
  either staff, whatever the fold.
- **pretrained with 5-line staves** (`*-sq5`, `pretrain_square_5line.py`):
  v2's final model retrained on square notation, its configuration unchanged,
  with each training glyph swapped with probability 0.5 for its 5-line variant
  (one per glyph, a line added below or above). The square-notation staves
  come from their MEI staff zones, each line moved to the ink it is drawn with
  (the zones are off by up to a third of a line gap). The epoch kept is still
  the best on v2's real, 4-line validation set. On v2's square-notation test
  set the model reads 98.4% of single-note neumes, against 98.8% for v2's
  final model. On Hufnagel it is used as it is (zero-shot) or fine-tuned, with
  or without both ways.

![Square-notation training crops and their 5-line variants](figures/readme/square_5line.png)

**Results**, single-note glyphs, exact step, leave one manuscript out. The
last two columns count glyphs off by exactly one line (two steps):

| Starts from | Hufnagel training | All | 4-line staves | 5-line staves | 5-line: one line low | 4-line: one line high |
|---|---|---|---|---|---|---|
| v2's final model | none (zero-shot) | 70.5% | **92.7%** | 45.3% | 239 | 4 |
| v2's final model | fine-tuned | 75.8% | 91.9% | 57.7% | 183 | 26 |
| v2's final model | fine-tuned, lines added | 79.6% | 88.2% | 69.8% | 92 | 49 |
| v2's final model | fine-tuned, both ways | 82.0% | 90.8% | 72.0% | 92 | 30 |
| random weights | trained | 69.1% | 85.2% | 50.8% | 193 | 40 |
| random weights | trained, lines added | 74.9% | 80.7% | 68.3% | 70 | 70 |
| random weights | trained, both ways | 77.3% | 84.4% | 69.3% | 69 | 44 |
| pretrained with 5-line staves | none (zero-shot) | 84.3% | 88.8% | 79.2% | 43 | 16 |
| pretrained with 5-line staves | fine-tuned | 85.5% | 91.0% | 79.4% | 53 | 16 |
| pretrained with 5-line staves | fine-tuned, both ways | **86.5%** | 91.3% | **81.1%** | 32 | 17 |

By test manuscript:

| Test manuscript | Glyphs | v2's, fine-tuned | v2's, fine-tuned both ways | Pretrained, zero-shot | Pretrained, fine-tuned both ways |
|---|---|---|---|---|---|
| MS025 (5 lines) | 408 | 58.3% | 69.9% | 73.3% | 75.5% |
| MS234 | 190 | 87.9% | 85.8% | 85.8% | 87.9% |
| Antiphonal | 165 | 95.2% | 95.2% | 93.3% | 92.7% |
| NZ-Wt MSR-03 | 231 | 92.6% | 91.3% | 90.9% | 95.2% |
| Cantus MA 1537 (5 lines) | 159 | 56.0% | 77.4% | 94.3% | 95.6% |
| Windeshemense | 56 | 92.9% | 92.9% | 76.8% | 82.1% |

- **Adding lines alone moves the error.** 5-line staves go from 57.7% to
  69.8%, but 4-line staves drop to 88.2%: the model now reads some 4-line
  staves as 5-line ones (49 glyphs one line high, against 26). With the
  variants, only about a quarter of the training glyphs are on 4-line staves,
  against about half before. Cutting lines out of 5-line staves as well (both
  ways) brings 4-line staves back to 90.8%.
- **Pretraining with 5-line staves does most of the work.** With no Hufnagel
  training at all, the model reads 84.3%, more than any model fine-tuned from
  v2's, and Cantus MA 1537 goes from 33.3% to 94.3%. Square notation has 60
  times more single-note examples to learn counting from.
- **Best: pretrained, then fine-tuned both ways.** 86.5% overall, 81.1% on
  5-line staves, and 91.3% on 4-line ones, 0.6 points below the first round's
  fine-tuned model. Glyphs read one line low on 5-line staves: 239 → 32.
- **Windeshemense drops** with the pretrained model (92.9% → 82.1%, 56
  glyphs). Not looked into yet.

**How the choices were made.** In this order, each step after seeing the
cross-validation scores of the one before:

1. Lines added, with a first version of the synthesis that copied the whole
   band with the line: stems and notes on the line reappeared on the new
   line, and lyrics next to a cut-out line lost their tops.
2. Both ways, because lines added lowered the scores on 4-line staves.
3. The synthesis above, after looking at the first version's images. Both
   ways went from 80.8% to 82.0% (v5's multi-note glyphs entirely right:
   46.6% → 53.3%). Every `*-5line` and `*-45line` score here is with it.
4. Pretraining with 5-line staves: its three configurations were fixed before
   any was run, and each was run once.

The probability 0.5 was set once and not tuned. Still, the 6 manuscripts that
score these choices also helped make them, so the second round's scores may
be somewhat optimistic; there is no held-out Hufnagel page to check them on.

## Takeaways

- The staff-free single-note model carries over to Hufnagel notation on 4-line
  staves with no Hufnagel training at all.
- With this little data, starting from the square-notation model beats
  training from scratch.
- What does not carry over is the staff itself: a model that has only seen
  4-line staves counts a 5-line staff from the wrong line.
- Synthetic staff lines teach it to count. Pretrained on square notation with
  5-line staves, the model reads 84.3% of single-note glyphs with no Hufnagel
  training; fine-tuned with lines added and cut out, 86.5%, and 81.1% on
  5-line staves.

## Limitations and next steps

- **5-line staves.** Synthetic lines close most of the gap, not all of it:
  81.1% against 91.3% on 4-line staves, and 32 glyphs still read one line low.
- **No held-out test.** The 6 manuscripts both chose the second round's design
  and score it (see How the choices were made), and there is no model trained
  on every manuscript to test on new pages. Next: label pages of new
  manuscripts, test the second round's configuration on them, then train it on
  everything.
- **Little data, few manuscripts.** 1,209 single-note glyphs from 6
  manuscripts. The learning rates and epochs were set once, not tuned.
- **Leave one manuscript out is strict.** A leave-one-page-out run would show
  how well a manuscript already in training is read.
- **Small shortcuts.**
  - The unit's factor (0.5) was measured on all 14 pages, the test folds'
    included. It is one constant for every page and fold.
  - The epoch is picked on glyphs drawn at random from the training pages, not
    on separate pages.
- **Boxes.** The hand-labelled pages use real IC boxes; 001v uses MEI boxes.

## Reproducing

Needs numpy, opencv-python, torch and Pillow. Uses v2's code and its final
checkpoint (committed in `../v2-square/checkpoints/`), the repo's `scripts/`
and page folders. From this folder:

```
cd dataset
python build_hfngl.py
python check_hfngl.py
python build_single_crops.py       # with the synthetic variants (extra_line.py)
cd ..
python train_single.py             # every configuration; --only <name> for some
python train_single.py --final --only v4-hfngl-single-ft
python eval_single.py
python make_readme_figures.py
```

The `*-sq5` configurations start from `checkpoints/cls_aug_bbox128_shift15_5line.pt`,
which is committed. Rebuilding it needs v2's square-notation data and crop
cache (`../v2-square/README.md`: `fetch_sources.py --images`,
`build_dataset.py`, `build_crops.py --mode bbox --img-h 128`) and v3's neume
caches (`../v3-square-multi/README.md`), then:

```
cd dataset && python build_square_5line.py && cd ..   # ~40 min, both v4's and v5's variants
python pretrain_square_5line.py                       # ~10 min on a Mac GPU
```

`results/` already holds every fold's predictions, so `eval_single.py` runs
without retraining.
