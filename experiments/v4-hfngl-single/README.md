# v4 single-note glyphs: Hufnagel notation

**Status: first round done** (issue #7). Moves v2's staff-free single-note
model to Hufnagel notation; multi-note glyphs are in `../v5-hfngl-multi/`.

v2 (`../v2-square/`) reads the stave step of a single-note neume from a crop
around its box, without staff lines. It gets 98.8% on square-notation test
pages, after training on 76,218 single-note neumes. Hufnagel has 1,209
single-note glyphs with ground truth, about 60 times fewer, from 6
manuscripts. So v4 compares three ways to get a Hufnagel model:

- **zero-shot:** v2's final model as it is;
- **from scratch:** v2's model trained on Hufnagel only;
- **fine-tuned:** v2's final model, trained on further on Hufnagel.

All three are tested on manuscripts they were not trained on.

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
| `train_single.py` | the three configurations, leave one manuscript out; `--final` trains on every manuscript |
| `eval_single.py` | scores, per manuscript and on 4- vs 5-line staves |
| `make_readme_figures.py` | the figure below (`figures/readme/`) |

Of the checkpoints, only the fine-tuned model trained on every manuscript
(`v4-hfngl-single-ft_all.pt`) is committed. The 12 cross-validation models are
rebuilt by `train_single.py`, and their predictions are in
`results/single_predictions.csv`.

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
6 manuscripts: the model to use on new pages. It has no test set.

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

## Takeaways

- The staff-free single-note model carries over to Hufnagel notation on 4-line
  staves with no Hufnagel training at all.
- With this little data, starting from the square-notation model beats
  training from scratch.
- What does not carry over is the staff itself: a model that has only seen
  4-line staves counts a 5-line staff from the wrong line.

## Limitations and next steps

- **5-line staves.** Next: more 5-line examples, or augmentation that changes
  the number of staff lines.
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
and page folders; no square-notation data. From this folder:

```
cd dataset
python build_hfngl.py
python check_hfngl.py
python build_single_crops.py
cd ..
python train_single.py
python train_single.py --final --only v4-hfngl-single-ft
python eval_single.py
python make_readme_figures.py
```

`results/` already holds every fold's predictions, so `eval_single.py` runs
without retraining.
