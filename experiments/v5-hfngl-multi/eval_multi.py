"""Score v5-hfngl-multi's leave-one-manuscript-out predictions
(results/multi_predictions.csv, train_multi.py), as v3 scores neumes: notes
right (a note the model left out is wrong), note count right, glyphs entirely
right; over all glyphs, single- and multi-note ones apart, on 4- vs 5-line
staves and per manuscript. Single-note glyphs are also the test set of
v4-hfngl-single, whose scores are printed next to them for comparison.

Then the two together, as they would be used: v4 reads the single-note glyphs,
v5 the multi-note ones, scored per note over every note, for each way of
training. Two ways to tell the glyphs apart:
  label     the labelled note count (a perfect router)
  ic_class  what IC's class name says: its note count in the repo's neume table
            (scripts/neume_shapes.py; an unknown class goes to v5, 001v's MEI
            neumes by their MEI note count). A multi-note glyph sent to v4 has
            no v4 prediction (it was never in v4's test set): its notes count as
            wrong, so this is a lower bound.

Last, how the best configuration (BEST) gets multi-note glyphs wrong: too few or
too many notes, which notes a short reading keeps, and among glyphs with the
right count, whether the whole glyph is shifted or a later note is off.

    python eval_multi.py   # -> results/multi_scores.csv, results/combined_scores.csv
"""
import collections
import csv

import numpy as np

from paths import RESULTS, ROOT, V4, V4_DATASET
from neume_shapes import load_neume_shapes  # scripts/
from train_multi import CONFIGS, MANUSCRIPTS, ZEROSHOT

NEUME_CSV = ROOT / "neumes-cheatsheet" / "csv-square_notation_neume_level_newest.csv"


def score(rows):
    notes = right = count = whole = 0
    for r in rows:
        t, p = r["steps_true"].split(), r["steps_pred"].split()
        k = sum(a == b for a, b in zip(t, p))
        notes += len(t)
        right += k
        count += len(t) == len(p)
        whole += t == p
    n = max(len(rows), 1)
    return dict(n=len(rows), notes_right=right / max(notes, 1), count_right=count / n, whole_right=whole / n)


def main():
    rows = list(csv.DictReader(open(RESULTS / "multi_predictions.csv")))
    configs = [ZEROSHOT] + [c for c in CONFIGS if any(r["config"] == c for r in rows)]
    groups = [("all", lambda r: True), ("4-line staves", lambda r: r["page_lines"] == "4"),
              ("5-line staves", lambda r: r["page_lines"] == "5")]
    groups += [(ms, lambda r, ms=ms: r["manuscript"] == ms) for ms in MANUSCRIPTS]
    out = []
    print("Hufnagel glyphs, leave one manuscript out\n")
    print(f"{'group':16s} {'':>11s} | " + " | ".join(f"{c:^24s}" for c in configs))
    for g, keep in groups:
        for part, sel in (("single-note", lambda r: r["n_true"] == "1"), ("multi-note", lambda r: r["n_true"] != "1")):
            cells = []
            for c in configs:
                s = score([r for r in rows if r["config"] == c and keep(r) and sel(r)])
                out.append(dict(group=g, part=part, config=c, **s))
                cells.append((f"{100 * s['whole_right']:5.1f}%" if part == "single-note" else
                              f"{100 * s['notes_right']:5.1f} / {100 * s['count_right']:5.1f} / {100 * s['whole_right']:5.1f}").center(24))
            print(f"{g if part == 'single-note' else '':16s} {part:>11s} | " + " | ".join(cells) + f"   n={s['n']}")
    print("\nsingle-note: glyph right; multi-note: notes right / note count right / glyphs entirely right")
    v4 = RESULTS.parent.parent / "v4-hfngl-single" / "results" / "single_scores.csv"
    if v4.exists():
        print("\nfor comparison, v4-hfngl-single on the same single-note glyphs (exact):")
        for r in csv.DictReader(open(v4)):
            if r["group"] in ("all", "4-line staves", "5-line staves"):
                print(f"  {r['config']:26s} {r['group']:14s} {100 * float(r['exact']):5.1f}%")
    with open(RESULTS / "multi_scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    combined(rows, groups)
    errors(rows)


def combined(v5_rows, groups):
    """Per note: v4's step for each glyph routed to v4, v5's steps for the rest."""
    path = V4 / "results" / "single_predictions.csv"
    if not path.exists():
        return
    v4_pred = {(r["config"][len("v4-hfngl-single-"):], r["page"], r["glyph"]): r["pred"] for r in csv.DictReader(open(path))}
    shapes = load_neume_shapes(NEUME_CSV)
    class_name = {(r["page"], r["glyph"]): r["class_name"] for r in csv.DictReader(open(V4_DATASET / "glyphs.csv"))}

    def ic_single(r):
        c = class_name[(r["page"], r["glyph"])]
        if not c:  # an MEI neume
            return r["n_true"] == "1"
        intervals, _ = shapes.intervals_with_source(c)
        return intervals is not None and len(intervals) == 1

    routes = {"label": lambda r: r["n_true"] == "1", "ic_class": ic_single}
    # the ways of training both versions were run with (zeroshot, scratch, ft, ft-5line, ...)
    tags = [c[len("v5-hfngl-multi-"):] for c in dict.fromkeys(r["config"] for r in v5_rows)]
    tags = sorted((t for t in tags if any(k[0] == t for k in v4_pred)),
                  key=lambda t: (["zeroshot", "scratch", "ft"] + [t]).index(t))
    out = []
    for route, to_v4 in routes.items():
        print(f"\nper note, v4 on single-note glyphs + v5 on multi-note glyphs, routed by {route}:")
        print(f"{'group':16s} " + " ".join(f"{t:>12s}" for t in tags) + "   notes")
        for g, keep in groups:
            cells = []
            for tag in tags:
                right = total = 0
                for r in v5_rows:
                    if r["config"] != f"v5-hfngl-multi-{tag}" or not keep(r):
                        continue
                    t = r["steps_true"].split()
                    total += len(t)
                    if to_v4(r):
                        right += v4_pred.get((tag, r["page"], r["glyph"])) == t[0]
                    else:
                        right += sum(a == b for a, b in zip(t, r["steps_pred"].split()))
                out.append(dict(route=route, group=g, training=tag, notes=total, notes_right=right / total))
                cells.append(f"{100 * right / total:11.1f}%")
            print(f"{g:16s} " + " ".join(cells) + f"   {total}")
    for route, to_v4 in routes.items():
        rs = [r for r in v5_rows if r["config"] == ZEROSHOT]
        print(f"routed to v4 by {route}: {sum(map(to_v4, rs))} glyphs, of which multi-note "
              f"{sum(to_v4(r) and r['n_true'] != '1' for r in rs)}; to v5 {sum(not to_v4(r) for r in rs)}, "
              f"of which single-note {sum(not to_v4(r) and r['n_true'] == '1' for r in rs)}")
    with open(RESULTS / "combined_scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


BEST = "v5-hfngl-multi-ft-sq5-45line"


def errors(rows):
    """Kinds of error on the multi-note glyphs, for BEST."""
    def kind(t, p):
        if p == t:
            return "right"
        if len(p) < len(t):
            return "too few notes, " + ("the first ones right" if p == t[:len(p)] else "other")
        if len(p) > len(t):
            return "too many notes"
        d = {b - a for a, b in zip(t, p)}
        if len(d) == 1:
            return "right count, whole glyph shifted"
        return "right count, first note right, a later one off" if p[0] == t[0] else "right count, first note off"
    rs = [r for r in rows if r["config"] == BEST and r["n_true"] != "1"]
    if not rs:
        return
    k = collections.Counter(kind([int(v) for v in r["steps_true"].split()], [int(v) for v in r["steps_pred"].split()])
                            for r in rs)
    print(f"\nmulti-note glyphs, {BEST}: kinds of error")
    for name, n in k.most_common():
        print(f"  {name:48s} {n:4d}  {100 * n / len(rs):5.1f}%")


if __name__ == "__main__":
    main()
