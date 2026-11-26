"""Score v4-hfngl-single's leave-one-manuscript-out predictions
(results/single_predictions.csv, train_single.py): exact step and within one
step, over all test glyphs (each glyph is tested once, by the fold that left its
manuscript out), per manuscript, on 4- vs 5-line staves, and how wrong steps
are off (a whole line, +-2, means the model counted from the wrong line).

    python eval_single.py   # -> results/single_scores.csv
"""
import collections
import csv

import numpy as np

from paths import RESULTS
from train_single import CONFIGS, MANUSCRIPTS, ZEROSHOT


def main():
    rows = list(csv.DictReader(open(RESULTS / "single_predictions.csv")))
    configs = [ZEROSHOT] + [c for c in CONFIGS if any(r["config"] == c for r in rows)]
    by = {c: [r for r in rows if r["config"] == c] for c in configs}
    groups = [("all", lambda r: True), ("4-line staves", lambda r: r["page_lines"] == "4"),
              ("5-line staves", lambda r: r["page_lines"] == "5")]
    groups += [(ms, lambda r, ms=ms: r["manuscript"] == ms) for ms in MANUSCRIPTS]
    out = []
    print("single-note Hufnagel glyphs, leave one manuscript out: exact (within one step)\n")
    print(f"{'group':16s} {'n':>5s} | " + " | ".join(f"{c:^26s}" for c in configs))
    for g, keep in groups:
        cells, n = [], 0
        for c in configs:
            rs = [r for r in by[c] if keep(r)]
            n = len(rs)
            err = np.array([int(r["pred"]) - int(r["truth"]) for r in rs])
            ex, w1 = float(np.mean(err == 0)), float(np.mean(np.abs(err) <= 1))
            out.append(dict(group=g, config=c, n=n, exact=ex, within1=w1))
            cells.append(f"{100 * ex:6.1f}% ({100 * w1:5.1f}%)".center(26))
        print(f"{g:16s} {n:5d} | " + " | ".join(cells))
    print("\nwrong steps, predicted minus true (5-line staves):")
    for c in configs:
        err = collections.Counter(int(r["pred"]) - int(r["truth"]) for r in by[c] if r["page_lines"] == "5" and r["pred"] != r["truth"])
        print(f"  {c:26s} {dict(sorted(err.items()))}")
    with open(RESULTS / "single_scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
