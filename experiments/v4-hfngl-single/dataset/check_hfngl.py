"""Two checks behind build_hfngl.py's choices, written to checks.txt:

1. Do the hand labels and the colleague-verified MEI agree? On NZ-Wt MSR-03
   109v, which has both (same image): each MEI note goes to the smallest labelled
   IC glyph whose box holds its box's centre, and each glyph's labelled steps are
   compared with its MEI notes' steps.
2. Which page scale follows the staff's step best? For each page (usable glyphs
   of glyphs.csv), half a staff line gap (step_px, from the staff lines: measured
   here only, never a model input) over the median of several box measures;
   the steadier that ratio is across pages, the better the measure stands in for
   the step.

    python check_hfngl.py   # after build_hfngl.py
"""
import collections
import csv
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATASET, ROOT  # noqa: E402
from build_dataset import label_of, walk  # noqa: E402  (v2)
from ic_io import parse_ic_xml  # noqa: E402  (scripts/)
from page_inputs import resolve_page_inputs  # noqa: E402

PAGE = "NZ-Wt_MSR-03_109v"
PUNCTUM = {"neume.punctum"}


def mei_vs_labels():
    glyphs = parse_ic_xml(resolve_page_inputs(ROOT / PAGE, None, None, None).ic_xml)
    labels = json.load(open(ROOT / PAGE / "labels" / "human_annotated_stave_steps.json"))
    labelled = [g for g in glyphs if str(g.index) in labels and not labels[str(g.index)]["skipped"]]
    recs, zones, _ = walk(DATASET / "mei" / f"{PAGE}.mei")
    by_glyph, unmatched = collections.defaultdict(list), 0
    for r in recs:
        if r["kind"] != "nc":
            continue
        z = zones[r["facs"]]
        cx, cy = (z[0] + z[2]) / 2, (z[1] + z[3]) / 2
        hits = [g for g in labelled if g.ulx <= cx <= g.ulx + g.ncols and g.uly <= cy <= g.uly + g.nrows]
        if not hits:
            unmatched += 1
            continue
        by_glyph[min(hits, key=lambda g: g.ncols * g.nrows).index].append(label_of(r)[0])
    same = [i for i, s in by_glyph.items() if sorted(s) == sorted(labels[str(i)]["steps"])]
    counted = [i for i, s in by_glyph.items() if len(s) == len(labels[str(i)]["steps"])]
    off = [i for i in counted if sorted(by_glyph[i]) != sorted(labels[str(i)]["steps"])]
    print(f"1. MEI vs hand labels on {PAGE}")
    print(f"   MEI notes: {sum(len(v) for v in by_glyph.values())} matched to a labelled glyph, {unmatched} not")
    print(f"   glyphs with MEI notes: {len(by_glyph)}; same steps {len(same)} ({100 * len(same) / len(by_glyph):.1f}%)")
    print(f"   glyphs with as many MEI notes as labelled ones: {len(counted)}, of which with other steps: {len(off)}")
    for i in sorted(set(by_glyph) - set(same)):
        print(f"     glyph {i} {labels[str(i)]['class_name']}: labels {labels[str(i)]['steps']}, MEI {sorted(by_glyph[i])}")
    print("   (a glyph given too many or too few MEI notes: overlapping boxes send a note to the wrong glyph)")


def scale():
    rows = [r for r in csv.DictReader(open(DATASET / "glyphs.csv")) if not r["exclude"]]
    pages = collections.defaultdict(list)
    for r in rows:
        pages[r["page"]].append(r)
    h = lambda r: float(r["box_lry"]) - float(r["box_uly"])
    w = lambda r: float(r["box_lrx"]) - float(r["box_ulx"])
    measures = {"box height": lambda rs: np.median([h(r) for r in rs]),
                "box width": lambda rs: np.median([w(r) for r in rs]),
                "single-note box height": lambda rs: np.median([h(r) for r in rs if r["n_notes"] == "1"]),
                "single-note box width": lambda rs: np.median([w(r) for r in rs if r["n_notes"] == "1"]),
                "punctum box height": lambda rs: np.median([h(r) for r in rs if r["class_name"] in PUNCTUM] or [np.nan])}
    print("\n2. half a staff line gap / median box measure, per page")
    print(f"   {'page':40s} " + " ".join(f"{m[:12]:>12s}" for m in measures))
    ratios = collections.defaultdict(list)
    for page, rs in pages.items():
        step = np.median([float(r["step_px"]) for r in rs])
        vals = {m: step / f(rs) for m, f in measures.items()}
        for m, v in vals.items():
            if np.isfinite(v):
                ratios[m].append(v)
        print(f"   {page:40s} " + " ".join(f"{vals[m]:12.2f}" for m in measures))
    print("   spread across pages (std / mean):")
    for m, v in ratios.items():
        print(f"     {m:24s} {np.std(v) / np.mean(v):.2f}  (mean ratio {np.mean(v):.2f}, {len(v)} pages)")


def main():
    buf = io.StringIO()
    with redirect_stdout(buf):
        mei_vs_labels()
        scale()
    (DATASET / "checks.txt").write_text(buf.getvalue())
    sys.stdout.write(buf.getvalue())


if __name__ == "__main__":
    main()
