"""Build the Hufnagel dataset of v4 (single-note glyphs) and v5 (every glyph):
one row per glyph, with its box, its notes' stave steps (bottom staff line = 0,
+1 per line or space up) and where they come from.

Every Hufnagel page with stave-step ground truth in this repo:
  labels  the 13 hand-labelled pages (<repo>/<page>/labels/human_annotated_stave_steps.json):
          IC glyph boxes from the page's IC XML, one step list per glyph
  mei     NZ-Wt MSR-03 001v (mei/ and images/ here, colleague-verified Neon MEI): a box
          per note; a neume's box is the union of its notes'. mei/ also holds 109v's MEI, for
          a page that is hand-labelled too, with the same image: it agrees with the labels
          (check_hfngl.py), so only the labels are used

Excluded (with the reason in the `exclude` column):
  skipped / no_notes  glyphs the annotator skipped or gave no note
  step_outlier        a step outside STEP_RANGE (the models' 13 classes)
  no_stave            a labelled glyph on no stave (pitch_finder.assign_stave)
  incomplete_stave    a stave with fewer detected lines than the page's usual count: the
                      labels count from the lowest *detected* line, so a missed bottom
                      line shifts every step on it
  partial_neume       an MEI neume with a note v2's label_of rejects

Scale: unit = UNIT_FACTOR x the page's median glyph-box width (MEI: neume boxes).
On the 14 pages, half a line gap is 0.50 x that width on average, the steadiest of
the measures tried (check_hfngl.py; spread across pages: 12%, against 14% for the
median box height and 30% for single-note glyphs' height, which virga stems inflate).
The factor is fixed once for every page and fold. It plays the part v2's median note-box height
plays on square notation: a page scale with no staff line in it.

Split: leave one manuscript out (6 folds, `manuscript` is the fold).

Outputs (this folder): glyphs.csv, pages.csv, stats.txt

    python build_hfngl.py
"""
import collections
import csv
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATASET, ROOT  # noqa: E402  (puts scripts/ and v2 on the path)
from build_crops import staff_span  # noqa: E402  (v2)
from build_dataset import label_of, walk  # noqa: E402  (v2)
from ic_io import parse_ic_xml  # noqa: E402  (scripts/)
from page_inputs import resolve_page_inputs  # noqa: E402
from pitch_finder import assign_stave  # noqa: E402
from staff_io import load_staves_with_report  # noqa: E402

LABELLED = {  # page folder -> manuscript (the fold)
    "MS025a-01": "ms025", "MS025a-02": "ms025", "MS025b-01": "ms025",
    "McGill_MS234-064": "ms234", "MS234_p005": "ms234",
    "Antiphonal_12v_hfngl": "antiphonal", "Antiphonal_1v_hfngl": "antiphonal", "Antiphonal_44v_hfngl": "antiphonal",
    "NZ-Wt_MSR-03_013r": "nzwt_msr03", "NZ-Wt_MSR-03_065r": "nzwt_msr03", "NZ-Wt_MSR-03_109v": "nzwt_msr03",
    "CantusMA1537_p22": "cantus1537",
    "Antiphonale_officii_Windeshemense_p009": "windeshemense",
}
# staff grouping fixed by hand (fix_stafflines.py): regrouping would undo it (CLAUDE.md)
MANUAL_STAFF = {"CantusMA1537_p22", "MS025a-01", "MS025a-02", "MS025b-01", "MS234_p005"}
MEI_PAGES = {"NZ-Wt_MSR-03_001v": ("nzwt_msr03", "NZ-Wt_MSR-03_001v.mei", "NZ-Wt_MSR-03_001v.jpg")}
STEP_RANGE = (-3, 9)
UNIT_FACTOR = 0.5
COLS = ["manuscript", "page", "source", "image", "glyph", "class_name", "stave", "stave_lines", "page_lines",
        "n_notes", "steps", "box_ulx", "box_uly", "box_lrx", "box_lry", "step_px", "exclude"]


def rel(p):
    return str(Path(p).resolve().relative_to(ROOT))


def labelled_page(page):
    inp = resolve_page_inputs(ROOT / page, None, None, None)
    staves, _ = load_staves_with_report(inp.staff_json, regroup=page not in MANUAL_STAFF)
    lines = {s.stave_id: len({l.within_stave_index for l in s.lines}) for s in staves}
    page_lines = collections.Counter(lines.values()).most_common(1)[0][0]
    glyphs = {g.index: g for g in parse_ic_xml(inp.ic_xml)}
    labels = json.load(open(ROOT / page / "labels" / "human_annotated_stave_steps.json"))
    rows = []
    for key in sorted(labels, key=int):
        v, g = labels[key], glyphs[int(key)]
        stave, _ = assign_stave(g, staves)
        steps = v.get("steps") or []
        why = ("skipped" if v.get("skipped") else "no_notes" if not steps else
               "step_outlier" if not all(STEP_RANGE[0] <= s <= STEP_RANGE[1] for s in steps) else
               "no_stave" if stave is None else
               "incomplete_stave" if lines[stave.stave_id] < page_lines else "")
        if g.class_name != v.get("class_name"):  # labels are keyed by glyph index (CLAUDE.md)
            raise ValueError(f"{page} glyph {key}: IC says {g.class_name}, the labels {v.get('class_name')}")
        rows.append(dict(source="labels", image=rel(inp.image), glyph=key, class_name=g.class_name,
                         stave="" if stave is None else stave.stave_id,
                         stave_lines="" if stave is None else lines[stave.stave_id], page_lines=page_lines,
                         n_notes=len(steps), steps=" ".join(map(str, steps)),
                         box_ulx=g.ulx, box_uly=g.uly, box_lrx=g.ulx + g.ncols, box_lry=g.uly + g.nrows,
                         step_px="" if stave is None else round(stave.half_gap_at_x(g.center_x), 2), exclude=why))
    return rows


def mei_page(mei, image):
    recs, zones, _ = walk(DATASET / "mei" / mei)
    neumes = collections.defaultdict(list)
    for r in recs:
        if r["kind"] == "nc":
            neumes[r["neume_id"]].append(r)
    rows = []
    for nid, notes in neumes.items():
        notes = sorted(notes, key=lambda r: r["nc_index"])
        labels = [label_of(r) for r in notes]
        steps = [s for s, _ in labels]
        b = np.array([zones[r["facs"]][:4] for r in notes])
        sb = zones[notes[0]["sb_facs"]]
        cx = (b[:, 0].min() + b[:, 2].max()) / 2
        gap = staff_span(dict(staff_ulx=sb[0], staff_uly=sb[1], staff_lrx=sb[2], staff_lry=sb[3], staff_rotate=sb[4]), cx)[2]
        why = ("partial_neume" if any(w for _, w in labels) or None in steps else
               "step_outlier" if not all(STEP_RANGE[0] <= s <= STEP_RANGE[1] for s in steps) else "")
        rows.append(dict(source="mei", image=rel(DATASET / "images" / image), glyph=nid, class_name="",
                         stave=notes[0]["staff"], stave_lines=4, page_lines=4, n_notes=len(notes),
                         steps=" ".join(str(s) for s in steps if s is not None),
                         box_ulx=b[:, 0].min(), box_uly=b[:, 1].min(), box_lrx=b[:, 2].max(), box_lry=b[:, 3].max(),
                         step_px=round(gap, 2), exclude=why))
    return rows


def report(pages, glyphs):
    use = [g for g in glyphs if not g["exclude"]]
    print(f"Hufnagel: {len(pages)} pages, {len(glyphs)} glyphs; usable {len(use)} "
          f"({sum(g['n_notes'] for g in use)} notes)")
    print("excluded:", dict(collections.Counter(g["exclude"] for g in glyphs if g["exclude"]).most_common()))
    print(f"\n{'manuscript':14s} {'pages':>5s} {'lines':>5s} | {'glyphs':>6s} {'single':>6s} {'multi':>5s} {'notes':>5s}")
    for ms in sorted({p["manuscript"] for p in pages}):
        u = [g for g in use if g["manuscript"] == ms]
        lines = sorted({p["page_lines"] for p in pages if p["manuscript"] == ms})
        print(f"{ms:14s} {sum(p['manuscript'] == ms for p in pages):5d} {'/'.join(map(str, lines)):>5s} | {len(u):6d} "
              f"{sum(g['n_notes'] == 1 for g in u):6d} {sum(g['n_notes'] > 1 for g in u):5d} {sum(g['n_notes'] for g in u):5d}")
    steps = collections.Counter(int(s) for g in use for s in g["steps"].split())
    print("\nsteps:", dict(sorted(steps.items())))
    print("notes per glyph:", dict(sorted(collections.Counter(g["n_notes"] for g in use).items())))
    print(f"\n{'page':40s} unit_px  step_px  step/unit")
    for p in pages:
        print(f"{p['page']:40s} {p['unit_px']:7.1f} {p['step_px']:8.1f} {p['step_px'] / p['unit_px']:9.2f}")


def main():
    pages, glyphs = [], []
    jobs = [(p, ms, None) for p, ms in LABELLED.items()] + [(p, ms, (mei, img)) for p, (ms, mei, img) in MEI_PAGES.items()]
    for page, ms, mei in jobs:
        rows = labelled_page(page) if mei is None else mei_page(*mei)
        for r in rows:
            r.update(manuscript=ms, page=page)
        use = [r for r in rows if not r["exclude"]]
        width = float(np.median([r["box_lrx"] - r["box_ulx"] for r in use]))
        w, h = Image.open(ROOT / rows[0]["image"]).size
        pages.append(dict(manuscript=ms, page=page, source=rows[0]["source"], image=rows[0]["image"], width=w, height=h,
                          page_lines=rows[0]["page_lines"], n_glyphs=len(rows), n_usable=len(use),
                          n_notes=sum(r["n_notes"] for r in use), unit_px=round(UNIT_FACTOR * width, 2),
                          step_px=round(float(np.median([float(r["step_px"]) for r in use])), 2)))
        glyphs += rows
    with open(DATASET / "glyphs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(glyphs)
    with open(DATASET / "pages.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pages[0]))
        w.writeheader()
        w.writerows(pages)
    buf = io.StringIO()
    with redirect_stdout(buf):
        report(pages, glyphs)
    (DATASET / "stats.txt").write_text(buf.getvalue())
    sys.stdout.write(buf.getvalue())


if __name__ == "__main__":
    main()
