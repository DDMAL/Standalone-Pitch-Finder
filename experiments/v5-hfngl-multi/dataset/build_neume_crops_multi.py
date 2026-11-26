"""One crop per usable glyph of v4's dataset (every glyph, single- and multi-
note), cut as v3 cuts a neume (v3's build_neume_crops.cut_neume_ctx: the box
with paper around it for margin jitter, 10 units above and below its centre),
with the page's unit from v4's pages.csv; and the training pseudo-neumes: two
neighbouring glyphs on one stave, at most PAIR_GAP units apart and MAX_NOTES
notes together, as one glyph (v3's --pairs). Pseudo-neumes are cut on every
page and filtered by manuscript at training time, so a test manuscript never
contributes one.

    python build_neume_crops_multi.py   # -> data/v5_hfngl_neumes/{glyphs,pairs}.npz
"""
import collections
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATA, ROOT, V4_DATASET  # noqa: E402
from build_neume_crops import MAX_NOTES, PAD, PAIR_GAP, cut_neume_ctx  # noqa: E402  (v3)

OUT = DATA / "v5_hfngl_neumes"
META = ["manuscript", "page", "source", "glyph", "class_name", "page_lines"]


def item(gray, rows, unit, glyph_id):
    b = np.array([[float(r[k]) for k in ("box_ulx", "box_uly", "box_lrx", "box_lry")] for r in rows])
    crop, box_l, box_r, unit_px, squeezed = cut_neume_ctx(gray, b[:, 0].min(), b[:, 1].min(), b[:, 2].max(),
                                                           b[:, 3].max(), unit)
    steps = [int(s) for r in rows for s in r["steps"].split()]
    padded = np.full(MAX_NOTES, PAD, np.int8)
    padded[:len(steps)] = steps
    return dict(crop=crop, steps=padded, n_notes=len(steps), box_l=box_l, box_r=box_r, unit_px=unit_px,
                squeezed=squeezed, **{k: rows[0][k] for k in META}, glyph_id=glyph_id)


def save(items, path):
    np.savez(path, crops=np.stack([i.pop("crop") for i in items]),
             **{k: np.array([i[k] for i in items]) for k in items[0]})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    unit = {p["page"]: float(p["unit_px"]) for p in csv.DictReader(open(V4_DATASET / "pages.csv"))}
    rows = list(csv.DictReader(open(V4_DATASET / "glyphs.csv")))
    by_page = collections.defaultdict(list)
    for r in rows:
        by_page[r["page"]].append(r)
    glyphs, pairs = [], []
    for page, rs in by_page.items():
        gray = cv2.imread(str(ROOT / rs[0]["image"]), cv2.IMREAD_GRAYSCALE)
        u = unit[page]
        for r in rs:
            if not r["exclude"]:
                glyphs.append(item(gray, [r], u, r["glyph"]))
        staves = collections.defaultdict(list)  # every glyph on a stave, excluded ones too, in x order:
        for r in rs:                              # a pair never spans a glyph left out of the dataset
            if r["stave"] != "":
                staves[r["stave"]].append(r)
        for seq in staves.values():
            seq.sort(key=lambda r: float(r["box_ulx"]))
            for a, b in zip(seq, seq[1:]):
                if a["exclude"] or b["exclude"]:
                    continue
                gap = (float(b["box_ulx"]) - float(a["box_lrx"])) / u
                if PAIR_GAP[0] <= gap <= PAIR_GAP[1] and int(a["n_notes"]) + int(b["n_notes"]) <= MAX_NOTES:
                    pairs.append(item(gray, [a, b], u, f"{a['glyph']}+{b['glyph']}"))
    save(glyphs, OUT / "glyphs.npz")
    save(pairs, OUT / "pairs.npz")
    print(f"{len(glyphs)} glyphs, {len(pairs)} pseudo-neumes -> {OUT}")
    print("glyphs by manuscript:", dict(collections.Counter(g["manuscript"] for g in glyphs)))


if __name__ == "__main__":
    main()
