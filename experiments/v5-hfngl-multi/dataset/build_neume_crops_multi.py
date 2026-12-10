"""One crop per usable glyph of v4's dataset (every glyph, single- and multi-
note), cut as v3 cuts a neume (v3's build_neume_crops.cut_neume_ctx: the box
with paper around it for margin jitter, 10 units above and below its centre),
with the page's unit from v4's pages.csv; and the training pseudo-neumes: two
neighbouring glyphs on one stave, at most PAIR_GAP units apart and MAX_NOTES
notes together, as one glyph (v3's --pairs). Pseudo-neumes are cut on every
page and filtered by manuscript at training time, so a test manuscript never
contributes one.

Glyphs on 4-line staves also get their synthetic 5-line variants (v4's
dataset/extra_line.py): crops_below / crops_above, cut the same way from the
page with the stave's bottom / top line repeated one gap further out, with
their steps (steps_below / steps_above; has_below / has_above is False where a
glyph has no such variant, and on 5-line staves). Glyphs on 5-line staves get
their 4-line variants, the bottom / top line cut out, as crops_cut_below /
crops_cut_above (steps_cut_*, has_cut_*). The box's columns, and so box_l,
box_r and unit_px, are the real crop's.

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
from extra_line import KINDS, warped_staves  # noqa: E402  (v4)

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


def variants(glyphs, rows, unit):
    """{kind: (crops, steps, has)} over glyphs: the synthetic 5-line variants of 4-line glyphs (kind
    below / above) and the 4-line variants of 5-line glyphs (cut_below / cut_above)."""
    n, shape = len(glyphs), glyphs[0]["crop"].shape
    out = {k: (np.zeros((n, *shape), np.uint8), np.full((n, MAX_NOTES), PAD, np.int8), np.zeros(n, bool))
           for k in (*KINDS, *(f"cut_{k}" for k in KINDS))}
    index = {(g["page"], g["glyph_id"]): i for i, g in enumerate(glyphs)}
    for page in sorted({g["page"] for g in glyphs}):
        on_page = [r for r in rows if r["page"] == page and (page, r["glyph"]) in index]
        for stave, kind, image, move in warped_staves(page):
            for r in on_page:
                new = move(r) if r["stave"] == stave else None
                if new is not None:
                    moved = dict(r, box_ulx=new[0], box_uly=new[1], box_lrx=new[2], box_lry=new[3],
                                 steps=" ".join(map(str, new[4])))
                    v = item(image, [moved], unit[page], r["glyph"])
                    crops, steps, has = out[kind if r["page_lines"] == "4" else f"cut_{kind}"]
                    i = index[(page, r["glyph"])]
                    crops[i], steps[i], has[i] = v["crop"], v["steps"], True
    return out


def save(items, path, **extra):
    np.savez(path, crops=np.stack([i.pop("crop") for i in items]),
             **{k: np.array([i[k] for i in items]) for k in items[0]}, **extra)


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
    extra = variants(glyphs, [r for r in rows if not r["exclude"]], unit)
    save(glyphs, OUT / "glyphs.npz",
         **{f"{name}_{kind}": a for kind, v in extra.items() for name, a in zip(("crops", "steps", "has"), v)})
    save(pairs, OUT / "pairs.npz")
    print(f"{len(glyphs)} glyphs, {len(pairs)} pseudo-neumes -> {OUT}")
    print("glyphs by manuscript:", dict(collections.Counter(g["manuscript"] for g in glyphs)))
    for lines, (a, b) in (("4", KINDS), ("5", [f"cut_{k}" for k in KINDS])):
        print(f"variants of the {sum(g['page_lines'] == lines for g in glyphs)} glyphs on {lines}-line staves: "
              f"{a} {int(extra[a][2].sum())}, {b} {int(extra[b][2].sum())}; either {int((extra[a][2] | extra[b][2]).sum())}")


if __name__ == "__main__":
    main()
