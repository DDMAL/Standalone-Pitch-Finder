"""Cut one crop per usable single-note glyph of glyphs.csv, as v2 cuts a
single-note neume (v2's build_crops.py --mode bbox): centred on the box, 10
units above and below, the box's width; the unit is the page's (pages.csv,
build_hfngl.py). Cached as v2's 1.5x-taller context crops, so v2's augmentation
applies unchanged.

Glyphs on 4-line staves also get their synthetic 5-line variants
(extra_line.py): crops_below / crops_above, cut the same way from the page with
the stave's bottom / top line repeated one gap further out, with their steps
(step_below / step_above; has_below / has_above is False where a glyph has no
such variant, and on 5-line staves). Glyphs on 5-line staves get their 4-line
variants, the bottom / top line cut out, as crops_cut_below / crops_cut_above
(step_cut_*, has_cut_*).

    python build_single_crops.py   # -> data/v4_hfngl_single/glyphs.npz
"""
import collections
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATA, DATASET, ROOT  # noqa: E402
from build_crops import BBOX_HALF_UNITS, CTX_H, IMG_W, cut  # noqa: E402  (v2)
from extra_line import KINDS, warped_staves  # noqa: E402

OUT = DATA / "v4_hfngl_single"
META = ["manuscript", "page", "source", "glyph", "class_name", "page_lines"]


def cut_row(gray, box, u):
    ulx, uly, lrx, lry = box
    cy = (uly + lry) / 2
    return cut(gray, ulx, lrx, cy - BBOX_HALF_UNITS * u, cy + BBOX_HALF_UNITS * u)


def variants(keep, unit):
    """{kind: (crops, steps, has)} over keep: the synthetic 5-line variants of 4-line glyphs (kind
    below / above) and the 4-line variants of 5-line glyphs (cut_below / cut_above)."""
    n = len(keep)
    out = {k: (np.zeros((n, CTX_H, IMG_W), np.uint8), np.zeros(n, np.int8), np.zeros(n, bool))
           for k in (*KINDS, *(f"cut_{k}" for k in KINDS))}
    for page in sorted({r["page"] for r in keep}):
        on_page = [(i, r) for i, r in enumerate(keep) if r["page"] == page]
        for stave, kind, image, move in warped_staves(page):
            for i, r in on_page:
                new = move(r) if r["stave"] == stave else None
                if new is not None:
                    crops, steps, has = out[kind if r["page_lines"] == "4" else f"cut_{kind}"]
                    crops[i], steps[i], has[i] = cut_row(image, new[:4], unit[page]), new[4][0], True
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    unit = {p["page"]: float(p["unit_px"]) for p in csv.DictReader(open(DATASET / "pages.csv"))}
    rows = [r for r in csv.DictReader(open(DATASET / "glyphs.csv")) if not r["exclude"] and r["n_notes"] == "1"]
    by_image = collections.defaultdict(list)
    for r in rows:
        by_image[r["image"]].append(r)
    crops, keep = [], []
    for image, rs in by_image.items():
        gray = cv2.imread(str(ROOT / image), cv2.IMREAD_GRAYSCALE)
        for r in rs:
            u = unit[r["page"]]
            cy = (float(r["box_uly"]) + float(r["box_lry"])) / 2
            crops.append(cut(gray, float(r["box_ulx"]), float(r["box_lrx"]), cy - BBOX_HALF_UNITS * u, cy + BBOX_HALF_UNITS * u))
            keep.append(r)
    extra = variants(keep, unit)
    np.savez(OUT / "glyphs.npz", crops=np.stack(crops), step=np.array([int(r["steps"]) for r in keep], np.int8),
             **{k: np.array([r[k] for r in keep]) for k in META},
             **{f"{name}_{kind}": a for kind, v in extra.items() for name, a in zip(("crops", "step", "has"), v)})
    print(f"{len(keep)} single-note glyphs, crops {np.stack(crops).shape} (context {CTX_H} rows) -> {OUT / 'glyphs.npz'}")
    print("by manuscript:", dict(collections.Counter(r["manuscript"] for r in keep)))
    for lines, (a, b) in (("4", KINDS), ("5", [f"cut_{k}" for k in KINDS])):
        print(f"variants of the {sum(r['page_lines'] == lines for r in keep)} glyphs on {lines}-line staves: "
              f"{a} {int(extra[a][2].sum())}, {b} {int(extra[b][2].sum())}; either {int((extra[a][2] | extra[b][2]).sum())}")


if __name__ == "__main__":
    main()
