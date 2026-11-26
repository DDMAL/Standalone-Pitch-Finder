"""Cut one crop per usable single-note glyph of glyphs.csv, as v2 cuts a
single-note neume (v2's build_crops.py --mode bbox): centred on the box, 10
units above and below, the box's width; the unit is the page's (pages.csv,
build_hfngl.py). Cached as v2's 1.5x-taller context crops, so v2's augmentation
applies unchanged.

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
from build_crops import BBOX_HALF_UNITS, CTX_H, cut  # noqa: E402  (v2)

OUT = DATA / "v4_hfngl_single"
META = ["manuscript", "page", "source", "glyph", "class_name", "page_lines"]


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
    np.savez(OUT / "glyphs.npz", crops=np.stack(crops), step=np.array([int(r["steps"]) for r in keep], np.int8),
             **{k: np.array([r[k] for r in keep]) for k in META})
    print(f"{len(keep)} single-note glyphs, crops {np.stack(crops).shape} (context {CTX_H} rows) -> {OUT / 'glyphs.npz'}")
    print("by manuscript:", dict(collections.Counter(r["manuscript"] for r in keep)))


if __name__ == "__main__":
    main()
