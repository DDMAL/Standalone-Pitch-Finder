"""Synthetic 5-line staves for the square-notation training pages, so that v2's
and v3's models can learn to count staff lines before they ever see Hufnagel.
Every square-notation page has 4-line staves, so a model trained on them never
has to count: the top line is always step 6. A glyph on a 5-line staff
(extra_line.py: the stave's bottom or top line repeated one gap further out)
makes it.

For each training glyph of v2's single-note cache (data/v2_crops_bbox128) and
v3's neume cache (data/v3_neumes128_ctx), one 5-line variant, cut exactly as
the real crop (v2's cut / v3's cut_neume_ctx, the page's unit) from the warped
page: the bottom or the top line repeated, drawn at random among those the
glyph allows (extra_line.mover). One variant each, not both, keeps the caches
within memory; across glyphs both kinds are equally common.

The staves' lines come from their MEI staff zones (four evenly spaced lines,
with the zone's rotation), each snapped to the ink it is drawn with (snap_lines:
the zones are off by up to a third of a line gap). Pages are warped at a scale
where a line gap is about TARGET_GAP px (MS73's is ~240 px at full size), and
one strip around each stave at a time.

    python build_square_5line.py [--workers 6]
        # -> data/v4_square_5line/<manuscript>_train.npz  (v2 single-note order)
        #    data/v5_square_5line/<manuscript>_train.npz  (v3 neume order)
"""
import argparse
import collections
import csv
import multiprocessing as mp
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATA, NOTES_CSV  # noqa: E402
from build_crops import BBOX_HALF_UNITS, CTX_H, IMG_W, cut, staff_span  # noqa: E402  (v2)
from build_neume_crops import CTX_W, MAX_NOTES, PAD, cut_neume_ctx  # noqa: E402  (v3)
from extra_line import KINDS, ink_map, stave_warps  # noqa: E402

OUT_SINGLE, OUT_NEUME = DATA / "v4_square_5line", DATA / "v5_square_5line"
V2_CACHE, V3_CACHE = DATA / "v2_crops_bbox128", DATA / "v3_neumes128_ctx"
MANUSCRIPTS = ("einsiedeln", "ms73")
TARGET_GAP = 64.0     # px per line gap the pages are warped at (never enlarged)
CONTEXT_UNITS = 16.0  # strip kept above and below a stave's glyphs, in units: a crop reaches 15
SNAP_BLOCK = 2.0      # snap_lines: column blocks of this many line gaps


def box(r, s=1.0):
    return tuple(float(r[k]) * s for k in ("box_ulx", "box_uly", "box_lrx", "box_lry"))


def zone_stave(r, s, W):
    """{"x": columns, 0/2/4/6: y of each line} from a note's MEI staff zone, at scale s."""
    z = {k: float(r[k]) * s for k in ("staff_ulx", "staff_uly", "staff_lrx", "staff_lry")}
    z["staff_rotate"] = float(r["staff_rotate"])
    xs = np.arange(max(0, int(z["staff_ulx"])), min(W - 1, int(z["staff_lrx"])) + 1)
    top, bottom = np.array([staff_span(z, x)[:2] for x in xs]).T
    gap = (bottom - top) / 3
    return {"x": xs, **{2 * k: bottom - k * gap for k in range(4)}}


def snap_lines(st, ink, r0):
    """Move each line, block of columns by block, to the row offset (within a third of a gap)
    with the most ink; offsets interpolated between blocks. st's y are page rows, ink's start at r0."""
    xs = st["x"]
    gap = float(np.median(st[0] - st[6])) / 3
    reach, width = max(1, int(gap / 3)), max(8, int(SNAP_BLOCK * gap))
    out = {"x": xs}
    for k in (0, 2, 4, 6):
        y = st[k] - r0
        centres, best = [], []
        for a in range(0, len(xs), width):
            sl = slice(a, a + width)
            prof = [ink[np.clip(np.round(y[sl] + d).astype(int), 0, ink.shape[0] - 1), xs[sl]].sum()
                    for d in range(-reach, reach + 1)]
            centres.append(xs[sl].mean())
            best.append(int(np.argmax(prof)) - reach)
        out[k] = st[k] + np.interp(xs, centres, best)
    return out


def page_job(args):
    ms, image_name, rows, partial = args
    page = rows[0]["page"]
    gray = cv2.imread(str(DATA / "images" / ms / image_name), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(image_name)
    gaps = [(float(r["staff_lry"]) - float(r["staff_uly"])) / 3 for r in rows]  # rough: rotation ignored
    s = min(1.0, TARGET_GAP / float(np.median(gaps)))
    if s < 1:
        gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    H, W = gray.shape
    unit2 = float(np.median([box(r, s)[3] - box(r, s)[1] for r in rows]))  # v2: every usable note
    rows3 = [r for r in rows if r["neume_id"] not in partial]
    unit3 = float(np.median([box(r, s)[3] - box(r, s)[1] for r in rows3]))  # v3: whole neumes only
    rng = np.random.default_rng(zlib.crc32(f"{ms} {page}".encode()))
    singles, neumes = {}, {}
    by_staff = collections.defaultdict(list)
    for r in rows:
        by_staff[r["staff"]].append(r)
    for staff, srows in by_staff.items():
        st = zone_stave(srows[0], s, W)
        if len(st["x"]) < 2:
            continue
        b = np.array([box(r, s) for r in srows])
        reach = CONTEXT_UNITS * max(unit2, unit3)
        gap = float(np.median(st[0] - st[6])) / 3
        r0 = max(0, int(min(b[:, 1].min(), st[6].min()) - reach - 2 * gap))
        r1 = min(H, int(max(b[:, 3].max(), st[0].max()) + reach + 2 * gap))
        strip = gray[r0:r1]
        ink = ink_map(strip, gap)
        st = snap_lines(st, ink, r0)
        st = {k: (v if k == "x" else v - r0) for k, v in st.items()}  # strip rows from here on
        local = lambda bx, steps: dict(box_ulx=bx[0], box_uly=bx[1] - r0, box_lrx=bx[2], box_lry=bx[3] - r0,
                                       steps=" ".join(map(str, steps)))
        notes = collections.defaultdict(list)
        for r in srows:
            if r["neume_id"] not in partial:
                notes[r["neume_id"]].append(r)
        found_single, found_neume = collections.defaultdict(dict), collections.defaultdict(dict)
        for kind, img, move in stave_warps(strip, ink, st):
            for r in srows:
                if r["neume_size"] != "1":
                    continue
                new = move(local(box(r, s), [int(r["step"])]))
                if new is not None:
                    cy = (new[1] + new[3]) / 2
                    found_single[r["id"]][kind] = (cut(img, new[0], new[2], cy - BBOX_HALF_UNITS * unit2,
                                                       cy + BBOX_HALF_UNITS * unit2), new[4][0])
            for nid, ns in notes.items():
                ns = sorted(ns, key=lambda r: int(r["nc_index"]))
                if len(ns) > MAX_NOTES:
                    continue
                nb = np.array([box(r, s) for r in ns])
                nb = (nb[:, 0].min(), nb[:, 1].min(), nb[:, 2].max(), nb[:, 3].max())
                new = move(local(nb, [int(r["step"]) for r in ns]))
                if new is not None:
                    crop = cut_neume_ctx(img, new[0], new[1], new[2], new[3], unit3)[0]
                    found_neume[nid][kind] = (crop, new[4])
        for found, out in ((found_single, singles), (found_neume, neumes)):
            for key, v in found.items():
                kind = sorted(v)[rng.integers(len(v))]
                out[(page, key)] = v[kind]
    return ms, singles, neumes


def assemble(ms, cache, keys, found, shape, steps_shape):
    """Arrays in the cache's order: crops, steps, has."""
    n = len(keys)
    crops = np.zeros((n, *shape), np.uint8)
    steps = np.full((n, *steps_shape), PAD if steps_shape else 0, np.int8)
    has = np.zeros(n, bool)
    for i, k in enumerate(keys):
        v = found.get(k)
        if v is not None:
            crops[i], has[i] = v[0], True
            if steps_shape:
                steps[i, :len(v[1])] = v[1]
            else:
                steps[i] = v[1]
    return crops, steps, has


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--pages", type=int, default=0, help="only the first N pages of each manuscript (a test)")
    args = ap.parse_args()
    OUT_SINGLE.mkdir(parents=True, exist_ok=True)
    OUT_NEUME.mkdir(parents=True, exist_ok=True)
    by_page = collections.defaultdict(list)
    partial = collections.defaultdict(set)
    for r in csv.DictReader(open(NOTES_CSV)):
        if r["kind"] != "nc" or r["split"] != "train":
            continue
        if r["exclude"]:
            partial[(r["manuscript"], r["page"])].add(r["neume_id"])  # as v3: its neume is left out
        else:
            by_page[(r["manuscript"], r["image"])].append(r)
    jobs = [(ms, img, rows, partial[(ms, rows[0]["page"])]) for (ms, img), rows in sorted(by_page.items())]
    if args.pages:
        jobs = [j for ms in MANUSCRIPTS for j in [j for j in jobs if j[0] == ms][:args.pages]]
    print(f"{len(jobs)} training pages", flush=True)
    singles, neumes = collections.defaultdict(dict), collections.defaultdict(dict)
    with mp.Pool(args.workers) as pool:
        for i, (ms, si, ne) in enumerate(pool.imap_unordered(page_job, jobs), 1):
            singles[ms].update(si)
            neumes[ms].update(ne)
            if i % 25 == 0:
                print(f"  {i}/{len(jobs)} pages", flush=True)
    for ms in MANUSCRIPTS:
        d2 = np.load(V2_CACHE / f"{ms}_train.npz")
        single = d2["neume_size"].astype(int) == 1  # v2's data.load(single_note_only=True)
        keys2 = list(zip(d2["page"][single], d2["id"][single]))
        c, st_, h = assemble(ms, d2, keys2, singles[ms], (CTX_H, IMG_W), ())
        np.savez_compressed(OUT_SINGLE / f"{ms}_train.npz", crops=c, step=st_, has=h)
        print(f"{ms} single-note: {h.sum()} of {len(h)} with a 5-line variant -> {OUT_SINGLE.name}", flush=True)
        d3 = np.load(V3_CACHE / f"{ms}_train.npz")
        keys3 = list(zip(d3["page"], d3["neume_id"]))
        c, st_, h = assemble(ms, d3, keys3, neumes[ms], (CTX_H, CTX_W), (MAX_NOTES,))
        np.savez_compressed(OUT_NEUME / f"{ms}_train.npz", crops=c, steps=st_, has=h)
        print(f"{ms} neumes: {h.sum()} of {len(h)} with a 5-line variant ({h[d3['n_notes'] > 1].sum()} of "
              f"{(d3['n_notes'] > 1).sum()} multi-note) -> {OUT_NEUME.name}", flush=True)


if __name__ == "__main__":
    main()
