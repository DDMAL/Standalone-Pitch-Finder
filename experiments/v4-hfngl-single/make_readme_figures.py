"""The figures in README.md (figures/readme/):

  single_examples.png  model inputs of single-note test glyphs, two per manuscript,
                       with the label and the zero-shot and fine-tuned predictions
                       (each from the fold that left the glyph's manuscript out).
                       On 4-line staves the glyphs are drawn at random; on 5-line
                       staves, from those the zero-shot model reads two steps low,
                       the typical 5-line error.
  extra_line.png       synthetic staves (dataset/extra_line.py) on two Hufnagel pages:
                       a 4-line stave given a line below and above, a 5-line stave
                       losing its bottom and top line, with one glyph and its label
  square_5line.png     square-notation training crops beside their synthetic 5-line
                       variants (dataset/build_square_5line.py); skipped without the
                       square-notation caches

    python make_readme_figures.py   # after train_single.py
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from paths import DATA, DATASET, FIGURES, RESULTS
from train_single import MANUSCRIPTS

sys.path.insert(0, str(DATASET))
from extra_line import page_staves, sign_of, warped_staves  # noqa: E402

OUT = FIGURES / "readme"
UP = 3
FONT = next((f for f in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc",
                         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf") if Path(f).exists()), None)
GREEN, RED, GREY = (40, 150, 40), (40, 40, 210), (90, 90, 90)
NAMES = {"ms025": "MS025", "ms234": "MS234", "antiphonal": "Antiphonal", "nzwt_msr03": "NZ-Wt MSR-03",
         "cantus1537": "Cantus 1537", "windeshemense": "Windeshemense"}


def text(img, lines, xy, size=14, color=(30, 30, 30)):
    pil = Image.fromarray(img[:, :, ::-1])
    d = ImageDraw.Draw(pil)
    font = ImageFont.truetype(FONT, size) if FONT else ImageFont.load_default()
    for k, (s, c) in enumerate(lines):
        d.text((xy[0], xy[1] + k * int(size * 1.35)), s, fill=(c or color)[::-1], font=font)
    img[:] = np.array(pil)[:, :, ::-1]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = np.load(DATA / "v4_hfngl_single" / "glyphs.npz")
    index = {(p, g): i for i, (p, g) in enumerate(zip(d["page"], d["glyph"]))}
    pred = {}
    for r in csv.DictReader(open(RESULTS / "single_predictions.csv")):
        pred[(r["config"], r["page"], r["glyph"])] = int(r["pred"])
    rng = np.random.default_rng(0)
    tiles = []
    for ms in MANUSCRIPTS:
        cand = [i for i in np.where(d["manuscript"] == ms)[0]]
        if d["page_lines"][cand[0]] == "5":  # the typical error: read two steps low
            cand = [i for i in cand if pred[("v4-hfngl-single-zeroshot", d["page"][i], d["glyph"][i])] == d["step"][i] - 2]
        for i in rng.choice(cand, 2, replace=False):
            window = d["crops"][i][32:160]  # the model's 128-row window of the cached context crop
            img = cv2.cvtColor(cv2.resize(window, (32 * UP, 128 * UP), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
            for x in (0, img.shape[1] - 10):
                cv2.line(img, (x, 64 * UP), (x + 9, 64 * UP), (0, 120, 230), 3)
            tile = np.full((128 * UP + 120, 32 * UP + 64, 3), 255, np.uint8)
            tile[44:44 + img.shape[0], 32:32 + img.shape[1]] = img
            label = int(d["step"][i])
            z = pred[("v4-hfngl-single-zeroshot", d["page"][i], d["glyph"][i])]
            f = pred[("v4-hfngl-single-ft", d["page"][i], d["glyph"][i])]
            text(tile, [(NAMES[ms], None), (f"{d['page_lines'][i]}-line staff", GREY)], (6, 2), 13)
            text(tile, [(f"label {label:+d}", None), (f"zero-shot {z:+d}", GREEN if z == label else RED),
                        (f"fine-tuned {f:+d}", GREEN if f == label else RED)], (6, 50 + img.shape[0]), 14)
            tiles.append(tile)
    row1, row2 = np.hstack(tiles[:6]), np.hstack(tiles[6:12])
    head = np.full((70, row1.shape[1], 3), 255, np.uint8)
    text(head, [("Single-note Hufnagel glyphs: model input (the glyph's IC box +-10 units, no staff lines), label and predictions", None),
                ("Positions: bottom staff line = 0, +1 per line or space up. Ticks: the crop's centre row (the box's centre).", GREY),
                ("5-line staves: glyphs the zero-shot model reads two steps (one line) low, as if the staff began at its second line.", GREY)],
         (8, 6), 14)
    img = np.vstack([head, row1, row2])
    cv2.imwrite(str(OUT / "single_examples.png"), img)
    print(f"figures/readme/single_examples.png: {img.shape[1]} x {img.shape[0]}")


EXAMPLE_STAVES = (("Antiphonal_1v_hfngl", "2", 380, 760), ("MS025a-01", "3", 520, 950))  # page, stave, x range
BLUE, ORANGE, NEW = (180, 90, 20), (0, 140, 255), (40, 40, 220)


def stave_panel(img, lines, new_y, box, label, title, x0, x1, y0, y1, up=1.6):
    """One view of a stave: page rows y0..y1, columns x0..x1, its lines numbered from the bottom
    (the added one red), the glyph's box and label."""
    p = cv2.resize(cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR), None, fx=up, fy=up, interpolation=cv2.INTER_AREA)
    pad, top = 46, 40
    p = cv2.copyMakeBorder(p, top, 8, pad, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    for k, y in enumerate(sorted(lines, reverse=True)):
        yy = int(round((y - y0) * up)) + top
        col = NEW if new_y is not None and abs(y - new_y) < 1 else BLUE
        cv2.line(p, (pad - 22, yy), (pad - 4, yy), col, 3)
        cv2.putText(p, str(k + 1), (4, yy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    bx0, by0, bx1, by1 = [int(round((v - o) * up)) for v, o in zip(box, (x0, y0, x0, y0))]
    cv2.rectangle(p, (bx0 + pad - 3, by0 + top - 3), (bx1 + pad + 3, by1 + top + 3), ORANGE, 2)
    text(p, [(title, None)], (pad, 8), 19)
    text(p, [(label, ORANGE)], (bx0 + pad - 2, by0 + top - 30), 20)
    return p


def stave_row(page, sid, x0, x1, glyphs):
    """The real stave and its two synthetic variants, side by side, around one glyph that has both."""
    gray, staves = page_staves(page)
    st = staves[sid]
    lines = [float(np.interp(x0 + 3, st["x"], st[k])) for k in sorted(k for k in st if k != "x")]  # bottom first
    gap = abs(lines[1] - lines[0])
    y0, y1 = int(min(lines) - 4.2 * gap), int(max(lines) + 4.2 * gap)
    warps = {kind: (img, move) for s, kind, img, move in warped_staves(page) if s == sid}
    r = next(r for r in glyphs if r["page"] == page and r["stave"] == sid and x0 + 20 < float(r["box_ulx"]) < x1 - 60
             and all(m(r) for _, m in warps.values()))
    box = [float(r[k]) for k in ("box_ulx", "box_uly", "box_lrx", "box_lry")]
    out = [stave_panel(gray, lines, None, box, f"step {r['steps']}", f"real {len(lines)}-line staff", x0, x1, y0, y1)]
    for kind in ("below", "above"):
        img, move = warps[kind]
        new = move(r)
        if sign_of(st) > 0:
            ny = lines[0] + gap if kind == "below" else lines[-1] - gap
            ls, title = lines + [ny], f"line added {kind} the {'bottom' if kind == 'below' else 'top'} line"
        else:
            ny, ls = None, lines[1:] if kind == "below" else lines[:-1]
            title = f"{'bottom' if kind == 'below' else 'top'} line cut out"
        out.append(stave_panel(img, ls, ny, new[:4], f"step {new[4][0]}", title, x0, x1, y0, y1))
    h = max(o.shape[0] for o in out)
    out = [cv2.copyMakeBorder(o, 0, h - o.shape[0], 0, 14, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for o in out]
    return np.hstack(out)


def extra_line_figure():
    glyphs = [r for r in csv.DictReader(open(DATASET / "glyphs.csv")) if not r["exclude"] and r["n_notes"] == "1"]
    rows = [stave_row(page, sid, x0, x1, glyphs) for page, sid, x0, x1 in EXAMPLE_STAVES]
    w = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, w - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]

    def head(title, sub):
        h = np.full((62, w, 3), 255, np.uint8)
        text(h, [(title, None), (sub, GREY)], (10, 6), 19)
        return h

    img = np.vstack([head("A 4-line staff becomes a 5-line one (Antiphonal 1v)",
                          "Numbers: staff lines from the bottom; red: the added line. Orange: one glyph and its label "
                          "(bottom line = step 0)."), rows[0], np.full((20, w, 3), 255, np.uint8),
                     head("A 5-line staff becomes a 4-line one (MS025a-01)",
                          "The band around the outer line is cut out, and what lies beyond it moves in by one line gap."),
                     rows[1]])
    cv2.imwrite(str(OUT / "extra_line.png"), img)
    print(f"figures/readme/extra_line.png: {img.shape[1]} x {img.shape[0]}")


def square_5line_figure():
    """Real square-notation training crops beside their 5-line variants: single notes (v2's cache)
    and neumes (v3's), three of each per manuscript."""
    caches = [DATA / d for d in ("v2_crops_bbox128", "v4_square_5line", "v3_neumes128_ctx", "v5_square_5line")]
    if not all(c.exists() for c in caches):
        print("square_5line.png skipped: square-notation caches not built (dataset/build_square_5line.py)")
        return
    rng = np.random.default_rng(0)
    pair = lambda a, b, w: np.hstack([cv2.resize(a, (w, 288), interpolation=cv2.INTER_AREA), np.full((288, 3), 255, np.uint8),
                                     cv2.resize(b, (w, 288), interpolation=cv2.INTER_AREA)])
    tiles = []
    for ms, name in (("einsiedeln", "Einsiedeln"), ("ms73", "MS73")):
        d2 = np.load(caches[0] / f"{ms}_train.npz")
        single = d2["neume_size"].astype(int) == 1
        v2 = np.load(caches[1] / f"{ms}_train.npz")
        for i in rng.choice(np.where(v2["has"])[0], 3, replace=False):
            t = pair(d2["crops"][single][i][32:160], v2["crops"][i][32:160], 72)
            tiles.append((t, name, f"{int(d2['step'][single][i]):+d} -> {int(v2['step'][i]):+d}"))
        d3 = np.load(caches[2] / f"{ms}_train.npz")
        v3 = np.load(caches[3] / f"{ms}_train.npz")
        for i in rng.choice(np.where(v3["has"] & (d3["n_notes"] > 1))[0], 2, replace=False):
            n = d3["n_notes"][i]
            t = pair(d3["crops"][i][32:160], v3["crops"][i][32:160], 180)
            tiles.append((t, name, f"{' '.join(f'{v:+d}' for v in d3['steps'][i][:n])} -> "
                                   f"{' '.join(f'{v:+d}' for v in v3['steps'][i][:n])}"))
    out = []
    for t, name, label in tiles:
        t = cv2.copyMakeBorder(cv2.cvtColor(t, cv2.COLOR_GRAY2BGR), 44, 6, 6, 18, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        text(t, [(name, GREY), (label, None)], (6, 2), 13)
        out.append(t)
    rows = [np.hstack(out[:5]), np.hstack(out[5:])]
    w = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, w - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]
    head = np.full((52, w, 3), 255, np.uint8)
    text(head, [("Square-notation training crops (left of each pair) and their synthetic 5-line variants (right)", None),
                ("Labels: steps before -> after, bottom staff line = 0. A line added below the staff raises every step by 2.", GREY)],
         (8, 6), 14)
    img = np.vstack([head] + rows)
    cv2.imwrite(str(OUT / "square_5line.png"), img)
    print(f"figures/readme/square_5line.png: {img.shape[1]} x {img.shape[0]}")


if __name__ == "__main__":
    main()
    extra_line_figure()
    square_5line_figure()
