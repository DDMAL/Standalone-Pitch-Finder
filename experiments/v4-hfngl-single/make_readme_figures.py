"""The figure in README.md (figures/readme/):

  single_examples.png  model inputs of single-note test glyphs, two per manuscript,
                       with the label and the zero-shot and fine-tuned predictions
                       (each from the fold that left the glyph's manuscript out).
                       On 4-line staves the glyphs are drawn at random; on 5-line
                       staves, from those the zero-shot model reads two steps low,
                       the typical 5-line error.

    python make_readme_figures.py   # after train_single.py
"""
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from paths import DATA, FIGURES, RESULTS
from train_single import MANUSCRIPTS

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


if __name__ == "__main__":
    main()
