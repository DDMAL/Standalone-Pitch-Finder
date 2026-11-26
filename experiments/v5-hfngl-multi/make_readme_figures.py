"""The figure in README.md (figures/readme/):

  multi_examples.png  model inputs of multi-note test glyphs, two per manuscript drawn
                      at random, with the label and the zero-shot and fine-tuned
                      predictions (each from the fold that left the glyph's
                      manuscript out)

    python make_readme_figures.py   # after train_multi.py
"""
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from paths import DATA, FIGURES, RESULTS
from neume_data import model_input  # v3
from train_multi import GEOM, INPUT, MANUSCRIPTS

OUT = FIGURES / "readme"
UP = 3
FONT = next((f for f in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc",
                         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf") if Path(f).exists()), None)
GREEN, RED, GREY = (40, 150, 40), (40, 40, 210), (90, 90, 90)
NAMES = {"ms025": "MS025", "ms234": "MS234", "antiphonal": "Antiphonal", "nzwt_msr03": "NZ-Wt MSR-03",
         "cantus1537": "Cantus 1537", "windeshemense": "Windeshemense"}


def text(img, lines, xy, size=14):
    pil = Image.fromarray(img[:, :, ::-1])
    d = ImageDraw.Draw(pil)
    font = ImageFont.truetype(FONT, size) if FONT else ImageFont.load_default()
    for k, (s, c) in enumerate(lines):
        d.text((xy[0], xy[1] + k * int(size * 1.35)), s, fill=(c or (30, 30, 30))[::-1], font=font)
    img[:] = np.array(pil)[:, :, ::-1]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = np.load(DATA / "v5_hfngl_neumes" / "glyphs.npz")
    pred = {}
    for r in csv.DictReader(open(RESULTS / "multi_predictions.csv")):
        pred[(r["config"], r["page"], r["glyph"])] = r["steps_pred"].split()
    rng = np.random.default_rng(1)
    tiles = []
    for ms in MANUSCRIPTS:
        for i in rng.choice(np.where((g["manuscript"] == ms) & (g["n_notes"] > 1))[0], 2, replace=False):
            geom = tuple(torch.tensor([g[k][i]], dtype=torch.float32) for k in GEOM)
            window = model_input(INPUT, torch.tensor(g["crops"][[i]]), geom)[0, 0].numpy()
            img = cv2.cvtColor(cv2.resize((window * 255).astype(np.uint8), (64 * UP, 128 * UP),
                                          interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
            tile = np.full((128 * UP + 120, 64 * UP + 24, 3), 255, np.uint8)
            tile[44:44 + img.shape[0], 12:12 + img.shape[1]] = img
            label = [str(int(v)) for v in g["steps"][i][:g["n_notes"][i]]]
            z = pred[("v5-hfngl-multi-zeroshot", g["page"][i], g["glyph_id"][i])]
            f = pred[("v5-hfngl-multi-ft", g["page"][i], g["glyph_id"][i])]
            fmt = lambda s: " ".join(f"{int(v):+d}" for v in s) or "(none)"
            text(tile, [(f"{NAMES[ms]}, {g['class_name'][i] or 'MEI neume'}", None),
                        (f"{g['page_lines'][i]}-line staff", GREY)], (12, 2), 13)
            text(tile, [(f"label {fmt(label)}", None), (f"zero-shot {fmt(z)}", GREEN if z == label else RED),
                        (f"fine-tuned {fmt(f)}", GREEN if f == label else RED)], (12, 50 + img.shape[0]), 14)
            tiles.append(tile)
    row1, row2 = np.hstack(tiles[:6]), np.hstack(tiles[6:12])
    head = np.full((52, row1.shape[1], 3), 255, np.uint8)
    text(head, [("Multi-note Hufnagel glyphs, drawn at random: model input (the glyph's IC box, its width at true scale), label and predictions", None),
                ("Positions in reading order; bottom staff line = 0, +1 per line or space up. Green: the whole glyph right.", GREY)], (8, 6), 14)
    img = np.vstack([head, row1, row2])
    cv2.imwrite(str(OUT / "multi_examples.png"), img)
    print(f"figures/readme/multi_examples.png: {img.shape[1]} x {img.shape[0]}")


if __name__ == "__main__":
    main()
