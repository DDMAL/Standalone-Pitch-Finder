"""Where v5 finds things. v5 moves v3's neume model to Hufnagel notation, on v4's
dataset (../v4-hfngl-single/dataset/glyphs.csv): v3's NeumeCNN, neume crops and
input jitter, v2's augmentation. Importing this module puts v4, v3, v2 and the
repo's scripts/ on the import path. v5's own modules are named *_multi so they
shadow none of them; v3's modules that import "paths" get this one, hence
NOTES_CSV and CKPT here."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V2 = ROOT / "experiments" / "v2-square"
V3 = ROOT / "experiments" / "v3-square-multi"
V4 = ROOT / "experiments" / "v4-hfngl-single"
DATA = ROOT / "data"
CKPT = HERE / "checkpoints"
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
V4_DATASET = V4 / "dataset"
DATASET = V4_DATASET  # v4's dataset modules (extra_line.py) import it from "paths", which is this module here
NOTES_CSV = V2 / "dataset" / "notes.csv"

for p in (ROOT / "scripts", V4, V4_DATASET, V3, V3 / "dataset", V2 / "dataset", V2):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
