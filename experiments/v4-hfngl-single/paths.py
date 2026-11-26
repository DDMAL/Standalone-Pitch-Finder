"""Where v4 finds things. v4 (and v5, which imports this module) move v2's and
v3's staff-free models to Hufnagel notation: v2's backbone, augmentation and
training loop, v3's neume model and crops, and the repo's scripts/ (IC XML and
staff readers, used to load the hand-labelled pages and to check their labels;
the models never see a staff line). Importing this module puts them all on the
import path. v4's own modules are named *_hfngl / *_single so they shadow none
of them."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V2 = ROOT / "experiments" / "v2-square"
V3 = ROOT / "experiments" / "v3-square-multi"
DATA = ROOT / "data"
CKPT = HERE / "checkpoints"
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
DATASET = HERE / "dataset"
NOTES_CSV = V2 / "dataset" / "notes.csv"  # v3's modules import it from "paths", which is this module here

for p in (ROOT / "scripts", V3, V3 / "dataset", V2 / "dataset", V2):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
