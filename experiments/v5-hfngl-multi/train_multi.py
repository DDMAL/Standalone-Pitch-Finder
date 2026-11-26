"""v5-hfngl-multi: v3's neume model on Hufnagel notation, every glyph (single-
and multi-note) read from its IC box (MEI 001v: its neume box), every note's
step out of one model.

Configs (CONFIGS; ZEROSHOT is evaluated, not trained):
  v5-hfngl-multi-zeroshot  v3's final model (neume_pairs_w02_c16) as it is
  v5-hfngl-multi-scratch   NeumeCNN (16 columns) from random weights, Hufnagel only
  v5-hfngl-multi-ft        v3's final model, fine-tuned on Hufnagel (10x lower learning rate)

Both trained configs use v3's final recipe: margin jitter, spacing jitter,
pseudo-neumes from neighbouring glyphs (of the training manuscripts only), and
each epoch's glyphs drawn with weight (contour count)^-SHAPE_WEIGHT.
Leave one manuscript out, as v4: VAL_FRAC of the training glyphs (real ones
only) pick the epoch kept, where the most validation glyphs come out entirely right.

--final trains a config on all 6 manuscripts instead (VAL_FRAC of all glyphs pick
the epoch): the model to use on new pages, <config>_all.pt. It has no test set.

    python -u train_multi.py 2>&1 | tee checkpoints/train_multi.log
        # -> checkpoints/<config>_<manuscript>.pt, meta.json; results/multi_predictions.csv
    python -u train_multi.py --final --only v5-hfngl-multi-ft   # -> checkpoints/v5-hfngl-multi-ft_all.pt
"""
import argparse
import collections
import csv
import json
import time

import numpy as np
import torch
import torch.nn as nn

from paths import CKPT, DATA, RESULTS, ROOT, V3
from neume_data import PAD, model_input, neume_exact, predict_neumes, slot_classes  # v3
from neume_model import MAX_NOTES, NONE, NeumeCNN  # v3
from train import device, set_seed  # v2's train.py

CROPS = DATA / "v5_hfngl_neumes"
V3_FINAL = V3 / "checkpoints" / "neume_pairs_w02_c16.pt"
ZEROSHOT = "v5-hfngl-multi-zeroshot"
CONFIGS = {
    "v5-hfngl-multi-scratch": dict(init=None, lr=1e-3, epochs=120),
    "v5-hfngl-multi-ft": dict(init=V3_FINAL, lr=1e-4, epochs=50),
}
INPUT = dict(shift=1.5 / 20, margin_jitter=(-0.25, 0.6), hscale_jitter=(0.7, 1.4))  # v3's final model
SHAPE_WEIGHT, POOL_COLS = 0.2, 16
BATCH, WD, VAL_FRAC, SEED = 32, 1e-4, 0.15, 42
MANUSCRIPTS = ("ms025", "ms234", "antiphonal", "nzwt_msr03", "cantus1537", "windeshemense")
GEOM = ("box_l", "box_r", "unit_px")


def contour(steps, n):
    s = [int(v) for v in steps[:n]]
    return "".join("u" if b > a else "d" if b < a else "s" for a, b in zip(s, s[1:]))


def new_model(init, dev):
    m = NeumeCNN(POOL_COLS).to(dev)
    if init is not None:
        m.load_state_dict(torch.load(init, map_location=dev))
    return m


def tensors(d, idx, dev):
    return (torch.tensor(d["crops"][idx], device=dev),
            tuple(torch.tensor(d[k][idx], dtype=torch.float32, device=dev) for k in GEOM))


def train_fold(c, g, p, tr, va, pair_idx, dev):
    set_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = new_model(c["init"], dev)
    opt = torch.optim.Adam(model.parameters(), lr=c["lr"], weight_decay=WD)
    loss_fn = nn.CrossEntropyLoss()
    pool = {k: np.concatenate([g[k][tr], p[k][pair_idx]]) for k in ("crops", "steps", "n_notes", *GEOM)}
    X, geom = tensors(pool, slice(None), dev)
    y = torch.tensor(slot_classes(pool["steps"]), device=dev)
    keys = [contour(s, n) for s, n in zip(pool["steps"], pool["n_notes"])]
    count = collections.Counter(keys)
    weights = torch.tensor([count[k] ** -SHAPE_WEIGHT for k in keys], dtype=torch.float32, device=dev)
    Xv, geom_v = tensors(g, va, dev)
    dv = {k: g[k][va] for k in ("steps", "n_notes")}
    best = (-1.0, 0, None)
    for epoch in range(1, c["epochs"] + 1):
        model.train()
        perm = torch.multinomial(weights, len(tr), replacement=True)
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            xb = model_input(INPUT, X[b], tuple(v[b] for v in geom), rng=rng, dev=dev)
            opt.zero_grad()
            (loss_fn(model(xb).reshape(-1, NONE + 1), y[b].reshape(-1)) * MAX_NOTES).backward()
            opt.step()
        acc = float(neume_exact(*predict_neumes(model, Xv, dev, INPUT, geom_v), dv).mean())
        if acc > best[0]:
            best = (acc, epoch, {k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[2])
    return model, dict(best_epoch=best[1], best_val_exact=best[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(CONFIGS), default=list(CONFIGS))
    ap.add_argument("--final", action="store_true", help="train on every manuscript -> <config>_all.pt")
    args = ap.parse_args()
    dev = device()
    g, p = dict(np.load(CROPS / "glyphs.npz")), dict(np.load(CROPS / "pairs.npz"))
    rows, meta_path = [], CKPT / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if args.final:
        for name in args.only:
            c = CONFIGS[name]
            perm = np.random.default_rng(SEED).permutation(len(g["n_notes"]))
            n_val = int(round(VAL_FRAC * len(perm)))
            va, tr = np.sort(perm[:n_val]), np.sort(perm[n_val:])
            model, info = train_fold(c, g, p, tr, va, np.arange(len(p["n_notes"])), dev)
            torch.save(model.state_dict(), CKPT / f"{name}_all.pt")
            meta[f"{name}_all"] = dict(info, test=None, n_train=len(tr), n_pairs=len(p["n_notes"]), n_val=len(va),
                                       init=str(c["init"] and c["init"].relative_to(ROOT)), lr=c["lr"], epochs=c["epochs"], batch=BATCH, seed=SEED,
                                       shape_weight=SHAPE_WEIGHT, pool_cols=POOL_COLS, **INPUT)
            meta_path.write_text(json.dumps(meta, indent=1))
            print(f"{name}_all: every manuscript, val {100 * info['best_val_exact']:.1f}% at epoch {info['best_epoch']}")
        return

    def record(name, test, steps, n):
        for i, s, k in zip(test, steps, n):
            rows.append(dict(config=name, manuscript=g["manuscript"][i], page=g["page"][i], glyph=g["glyph_id"][i],
                             source=g["source"][i], page_lines=g["page_lines"][i], n_true=int(g["n_notes"][i]),
                             steps_true=" ".join(str(v) for v in g["steps"][i][:g["n_notes"][i]]),
                             n_pred=int(k), steps_pred=" ".join(str(v) for v in s[:k])))

    allidx = np.arange(len(g["n_notes"]))
    X, geom = tensors(g, allidx, dev)
    record(ZEROSHOT, allidx, *predict_neumes(new_model(V3_FINAL, dev), X, dev, INPUT, geom))
    for name in args.only:
        c = CONFIGS[name]
        for ms in MANUSCRIPTS:
            t0 = time.time()
            test = np.where(g["manuscript"] == ms)[0]
            train = np.where(g["manuscript"] != ms)[0]
            perm = np.random.default_rng(SEED).permutation(train)
            n_val = int(round(VAL_FRAC * len(train)))
            va, tr = np.sort(perm[:n_val]), np.sort(perm[n_val:])
            pair_idx = np.where(p["manuscript"] != ms)[0]
            model, info = train_fold(c, g, p, tr, va, pair_idx, dev)
            torch.save(model.state_dict(), CKPT / f"{name}_{ms}.pt")
            Xt, gt = tensors(g, test, dev)
            steps, n = predict_neumes(model, Xt, dev, INPUT, gt)
            record(name, test, steps, n)
            ok = neume_exact(steps, n, {k: g[k][test] for k in ("steps", "n_notes")})
            meta[f"{name}_{ms}"] = dict(info, test=ms, n_train=len(tr), n_pairs=len(pair_idx), n_val=len(va),
                                        n_test=len(test), init=str(c["init"] and c["init"].relative_to(ROOT)), lr=c["lr"], epochs=c["epochs"],
                                        batch=BATCH, seed=SEED, shape_weight=SHAPE_WEIGHT, pool_cols=POOL_COLS,
                                        **{k: v for k, v in INPUT.items()})
            meta_path.write_text(json.dumps(meta, indent=1))
            print(f"{name:24s} test {ms:14s} n={len(test):4d}  glyphs entirely right {100 * ok.mean():5.1f}%  "
                  f"(val {100 * info['best_val_exact']:5.1f}% at epoch {info['best_epoch']})  {time.time() - t0:5.1f}s", flush=True)
    out = RESULTS / "multi_predictions.csv"
    keep = [r for r in csv.DictReader(open(out))] if out.exists() else []
    keep = [r for r in keep if r["config"] not in {ZEROSHOT, *args.only}]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(keep + rows)
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
