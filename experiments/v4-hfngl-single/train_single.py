"""v4-hfngl-single: v2's staff-free single-note model on Hufnagel notation.

Configs (CONFIGS; ZEROSHOT is evaluated, not trained):
  v4-hfngl-single-zeroshot  v2's final model (cls_aug_bbox128_shift15) as it is
  v4-hfngl-single-scratch   v2's classifier from random weights, trained on Hufnagel only
  v4-hfngl-single-ft        v2's final model, fine-tuned on Hufnagel (10x lower learning rate)

Leave one manuscript out: each of the 6 manuscripts is the test set once, the
other 5 train the model. VAL_FRAC of the training glyphs (seeded, by glyph)
pick the epoch kept. Input and augmentation are v2's final model's: the crop of
dataset/build_single_crops.py, v2's height / shift (+-1.5 steps) / rotation /
brightness / noise jitter. With ~1,000 training glyphs a fold, batches are
smaller and epochs more than v2's.

--final trains a config on all 6 manuscripts instead (VAL_FRAC of all glyphs pick
the epoch): the model to use on new pages, <config>_all.pt. It has no test set.

    python -u train_single.py 2>&1 | tee checkpoints/train_single.log
        # -> checkpoints/<config>_<manuscript>.pt, meta.json; results/single_predictions.csv
    python -u train_single.py --final --only v4-hfngl-single-ft   # -> checkpoints/v4-hfngl-single-ft_all.pt
"""
import argparse
import csv
import json
import time

import numpy as np
import torch
import torch.nn as nn

from paths import CKPT, DATA, RESULTS, ROOT, V2
from data import batch_input, class_of  # v2's data.py
from model import STEP_MIN, StepCNNClassifier  # v2's model.py
from train import device, set_seed  # v2's train.py

CROPS = DATA / "v4_hfngl_single" / "glyphs.npz"
V2_FINAL = V2 / "checkpoints" / "cls_aug_bbox128_shift15.pt"
ZEROSHOT = "v4-hfngl-single-zeroshot"
CONFIGS = {
    "v4-hfngl-single-scratch": dict(init=None, lr=1e-3, epochs=150),
    "v4-hfngl-single-ft": dict(init=V2_FINAL, lr=1e-4, epochs=60),
}
SHIFT = 1.5 / 20  # v2's final model: +-1.5 steps of a 20-step window
BATCH, WD, VAL_FRAC, SEED = 32, 1e-4, 0.15, 42
MANUSCRIPTS = ("ms025", "ms234", "antiphonal", "nzwt_msr03", "cantus1537", "windeshemense")


def predict(model, X, dev, batch=512):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(model(batch_input(X[i:i + batch], device=dev)).argmax(1).cpu().numpy() + STEP_MIN)
    return np.concatenate(out)


def new_model(init, dev):
    m = StepCNNClassifier().to(dev)
    if init is not None:
        m.load_state_dict(torch.load(init, map_location=dev))
    return m


def train_fold(name, c, X, y, tr, va, dev):
    set_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = new_model(c["init"], dev)
    opt = torch.optim.Adam(model.parameters(), lr=c["lr"], weight_decay=WD)
    loss_fn = nn.CrossEntropyLoss()
    yt = torch.tensor(class_of(y[tr]), device=dev)
    Xt, Xv = X[tr], X[va]
    best = (-1.0, 0, None)
    for epoch in range(1, c["epochs"] + 1):
        model.train()
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            loss_fn(model(batch_input(Xt[b], rng=rng, device=dev, shift_jitter=SHIFT)), yt[b]).backward()
            opt.step()
        acc = float(np.mean(predict(model, Xv, dev) == y[va]))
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
    d = dict(np.load(CROPS))
    X = torch.tensor(d["crops"], device=dev)
    y = d["step"].astype(int)
    rows, meta_path = [], CKPT / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if args.final:
        for name in args.only:
            perm = np.random.default_rng(SEED).permutation(len(y))
            n_val = int(round(VAL_FRAC * len(y)))
            model, info = train_fold(name, CONFIGS[name], X, y, np.sort(perm[n_val:]), np.sort(perm[:n_val]), dev)
            torch.save(model.state_dict(), CKPT / f"{name}_all.pt")
            meta[f"{name}_all"] = dict(info, test=None, n_train=len(y) - n_val, n_val=n_val, **{
                k: str(v and v.relative_to(ROOT)) if k == "init" else v for k, v in CONFIGS[name].items()}, batch=BATCH, seed=SEED)
            meta_path.write_text(json.dumps(meta, indent=1))
            print(f"{name}_all: every manuscript, val {100 * info['best_val_exact']:.1f}% at epoch {info['best_epoch']}")
        return

    def record(name, test, pred):
        for i, p in zip(test, pred):
            rows.append(dict(config=name, manuscript=d["manuscript"][i], page=d["page"][i], glyph=d["glyph"][i],
                             source=d["source"][i], page_lines=d["page_lines"][i], truth=int(y[i]), pred=int(p)))

    zero = new_model(V2_FINAL, dev)
    record(ZEROSHOT, np.arange(len(y)), predict(zero, X, dev))
    for name in args.only:
        c = CONFIGS[name]
        for ms in MANUSCRIPTS:
            t0 = time.time()
            test = np.where(d["manuscript"] == ms)[0]
            train = np.where(d["manuscript"] != ms)[0]
            perm = np.random.default_rng(SEED).permutation(train)
            n_val = int(round(VAL_FRAC * len(train)))
            va, tr = np.sort(perm[:n_val]), np.sort(perm[n_val:])
            model, info = train_fold(name, c, X, y, tr, va, dev)
            torch.save(model.state_dict(), CKPT / f"{name}_{ms}.pt")
            pred = predict(model, X[test], dev)
            record(name, test, pred)
            meta[f"{name}_{ms}"] = dict(info, test=ms, n_train=len(tr), n_val=len(va), n_test=len(test), **{
                k: str(v and v.relative_to(ROOT)) if k == "init" else v for k, v in c.items()}, batch=BATCH, seed=SEED)
            meta_path.write_text(json.dumps(meta, indent=1))
            print(f"{name:26s} test {ms:14s} n={len(test):4d}  exact {100 * np.mean(pred == y[test]):5.1f}%  "
                  f"(val {100 * info['best_val_exact']:5.1f}% at epoch {info['best_epoch']})  {time.time() - t0:5.1f}s", flush=True)
    out = RESULTS / "single_predictions.csv"
    keep = [r for r in csv.DictReader(open(out))] if out.exists() else []
    keep = [r for r in keep if r["config"] not in {ZEROSHOT, *args.only}]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(keep + rows)
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
