"""v4-hfngl-single: v2's staff-free single-note model on Hufnagel notation.

Configs (CONFIGS; ZEROSHOT is evaluated, not trained):
  v4-hfngl-single-zeroshot  v2's final model (cls_aug_bbox128_shift15) as it is
  v4-hfngl-single-scratch   v2's classifier from random weights, trained on Hufnagel only
  v4-hfngl-single-ft        v2's final model, fine-tuned on Hufnagel (10x lower learning rate)
  v4-hfngl-single-*-5line   the same, with synthetic 5-line staves: each epoch, a training
                            glyph on a 4-line staff is swapped for one of its 5-line variants
                            (dataset/extra_line.py) with probability extra_line
  v4-hfngl-single-*-45line  both ways (cut_line): a glyph on a 5-line staff is also swapped
                            for one of its 4-line variants, so that whatever the manuscripts,
                            half the training glyphs are on either staff
  v4-hfngl-single-*-sq5     starting from v2's model retrained on square notation with
                            synthetic 5-line staves (pretrain_square_5line.py); epochs=0
                            evaluates it as it is (zero-shot)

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
V2_SQ5 = CKPT / "cls_aug_bbox128_shift15_5line.pt"  # pretrain_square_5line.py
ZEROSHOT = "v4-hfngl-single-zeroshot"
CONFIGS = {
    "v4-hfngl-single-scratch": dict(init=None, lr=1e-3, epochs=150),
    "v4-hfngl-single-ft": dict(init=V2_FINAL, lr=1e-4, epochs=60),
    "v4-hfngl-single-scratch-5line": dict(init=None, lr=1e-3, epochs=150, extra_line=0.5),
    "v4-hfngl-single-ft-5line": dict(init=V2_FINAL, lr=1e-4, epochs=60, extra_line=0.5),
    "v4-hfngl-single-scratch-45line": dict(init=None, lr=1e-3, epochs=150, extra_line=0.5, cut_line=True),
    "v4-hfngl-single-ft-45line": dict(init=V2_FINAL, lr=1e-4, epochs=60, extra_line=0.5, cut_line=True),
    "v4-hfngl-single-zeroshot-sq5": dict(init=V2_SQ5, epochs=0),
    "v4-hfngl-single-ft-sq5": dict(init=V2_SQ5, lr=1e-4, epochs=60),
    "v4-hfngl-single-ft-sq5-45line": dict(init=V2_SQ5, lr=1e-4, epochs=60, extra_line=0.5, cut_line=True),
}
KINDS = ("below", "above")  # dataset/extra_line.py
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


def swap_extra_line(idx, p, extra, rng):
    """For glyph indices idx, which crop to train on: 0 the real one, 1 + k its 5-line variant
    KINDS[k], drawn with probability p among the variants the glyph has."""
    has = np.stack([extra[k][2][idx] for k in KINDS], 1)
    pick = np.argmax(rng.random(has.shape) * has, 1)  # a random variant the glyph has
    return np.where((rng.random(len(idx)) < p) & has.any(1), 1 + pick, 0)


def load_extra(d, dev, cut_line):
    """{kind: (crops tensor, steps, has)}: the 5-line variants of 4-line glyphs, and with cut_line
    also the 4-line variants of 5-line glyphs (a glyph has one or the other, never both)."""
    out = {}
    for k in KINDS:
        crops, steps, has = d[f"crops_{k}"], d[f"step_{k}"].astype(int), d[f"has_{k}"]
        if cut_line:
            crops = np.where(has[:, None, None], crops, d[f"crops_cut_{k}"])
            steps = np.where(has, steps, d[f"step_cut_{k}"].astype(int))
            has = has | d[f"has_cut_{k}"]
        out[k] = (torch.tensor(crops, device=dev), steps, has)
    return out


def train_fold(name, c, X, y, tr, va, dev, extra=None):
    """extra: {kind: (crops tensor, steps, has)} for configs with extra_line."""
    set_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = new_model(c["init"], dev)
    opt = torch.optim.Adam(model.parameters(), lr=c["lr"], weight_decay=WD)
    loss_fn = nn.CrossEntropyLoss()
    best = (-1.0, 0, None)
    for epoch in range(1, c["epochs"] + 1):
        model.train()
        perm = torch.randperm(len(tr), device=dev).cpu().numpy()
        for i in range(0, len(perm), BATCH):
            b = tr[perm[i:i + BATCH]]
            xb, yb = X[b].clone(), y[b].copy()
            if c.get("extra_line"):
                which = swap_extra_line(b, c["extra_line"], extra, rng)
                for k, kind in enumerate(KINDS):
                    sel = which == 1 + k
                    xb[torch.tensor(sel, device=dev)] = extra[kind][0][b[sel]]
                    yb[sel] = extra[kind][1][b[sel]]
            opt.zero_grad()
            yt = torch.tensor(class_of(yb), device=dev)
            loss_fn(model(batch_input(xb, rng=rng, device=dev, shift_jitter=SHIFT)), yt).backward()
            opt.step()
        acc = float(np.mean(predict(model, X[va], dev) == y[va]))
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
    extra = {cut: load_extra(d, dev, cut) for cut in (False, True)}
    rows, meta_path = [], CKPT / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if args.final:
        for name in [n for n in args.only if CONFIGS[n]["epochs"]]:
            perm = np.random.default_rng(SEED).permutation(len(y))
            n_val = int(round(VAL_FRAC * len(y)))
            c = CONFIGS[name]
            model, info = train_fold(name, c, X, y, np.sort(perm[n_val:]), np.sort(perm[:n_val]), dev,
                                     extra[bool(c.get("cut_line"))])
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
        if not c["epochs"]:  # a model as it is: every glyph, no folds
            record(name, np.arange(len(y)), predict(new_model(c["init"], dev), X, dev))
            print(f"{name:26s} every glyph  exact {100 * np.mean(np.array([r['pred'] for r in rows if r['config'] == name]) == y):5.1f}%", flush=True)
            continue
        for ms in MANUSCRIPTS:
            t0 = time.time()
            test = np.where(d["manuscript"] == ms)[0]
            train = np.where(d["manuscript"] != ms)[0]
            perm = np.random.default_rng(SEED).permutation(train)
            n_val = int(round(VAL_FRAC * len(train)))
            va, tr = np.sort(perm[:n_val]), np.sort(perm[n_val:])
            model, info = train_fold(name, c, X, y, tr, va, dev, extra[bool(c.get("cut_line"))])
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
