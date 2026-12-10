"""v2's final single-note model, retrained on square notation with synthetic
5-line staves (dataset/build_square_5line.py), as the start for Hufnagel.

Every square-notation staff has 4 lines, so v2's model never had to count them,
and on Hufnagel's 5-line staves it reads most notes one line low. Here each
epoch swaps a training glyph for its 5-line variant with probability
EXTRA_LINE: half the glyphs are on 5-line staves. Everything else is v2's
cls_aug_bbox128_shift15 (train.py): data, split, model, augmentation, optimizer,
epochs, seed, and the epoch kept, the best on v2's (real, 4-line) validation set.

    python -u pretrain_square_5line.py 2>&1 | tee checkpoints/pretrain_square_5line.log
        # -> checkpoints/cls_aug_bbox128_shift15_5line.pt; its square test score in meta.json
"""
import json
import time

import numpy as np
import torch
import torch.nn as nn

from paths import CKPT, DATA
from data import batch_input, class_of, load  # v2's data.py
from train import (BATCH, CONFIGS, EPOCHS, LR, MANUSCRIPTS, SEED, WD, build_model, device,  # v2's train.py
                   exact_by_manuscript, predict_steps, set_seed)

BASE = "cls_aug_bbox128_shift15"  # v2's final model
NAME = f"{BASE}_5line"
VARIANTS = DATA / "v4_square_5line"
EXTRA_LINE = 0.5


def main():
    c = CONFIGS[BASE]
    dev = device()
    tr, va, te = (load(MANUSCRIPTS, s, crops_dir=c["crops"]) for s in ("train", "val", "test"))
    v = [dict(np.load(VARIANTS / f"{ms}_train.npz")) for ms in MANUSCRIPTS]  # in load()'s order
    v = {k: np.concatenate([p[k] for p in v]) for k in v[0]}
    assert len(v["has"]) == len(tr["step"])
    print(f"training {NAME} (device {dev}): {len(tr['step'])} single-note glyphs, {v['has'].sum()} with a "
          f"5-line variant, swapped with probability {EXTRA_LINE}", flush=True)
    set_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = build_model(BASE).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    loss_fn = nn.CrossEntropyLoss()
    X, X5 = torch.tensor(tr["crops"], device=dev), torch.tensor(v["crops"], device=dev)
    y, y5 = torch.tensor(class_of(tr["step"]), device=dev), torch.tensor(class_of(v["step"]), device=dev)
    has = torch.tensor(v["has"], device=dev)
    Xva = torch.tensor(va["crops"], device=dev)
    best, history = (-1.0, None), []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        t0, total = time.time(), 0.0
        perm = torch.randperm(len(X), device=dev)
        for i in range(0, len(X), BATCH):
            b = perm[i:i + BATCH]
            swap = has[b] & torch.tensor(rng.random(len(b)) < EXTRA_LINE, device=dev)
            xb = torch.where(swap[:, None, None], X5[b], X[b])
            yb = torch.where(swap, y5[b], y[b])
            xb = batch_input(xb, rng=rng, device=dev, out_h=c["out_h"], shift_jitter=c["shift"])
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        pred = predict_steps(model, Xva, True, dev, out_h=c["out_h"])
        acc = float(np.mean(pred == va["step"]))
        per = exact_by_manuscript(pred, va)
        history.append(dict(epoch=epoch, loss=total / len(X), val_exact=acc, **{f"val_{k}": x for k, x in per.items()}))
        flag = ""
        if acc > best[0]:
            best = (acc, epoch)
            torch.save(model.state_dict(), CKPT / f"{NAME}.pt")
            flag = " *"
        print(f"  {NAME} epoch {epoch:2d}  loss {total / len(X):.4f}  val exact {100 * acc:5.2f}% "
              f"(E {100 * per['einsiedeln']:5.2f}, M {100 * per['ms73']:5.2f})  {time.time() - t0:4.1f}s{flag}", flush=True)
    model.load_state_dict(torch.load(CKPT / f"{NAME}.pt", map_location=dev))
    pred = predict_steps(model, torch.tensor(te["crops"], device=dev), True, dev, out_h=c["out_h"])
    test = float(np.mean(pred == te["step"]))
    meta_path = CKPT / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta[NAME] = dict(base=BASE, extra_line=EXTRA_LINE, variants=VARIANTS.name, best_epoch=best[1],
                      best_val_exact=best[0], square_test_exact=test, n_train=len(tr["step"]),
                      n_variants=int(v["has"].sum()), seed=SEED, epochs=EPOCHS, batch=BATCH, lr=LR, weight_decay=WD,
                      history=history)
    meta_path.write_text(json.dumps(meta, indent=1))
    print(f"{NAME}: best val exact {100 * best[0]:.2f}% at epoch {best[1]}; square test {100 * test:.2f}% "
          f"(v2's {BASE}: 98.8%)", flush=True)


if __name__ == "__main__":
    main()
