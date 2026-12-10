"""v3's final neume model, retrained on square notation with synthetic 5-line
staves (v4's dataset/build_square_5line.py), as the start for Hufnagel.

As v4's pretrain_square_5line.py: each epoch swaps a real training neume for
its 5-line variant with probability EXTRA_LINE (pseudo-neumes have none).
Everything else is v3's neume_pairs_w02_c16 (train_neume.py): data, split,
pseudo-neumes, rare-shape sampling, model, augmentation, optimizer, epochs,
seed, and the epoch kept, the most (real, 4-line) validation neumes entirely
right. The variants stay in host memory and go to the GPU a batch at a time:
with them on the GPU too, the run outgrew a 16 GB machine.

    python -u pretrain_square_5line.py 2>&1 | tee checkpoints/pretrain_square_5line.log
        # -> checkpoints/neume_pairs_w02_c16_5line.pt; its square test scores in meta.json
"""
import collections
import json
import time

import numpy as np
import torch
import torch.nn as nn

from paths import CKPT, DATA
from neume_data import geom_of, load_neumes, model_input, neume_exact, predict_neumes, slot_classes  # v3
from neume_model import MAX_NOTES, NONE, NeumeCNN  # v3
from train_neume import CONFIGS, contour  # v3
from train import BATCH, EPOCHS, LR, SEED, WD, device, set_seed  # v2

BASE = "neume_pairs_w02_c16"  # v3's final model
NAME = f"{BASE}_5line"
VARIANTS = DATA / "v5_square_5line"
EXTRA_LINE = 0.5
MANUSCRIPTS = ("einsiedeln", "ms73")


def main():
    c = CONFIGS[BASE]
    dev = device()
    tr, va = (load_neumes(s, crops_dir=c["crops"]) for s in ("train", "val"))
    v = [dict(np.load(VARIANTS / f"{ms}_train.npz")) for ms in MANUSCRIPTS]  # in load_neumes' order
    v = {k: np.concatenate([p[k] for p in v]) for k in v[0]}
    n_real = len(tr["n_notes"])
    assert len(v["has"]) == n_real
    pr = load_neumes("train", crops_dir=c["pairs"])
    X = torch.cat([torch.from_numpy(tr.pop("crops")), torch.from_numpy(pr.pop("crops"))]).to(dev)
    tr = {k: np.concatenate([tr[k], pr[k]]) for k in tr}
    print(f"training {NAME} (device {dev}): {n_real} neumes + {len(pr['n_notes'])} pseudo-neumes, "
          f"{v['has'].sum()} with a 5-line variant, swapped with probability {EXTRA_LINE}", flush=True)
    del pr
    set_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = NeumeCNN(c["pool_cols"]).to(dev)
    keys = [contour(s, n) for s, n in zip(tr["steps"], tr["n_notes"])]
    count = collections.Counter(keys)
    weights = torch.tensor([count[k] ** -c["shape_weight"] for k in keys], dtype=torch.float32, device=dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    loss_fn = nn.CrossEntropyLoss()
    y = torch.tensor(slot_classes(tr["steps"]), device=dev)
    n_pool = len(y)
    has = torch.zeros(n_pool, dtype=torch.bool, device=dev)
    has[:n_real] = torch.tensor(v["has"], device=dev)
    X5 = torch.from_numpy(v.pop("crops"))  # host memory; real neumes only: index < n_real
    y5 = torch.tensor(slot_classes(v["steps"]), device=dev)
    Xva = torch.tensor(va["crops"], device=dev)
    g, gva = geom_of(tr, dev), geom_of(va, dev)
    best, history = (-1.0, None), []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        t0, total = time.time(), 0.0
        perm = torch.multinomial(weights, n_real, replacement=True)
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            swap = has[b] & torch.tensor(rng.random(len(b)) < EXTRA_LINE, device=dev)
            crops, yb = X[b], y[b]
            if swap.any():
                crops, yb = crops.clone(), yb.clone()
                crops[swap] = X5[b[swap].cpu()].to(dev)
                yb[swap] = y5[b[swap]]
            xb = model_input(c, crops, tuple(t[b] for t in g), rng=rng, dev=dev)
            opt.zero_grad()
            loss = loss_fn(model(xb).reshape(-1, NONE + 1), yb.reshape(-1)) * MAX_NOTES
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        total *= n_pool / len(perm)
        steps, n = predict_neumes(model, Xva, dev, c, gva)
        ok = neume_exact(steps, n, va)
        acc = float(ok.mean())
        multi = float(ok[va["n_notes"] > 1].mean())
        history.append(dict(epoch=epoch, loss=total / n_pool, val_neume_exact=acc, val_multi_exact=multi))
        flag = ""
        if acc > best[0]:
            best = (acc, epoch)
            torch.save(model.state_dict(), CKPT / f"{NAME}.pt")
            flag = " *"
        print(f"  {NAME} epoch {epoch:2d}  loss {total / n_pool:.4f}  val neumes right {100 * acc:5.2f}% "
              f"(multi-note {100 * multi:5.2f})  {time.time() - t0:4.1f}s{flag}", flush=True)
    model.load_state_dict(torch.load(CKPT / f"{NAME}.pt", map_location=dev))
    del X, X5, Xva
    te = load_neumes("test", crops_dir=c["crops"])
    steps, n = predict_neumes(model, torch.tensor(te["crops"], device=dev), dev, c, geom_of(te, dev))
    ok = neume_exact(steps, n, te)
    test, test_multi = float(ok.mean()), float(ok[te["n_notes"] > 1].mean())
    meta_path = CKPT / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta[NAME] = dict(base=BASE, extra_line=EXTRA_LINE, variants=VARIANTS.name, best_epoch=best[1],
                      best_val_neume_exact=best[0], square_test_neume_exact=test, square_test_multi_exact=test_multi,
                      n_train=n_real, n_variants=int(v["has"].sum()), seed=SEED, epochs=EPOCHS, batch=BATCH, lr=LR,
                      weight_decay=WD, history=history)
    meta_path.write_text(json.dumps(meta, indent=1))
    print(f"{NAME}: best val {100 * best[0]:.2f}% at epoch {best[1]}; square test: neumes {100 * test:.2f}%, "
          f"multi-note {100 * test_multi:.2f}% (v3's {BASE}: multi-note 92.4%)", flush=True)


if __name__ == "__main__":
    main()
