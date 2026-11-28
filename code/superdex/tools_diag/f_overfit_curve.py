"""Overfitting check for f (diagnostic only, writes nothing over existing models).
Re-trains the f v4 configuration (dataset_mu1_v4, budget 100 + train_bt + train_p, seed 0, same FNet/AdamW/batch 512)
and logs train vs held-out BCE and micro F1 every 250 steps, continuing past the fixed 4000 steps to 16000.
usage (from the penlen superdex dir): python f_curve.py <out.json>"""
import json
import sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, "tools")
from train_f import THRESH, features, f1_scores, FNet  # noqa: E402

torch.set_num_threads(4)
d = dict(np.load("runs/pairs_v4/dataset_mu1_v4.npz"))
split, ep = d["split"], d["episode"]
y_all = d["resync_contact"] >= THRESH
rows = {s: np.nonzero(split == s)[0] for s in ("train", "train_bt", "train_p", "val", "shift", "shift_p")}
train_eps = list(dict.fromkeys(ep[rows["train"]].tolist()))
sel = np.concatenate([rows["train"][np.isin(ep[rows["train"]], train_eps[:100])], rows["train_bt"], rows["train_p"]])
xtr, ytr = features(d, sel), y_all[sel]
ev = {s: (torch.from_numpy(features(d, rows[s])), y_all[rows[s]]) for s in ("val", "shift", "shift_p")}
torch.manual_seed(0); rng = np.random.default_rng(0)
net = FNet(xtr.shape[1], xtr.mean(0), xtr.std(0) + 1e-3)
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
xt, yt = torch.from_numpy(xtr), torch.from_numpy(ytr.astype(np.float32))
bce = nn.functional.binary_cross_entropy_with_logits
curve = []
for it in range(1, 16001):
    b = torch.from_numpy(rng.integers(0, len(xt), 512))
    loss = bce(net(xt[b]), yt[b]); opt.zero_grad(); loss.backward(); opt.step()
    if it % 250 == 0:
        with torch.no_grad():
            lt = net(xt); r = {"step": it, "train_bce": float(bce(lt, yt)), "train_f1": f1_scores((lt > 0).numpy(), ytr)["micro_f1_ex_pen"]}
            for s, (x, y) in ev.items():
                lo = net(x); r[f"{s}_bce"] = float(bce(lo, torch.from_numpy(y.astype(np.float32)))); r[f"{s}_f1"] = f1_scores((lo > 0).numpy(), y)["micro_f1_ex_pen"]
        curve.append(r); print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
json.dump({"train_rows": int(len(sel)), "curve": curve}, open(sys.argv[1], "w"), indent=1)
