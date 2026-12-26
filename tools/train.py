"""Retrain the notebook's CNN (tb_detection_model.ipynb) on the public
TB Chest Radiography Database, on CPU, at 128x128.

Architecture is the notebook's, unchanged in structure:
  Conv2D(32)-pool, Conv2D(64)-pool, Conv2D(128)-pool, Conv2D(128)-pool,
  Dropout(0.5), Flatten, Dense(512), Dense(1, sigmoid)
  L2(0.001) on every conv and on the dense layer, Adam, binary crossentropy.
Only the input resolution differs (128 instead of 224) so it trains on a CPU.
"""
import json, time
import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(1)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("TB_OUT_DIR", os.path.join(BASE, "out", "arrays"))
OUTDIR = os.environ.get("TB_MODEL_DIR", os.path.join(BASE, "out"))
import os
os.makedirs(OUTDIR, exist_ok=True)

EPOCHS = int(os.environ.get("EPOCHS", "18"))
BATCH = int(os.environ.get("BATCH", "32"))
LR = 1e-3

X = np.load(f"{DATA}/X.npy")
y = np.load(f"{DATA}/y.npy")
split = json.load(open(f"{DATA}/split.json"))
tr, va = np.array(split["train"]), np.array(split["val"])
print("train", len(tr), "val", len(va), "shape", X.shape, flush=True)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        L2 = 1e-3
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=0), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=0), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=0), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=0), nn.ReLU(), nn.MaxPool2d(2),
        )
        # 128 -> 126 -> 63 -> 61 -> 30 -> 28 -> 14 -> 12 -> 6  => 6*6*128 = 4608
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(6 * 6 * 128, 512)
        self.out = nn.Linear(512, 1)
        self.reg = L2

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = torch.relu(self.fc1(x))
        return self.out(x)

    def l2_penalty(self):
        p = 0.0
        for m in [self.features[0], self.features[3], self.features[6], self.features[9], self.fc1, self.out]:
            p = p + (m.weight ** 2).sum()
        return p


def batches(idx, bs, shuffle=True):
    order = np.random.permutation(idx) if shuffle else idx
    for i in range(0, len(order), bs):
        b = order[i:i + bs]
        xb = torch.from_numpy(X[b].astype(np.float32) / 255.0).permute(0, 3, 1, 2)
        yb = torch.from_numpy(y[b]).view(-1, 1)
        yield xb, yb


model = Net()
opt = torch.optim.Adam(model.parameters(), lr=LR)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=6, gamma=0.1)
lossf = nn.BCEWithLogitsLoss()
n_params = sum(p.numel() for p in model.parameters())
print("params", n_params, flush=True)

best = -1.0
hist = []
start_ep = 0
CKPT = f"{OUTDIR}/ckpt.pt"
if os.path.exists(CKPT):
    ck = torch.load(CKPT, weights_only=False)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
    start_ep = ck["epoch"]; best = ck["best"]; hist = ck["hist"]
    print("resumed at epoch", start_ep, "best", best, flush=True)

for ep in range(start_ep, EPOCHS):
    t0 = time.time()
    model.train()
    tot, n = 0.0, 0
    for xb, yb in batches(tr, BATCH):
        opt.zero_grad()
        logits = model(xb)
        loss = lossf(logits, yb) + model.reg * model.l2_penalty()
        loss.backward()
        opt.step()
        tot += loss.item() * len(xb); n += len(xb)
    sched.step()
    model.eval()
    with torch.no_grad():
        probs = torch.cat([torch.sigmoid(model(xb)) for xb, _ in batches(va, 64, shuffle=False)]).view(-1).numpy()
    yv = y[va]
    pred = (probs > 0.5).astype(int)
    acc = float((pred == yv).mean())
    tp = int(((pred == 1) & (yv == 1)).sum()); fn = int(((pred == 0) & (yv == 1)).sum())
    tn = int(((pred == 0) & (yv == 0)).sum()); fp = int(((pred == 1) & (yv == 0)).sum())
    rec = tp / max(tp + fn, 1); prec = tp / max(tp + fp, 1)
    print(f"epoch {ep+1}/{EPOCHS} loss {tot/n:.4f} val_acc {acc:.4f} tb_recall {rec:.4f} tb_prec {prec:.4f} "
          f"{time.time()-t0:.0f}s", flush=True)
    hist.append({"epoch": ep + 1, "train_loss": tot / n, "val_acc": acc, "tb_recall": rec, "tb_precision": prec,
                 "cm": [[tn, fp], [fn, tp]]})
    if acc > best:
        best = acc
        torch.save(model.state_dict(), f"{OUTDIR}/best.pt")
        json.dump(hist, open(f"{OUTDIR}/history.json", "w"), indent=1)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "epoch": ep + 1, "best": best, "hist": hist}, CKPT)

print("done. best val acc", best, flush=True)
