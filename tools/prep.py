import os, sys, random, json
import numpy as np
from PIL import Image

DS = os.environ.get("TB_DATA_DIR", os.path.join(BASE, "data"))
OUT = os.environ.get("TB_OUT_DIR", os.path.join(BASE, "out", "arrays"))
SIZE = 128
N_PER_CLASS = 700
SEED = 42

os.makedirs(OUT, exist_ok=True)
random.seed(SEED)

def collect(cls):
    d = os.path.join(DS, cls)
    files = sorted(f for f in os.listdir(d) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    random.shuffle(files)
    return [os.path.join(d, f) for f in files[:N_PER_CLASS]]

norm = collect("Normal")
tb = collect("Tuberculosis")
print("normal", len(norm), "tb", len(tb), flush=True)

paths = norm + tb
labels = [0] * len(norm) + [1] * len(tb)

# stratified 80/20 split, mirroring the notebook's train_test_split(test_size=0.2)
idx0 = list(range(len(norm)))
idx1 = list(range(len(norm), len(paths)))
random.shuffle(idx0); random.shuffle(idx1)
n_val = int(round(0.2 * len(norm)))
val_idx = idx0[:n_val] + idx1[:n_val]
train_idx = idx0[n_val:] + idx1[n_val:]

X = np.zeros((len(paths), SIZE, SIZE, 3), dtype=np.uint8)
for i, p in enumerate(paths):
    im = Image.open(p).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    X[i] = np.asarray(im, dtype=np.uint8)
    if (i + 1) % 200 == 0:
        print("loaded", i + 1, flush=True)

y = np.array(labels, dtype=np.float32)
np.save(os.path.join(OUT, "X.npy"), X)
np.save(os.path.join(OUT, "y.npy"), y)
json.dump({"train": sorted(train_idx), "val": sorted(val_idx),
           "sources": {str(i): paths[i] for i in range(len(paths))},
           "size": SIZE, "seed": SEED}, open(os.path.join(OUT, "split.json"), "w"))
print("saved", X.shape, "train", len(train_idx), "val", len(val_idx), flush=True)
