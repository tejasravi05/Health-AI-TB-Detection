import json, os
import numpy as np
import torch
import torch.nn as nn

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("TB_OUT_DIR", os.path.join(BASE, "out", "arrays"))
OUT = os.environ.get("TB_MODEL_DIR", os.path.join(BASE, "out"))
APP = BASE

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(6 * 6 * 128, 512)
        self.out = nn.Linear(512, 1)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = torch.relu(self.fc1(x))
        return self.out(x)

class WithProb(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
    def forward(self, x):
        return torch.sigmoid(self.net(x))

net = Net()
net.load_state_dict(torch.load(f"{OUT}/best.pt", map_location="cpu"))
net.eval()
model = WithProb(net).eval()

dummy = torch.zeros(1, 3, 128, 128)
fp32_path = f"{OUT}/model_fp32.onnx"
torch.onnx.export(model, dummy, fp32_path, input_names=["input"], output_names=["prob"],
                  opset_version=13, dynamo=False, dynamic_axes={"input": {0: "batch"}, "prob": {0: "batch"}})
print("exported", os.path.getsize(fp32_path), "bytes")

from onnxruntime.quantization import quantize_dynamic, QuantType
int8_path = f"{OUT}/model_int8.onnx"
quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QInt8, op_types_to_quantize=['MatMul','Gemm'])
print("int8", os.path.getsize(int8_path), "bytes")

X = np.load(f"{DATA}/X.npy")
y = np.load(f"{DATA}/y.npy")
split = json.load(open(f"{DATA}/split.json"))
va = np.array(split["val"])
xv = X[va].astype(np.float32) / 255.0
yv = y[va].astype(int)
xh = np.transpose(xv, (0, 3, 1, 2))

def report(probs, name):
    pred = (probs > 0.5).astype(int)
    acc = float((pred == yv).mean())
    tp = int(((pred == 1) & (yv == 1)).sum()); fn = int(((pred == 0) & (yv == 1)).sum())
    tn = int(((pred == 0) & (yv == 0)).sum()); fp = int(((pred == 1) & (yv == 0)).sum())
    r = {"name": name, "n": int(len(yv)), "accuracy": acc,
         "tb_recall": tp / max(tp + fn, 1), "tb_precision": tp / max(tp + fp, 1),
         "normal_recall": tn / max(tn + fp, 1), "normal_precision": tn / max(tn + fn, 1),
         "cm": {"tn": tn, "fp": fp, "fn": fn, "tp": tp}}
    print(name, json.dumps({k: v for k, v in r.items() if k != "cm"}), r["cm"], flush=True)
    return r

with torch.no_grad():
    tp_ = torch.sigmoid(net(torch.from_numpy(xh))).numpy().reshape(-1)
res_torch = report(tp_, "torch_fp32")

import onnxruntime as ort
def run_onnx(path):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    outs = []
    for i in range(0, len(xh), 32):
        o = sess.run(None, {inp: xh[i:i + 32]})[0]
        outs.append(np.array(o).reshape(-1))
    return np.concatenate(outs)

res_fp32 = report(run_onnx(fp32_path), "onnx_fp32")
res_int8 = report(run_onnx(int8_path), "onnx_int8")

json.dump({"torch_fp32": res_torch, "onnx_fp32": res_fp32, "onnx_int8": res_int8},
          open(f"{OUT}/eval.json", "w"), indent=1)

# pick the artifact to ship: int8 if it holds up within 1pp of fp32
ship = int8_path if res_int8["accuracy"] >= res_fp32["accuracy"] - 0.01 else fp32_path
print("shipping", ship, flush=True)

os.makedirs(f"{APP}/assets", exist_ok=True)
import shutil
shutil.copy(ship, f"{APP}/model.onnx")
print("model.onnx", os.path.getsize(f"{APP}/model.onnx"))
