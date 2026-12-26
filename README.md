# 🩻 Health AI — Tuberculosis Detection from Chest X-Rays

A convolutional neural network that classifies a chest X-ray as **tuberculosis-positive** or **normal**,
plus a browser demo that runs the trained model on any device.

**Live demo:** https://tejasravi05.github.io/Health-AI-TB-Detection/

> ⚠️ Research demo. Not a medical device, not a diagnostic tool, and not validated on any hospital's data.
> Its output must never be used to make a health decision.

---

## What is in this repo

| Path | What it is |
| --- | --- |
| `tb_detection_model.ipynb` | The original training notebook (Colab, Keras/TensorFlow). Unchanged. |
| `index.html`, `assets/` | The demo front end: upload an X-ray, get a probability. |
| `model.onnx` | The trained model exported to ONNX, int8 weights, 3.2 MB. |
| `metrics.json` | Every number the page displays, generated from the evaluation run. |
| `api/main.py` | Optional FastAPI service that serves the same `model.onnx` as a JSON API. |
| `tools/` | Scripts used to retrain, export and evaluate the shipped model. |

The notebook is the training work and it stays as it was written. Everything else is built around it.

---

## The model

A sequential CNN written from scratch in Keras:

- 4 convolution blocks — 32, 64, 128, 128 filters, 3×3, ReLU, L2 (0.001) — each followed by max pooling
- Dropout 0.5
- Flatten → Dense 512 (ReLU, L2) → Dense 1 (sigmoid)
- Binary cross-entropy, Adam, learning rate 0.001 with step decay
- RGB input, pixel values scaled to [0, 1]

There is no SVM in this project. It is a single CNN with a sigmoid output.

### Two sets of numbers, kept separate

**The notebook's own run** (recorded in the notebook's saved outputs, 224×224 input, 20 epochs):

| | |
| --- | --- |
| Test accuracy | **96.43%** |
| Test loss | 0.2238 |
| Held-out images | 280 (140 normal, 140 TB) |
| Normal — precision / recall | 0.99 / 0.94 |
| TB — precision / recall | 0.95 / 0.99 |
| Confusion matrix | TN 132, FP 8, FN 2, TP 138 |
| Inference speed | 164 ms per image (single-image predict step, Colab GPU runtime) |

**The model shipped in this repo** (`model.onnx`, retrained at 128×128 so it could be trained on a CPU
and shipped as a 3.2 MB file, then evaluated on its own 280-image held-out split):

| | |
| --- | --- |
| Accuracy | **95.36%** |
| Held-out images | 280 (140 normal, 140 TB) |
| Normal — precision / recall | 96.35% / 94.29% |
| TB — precision / recall | 94.41% / 96.43% |
| Confusion matrix | TN 132, FP 8, FN 5, TP 135 |
| Parameters | 2,601,153 |

The int8 export was checked against the float32 export on the same split: identical predictions on all
280 images. `metrics.json` holds both sets of figures and the page reads them from there.

**Read the numbers honestly.** Both rows are a random split of one public dataset, so they measure
performance on images that look like the training images. They say nothing about another hospital,
another scanner, or another population. That is why the page calls it a research demo.

---

## Dataset

[TB Chest Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset)
(public): 700 tuberculosis and 3,500 normal chest X-rays. This repo used 700 of each, split 80/20 into
1,120 training and 280 held-out images, mirroring the notebook's split. The dataset itself is not in this
repo; `tools/prep.py` expects it at `data/Normal` and `data/Tuberculosis`.

The two sample X-rays in `assets/` come from that public dataset and are included only so the demo has
something to score.

---

## Run the notebook

Open `tb_detection_model.ipynb` in Google Colab, mount Drive, point `dataset_dir` at the extracted
dataset (`Normal/` and `Tuberculosis/` folders), and run the cells in order. It preprocesses to 224×224,
trains for 20 epochs, prints the classification report and confusion matrix, and saves `Model1.h5`.

## Run the demo locally

Static site, no build step:

```bash
python3 -m http.server 8000
# open http://localhost:8000
```

The model runs in the browser with ONNX Runtime Web, so no server, no upload, and no image ever leaves
the device.

## Run the API

```bash
pip install -r api/requirements.txt
uvicorn api.main:app --port 8000
```

```bash
curl -F "file=@assets/sample-tb.png" http://localhost:8000/predict
```

```json
{"label":"tuberculosis","probability":0.9999,"threshold":0.5,"model":"tb_cnn_128_int8"}
```

---

## Retraining

```bash
cd tools
python3 prep.py     # images -> 128x128 arrays (expects data/Normal, data/Tuberculosis)
python3 train.py    # the notebook architecture, CPU
python3 export.py   # best checkpoint -> model_fp32.onnx -> model_int8.onnx, then evaluates all three
```

`train.py` checkpoints every epoch, so it can be interrupted and resumed.

---

## License and attribution

Code: MIT. Dataset images belong to their original authors (Qatar University / University of Dhaka and
 collaborators, distributed via Kaggle). Do not use this model or this page for clinical purposes.
