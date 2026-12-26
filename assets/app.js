/* TB screening demo — runs the exported ONNX CNN in the browser. */
(function () {
  "use strict";

  var SIZE = 128;
  var MAX_BYTES = 12 * 1024 * 1024;
  var THRESHOLD = 0.5;
  var BORDER = 0.1;
  var OK_TYPES = ["image/png", "image/jpeg", "image/jpg", "image/webp", "image/bmp", "image/x-ms-bmp"];

  var el = function (id) { return document.getElementById(id); };

  var ui = {
    dropzone: el("dropzone"),
    fileInput: el("fileInput"),
    previewWrap: el("previewWrap"),
    preview: el("preview"),
    fileName: el("fileName"),
    fileMeta: el("fileMeta"),
    analyzeBtn: el("analyzeBtn"),
    clearBtn: el("clearBtn"),
    formError: el("formError"),
    modelStatus: el("modelStatus"),
    resultHint: el("resultHint"),
    idle: el("resultIdle"),
    loading: el("resultLoading"),
    error: el("resultError"),
    errorDetail: el("resultErrorDetail"),
    retryBtn: el("retryBtn"),
    data: el("resultData"),
    verdict: el("verdict"),
    verdictNote: el("verdictNote"),
    gaugeFill: el("gaugeFill"),
    prob: el("prob"),
    conf: el("conf")
  };

  var session = null;
  var modelPromise = null;
  var modelError = null;
  var current = null; // { bitmap, name, size, type }

  /* ---------- model ---------- */

  function loadModel() {
    if (modelPromise) return modelPromise;
    modelPromise = (async function () {
      if (!window.ort) throw new Error("The model runtime did not load (no network to the CDN?).");
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;
      ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
      var s = await ort.InferenceSession.create("model.onnx", {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all"
      });
      session = s;
      return s;
    })();
    return modelPromise;
  }

  loadModel().then(function () {
    ui.modelStatus.textContent = "Model ready";
    ui.modelStatus.style.color = "#34d399";
  }).catch(function (err) {
    modelError = err;
    ui.modelStatus.textContent = "Model unavailable";
    ui.modelStatus.style.color = "#fb7185";
    console.error(err);
  });

  /* ---------- image intake ---------- */

  function fmtBytes(b) {
    if (b < 1024) return b + " B";
    if (b < 1024 * 1024) return (b / 1024).toFixed(0) + " KB";
    return (b / (1024 * 1024)).toFixed(1) + " MB";
  }

  function showFormError(msg) {
    ui.formError.textContent = msg;
    ui.formError.hidden = false;
  }

  function clearFormError() {
    ui.formError.hidden = true;
    ui.formError.textContent = "";
  }

  function resetResult() {
    ui.idle.hidden = false;
    ui.loading.hidden = true;
    ui.error.hidden = true;
    ui.data.hidden = true;
    ui.previewWrap.classList.remove("scanning");
    ui.resultHint.textContent = "Waiting for an image";
  }

  async function acceptFile(file) {
    clearFormError();
    if (!file) return;

    var type = (file.type || "").toLowerCase();
    var looksImage = type.indexOf("image/") === 0;
    if (!looksImage) {
      var byExt = /\.(png|jpe?g|webp|bmp)$/i.test(file.name || "");
      if (!byExt) {
        showFormError("That is not an image file. Use a PNG, JPG, WEBP or BMP chest X-ray.");
        return;
      }
    }
    if (OK_TYPES.indexOf(type) === -1 && type.indexOf("image/") === 0 && !/\.(png|jpe?g|webp|bmp)$/i.test(file.name || "")) {
      showFormError("Unsupported image type (" + (type || "unknown") + "). Use PNG, JPG, WEBP or BMP.");
      return;
    }
    if (file.size > MAX_BYTES) {
      showFormError("That file is " + fmtBytes(file.size) + ". The limit is 12 MB.");
      return;
    }

    var bitmap;
    try {
      bitmap = await createImageBitmap(file);
    } catch (e) {
      try {
        bitmap = await decodeViaImg(file);
      } catch (e2) {
        showFormError("That file could not be read as an image. It may be corrupt or not really an image.");
        return;
      }
    }

    if (current && current.url) URL.revokeObjectURL(current.url);
    current = { bitmap: bitmap, name: file.name || "image", size: file.size, type: file.type || "image" };

    var url = URL.createObjectURL(file);
    current.url = url;
    ui.preview.src = url;
    ui.fileName.textContent = current.name;
    ui.fileMeta.textContent = fmtBytes(file.size) + " · " + (bitmap.width + "×" + bitmap.height) + " · will be resized to " + SIZE + "×" + SIZE;
    ui.dropzone.hidden = true;
    ui.previewWrap.hidden = false;
    ui.analyzeBtn.disabled = false;
    resetResult();
  }

  function decodeViaImg(file) {
    return new Promise(function (resolve, reject) {
      var url = URL.createObjectURL(file);
      var img = new Image();
      img.onload = function () { URL.revokeObjectURL(url); resolve(img); };
      img.onerror = function () { URL.revokeObjectURL(url); reject(new Error("decode failed")); };
      img.src = url;
    });
  }

  function clearAll() {
    if (current && current.url) URL.revokeObjectURL(current.url);
    current = null;
    ui.fileInput.value = "";
    ui.preview.removeAttribute("src");
    ui.previewWrap.hidden = true;
    ui.dropzone.hidden = false;
    ui.analyzeBtn.disabled = true;
    clearFormError();
    resetResult();
  }

  /* ---------- inference ---------- */

  function preprocess(bitmap) {
    var canvas = document.createElement("canvas");
    canvas.width = SIZE;
    canvas.height = SIZE;
    var ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, SIZE, SIZE);
    ctx.drawImage(bitmap, 0, 0, SIZE, SIZE);
    var px = ctx.getImageData(0, 0, SIZE, SIZE).data;
    var plane = SIZE * SIZE;
    var f = new Float32Array(3 * plane);
    for (var i = 0; i < plane; i++) {
      var o = i * 4;
      f[i] = px[o] / 255;
      f[plane + i] = px[o + 1] / 255;
      f[2 * plane + i] = px[o + 2] / 255;
    }
    return new ort.Tensor("float32", f, [1, 3, SIZE, SIZE]);
  }

  async function analyze() {
    if (!current) {
      showFormError("Choose a chest X-ray image first.");
      return;
    }
    clearFormError();
    ui.idle.hidden = true;
    ui.data.hidden = true;
    ui.error.hidden = true;
    ui.loading.hidden = false;
    ui.previewWrap.classList.add("scanning");
    ui.analyzeBtn.disabled = true;
    ui.resultHint.textContent = "Running…";

    try {
      var s = await loadModel();
      var tensor = preprocess(current.bitmap);
      var t0 = performance.now();
      var out = await s.run({ input: tensor });
      var dt = performance.now() - t0;
      var key = Object.keys(out)[0];
      var p = out[key].data[0];
      if (!isFinite(p)) throw new Error("The model returned no score.");
      render(p, dt);
    } catch (err) {
      console.error(err);
      ui.loading.hidden = true;
      ui.data.hidden = true;
      ui.error.hidden = false;
      ui.errorDetail.textContent = (modelError || err).message || String(err);
      ui.resultHint.textContent = "Failed";
    } finally {
      ui.previewWrap.classList.remove("scanning");
      ui.analyzeBtn.disabled = false;
    }
  }

  function pct(x) { return (x * 100).toFixed(1) + "%"; }

  function render(p, ms) {
    ui.loading.hidden = true;
    ui.error.hidden = true;
    ui.data.hidden = false;

    var positive = p >= THRESHOLD;
    var borderline = Math.abs(p - THRESHOLD) < BORDER;

    ui.verdict.textContent = positive ? "Tuberculosis pattern detected" : "No tuberculosis pattern detected";
    ui.verdict.className = "verdict " + (borderline ? "borderline" : positive ? "positive" : "negative");

    var note;
    if (borderline) {
      note = "The score sits close to the 0.50 decision line, so this result is inconclusive. Research output only.";
    } else if (positive) {
      note = "The network scored this image above the 0.50 threshold. Research output only, not a diagnosis.";
    } else {
      note = "The network scored this image below the 0.50 threshold. Research output only; a negative score does not rule out tuberculosis.";
    }
    ui.verdictNote.textContent = note;

    ui.gaugeFill.style.width = Math.max(1.5, Math.min(100, p * 100)) + "%";
    ui.gaugeFill.style.background = borderline ? "#fbbf24" : positive ? "#fb7185" : "#34d399";

    ui.prob.textContent = pct(p);
    ui.conf.textContent = pct(Math.max(p, 1 - p));
    ui.resultHint.textContent = "Scored in " + Math.round(ms) + " ms";
  }

  /* ---------- wiring ---------- */

  ui.dropzone.addEventListener("click", function () { ui.fileInput.click(); });
  ui.dropzone.addEventListener("keydown", function (e) {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); ui.fileInput.click(); }
  });
  ui.fileInput.addEventListener("change", function (e) {
    if (e.target.files && e.target.files[0]) acceptFile(e.target.files[0]);
  });

  ["dragenter", "dragover"].forEach(function (ev) {
    ui.dropzone.addEventListener(ev, function (e) {
      e.preventDefault();
      ui.dropzone.classList.add("dragging");
    });
  });
  ["dragleave", "drop"].forEach(function (ev) {
    ui.dropzone.addEventListener(ev, function (e) {
      e.preventDefault();
      ui.dropzone.classList.remove("dragging");
    });
  });
  ui.dropzone.addEventListener("drop", function (e) {
    var dt = e.dataTransfer;
    if (dt && dt.files && dt.files[0]) acceptFile(dt.files[0]);
  });
  window.addEventListener("dragover", function (e) { e.preventDefault(); });
  window.addEventListener("drop", function (e) { e.preventDefault(); });

  ui.analyzeBtn.addEventListener("click", analyze);
  ui.clearBtn.addEventListener("click", clearAll);
  ui.retryBtn.addEventListener("click", function () {
    ui.error.hidden = true;
    ui.idle.hidden = false;
    ui.resultHint.textContent = "Waiting for an image";
  });

  Array.prototype.forEach.call(document.querySelectorAll(".chip"), function (chip) {
    chip.addEventListener("click", async function () {
      var url = chip.getAttribute("data-sample");
      var label = chip.getAttribute("data-label") || "sample";
      clearFormError();
      chip.disabled = true;
      try {
        var res = await fetch(url);
        if (!res.ok) throw new Error("sample missing");
        var blob = await res.blob();
        var f = new File([blob], label.toLowerCase().replace(/\s+/g, "-") + ".png", { type: "image/png" });
        await acceptFile(f);
        analyze();
      } catch (e) {
        showFormError("Could not load the sample image. Pick a file from your device instead.");
      } finally {
        chip.disabled = false;
      }
    });
  });

  /* ---------- metrics from metrics.json ---------- */

  fetch("metrics.json").then(function (r) { return r.json(); }).then(function (m) {
    var d = m.deployed, n = m.notebook;
    el("statNotebookAcc").textContent = pct(n.accuracy);
    el("statNotebookSub").textContent = "notebook's own run, " + n.n + " images";
    el("statDeployedAcc").textContent = pct(d.accuracy);
    el("statDeployedSub").textContent = "this model, " + d.n + " held-out images";
    el("statRecall").textContent = pct(d.tb_recall);
    el("statRecallSub").textContent = "of TB cases caught, at 0.50";
    el("statParams").textContent = m.params.toLocaleString("en-US");
    el("statParamsSub").textContent = m.size_mb + " MB int8, in-browser";
    el("cmTN").textContent = d.cm.tn;
    el("cmFP").textContent = d.cm.fp;
    el("cmFN").textContent = d.cm.fn;
    el("cmTP").textContent = d.cm.tp;
    el("mNormPrec").textContent = pct(d.normal_precision);
    el("mNormRec").textContent = pct(d.normal_recall);
    el("mTbPrec").textContent = pct(d.tb_precision);
    el("mTbRec").textContent = pct(d.tb_recall);
  }).catch(function () {
    el("statNotebookAcc").textContent = "—";
  });
})();
