// In-browser tooth segmentation + FDI numbering with ONNX Runtime Web.
// Mirrors dentalseg/onnx_infer.py (which is tested against Ultralytics).
"use strict";

const MODEL_FILE = "yolo26s-seg-teeth-fp16w.onnx";   // weights stored as float16: 21 MB, same predictions
const MODEL_SOURCES = [
  `https://huggingface.co/Waheed007/dental-teeth-yolo26s-seg/resolve/main/${MODEL_FILE}`,  // CDN, usually faster
  `models/${MODEL_FILE}`,                                                                    // GitHub Pages copy
];
const CACHE_NAME = "dental-model-v1";
const IN_W = 1024, IN_H = 512, NC = 32, NM = 32, IOU = 0.5, MAX_DET = 300;
const FDI = [18,17,16,15,14,13,12,11,21,22,23,24,25,26,27,28,38,37,36,35,34,33,32,31,41,42,43,44,45,46,47,48];
const TYPES = ["central incisor","lateral incisor","canine","first premolar","second premolar","first molar","second molar","third molar"];
const QUAD = {1:"upper right",2:"upper left",3:"lower left",4:"lower right"};
// quadrant hues; neighbouring teeth alternate lightness so they stay distinguishable
const HUE = {1: 262, 2: 172, 3: 32, 4: 338};

const $ = (id) => document.getElementById(id);
let session = null, currentImage = null;

function toothName(fdi) { return `${QUAD[Math.floor(fdi / 10)]} ${TYPES[fdi % 10 - 1]}`; }
function toothColor(fdi, alpha = 1) {
  const light = fdi % 2 ? 58 : 44;
  return `hsla(${HUE[Math.floor(fdi / 10)]}, 72%, ${light}%, ${alpha})`;
}
function rgbOf(fdi) {
  const c = document.createElement("canvas").getContext("2d");
  c.fillStyle = toothColor(fdi); c.fillRect(0, 0, 1, 1);
  return c.getImageData(0, 0, 1, 1).data;
}
const RGB = Object.fromEntries(FDI.map((f) => [f, rgbOf(f)]));

function setStatus(text, kind = "") { const s = $("status"); s.textContent = text; s.dataset.kind = kind; }

async function download(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const total = Number(res.headers.get("content-length")) || 21e6;
  const reader = res.body.getReader(), chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length;
    setStatus(`Downloading the model (21 MB, only on the first visit)… ${Math.min(99, Math.round((100 * got) / total))}%`);
  }
  const buf = new Uint8Array(got); let o = 0;
  for (const c of chunks) { buf.set(c, o); o += c.length; }
  return buf;
}

async function loadModel() {
  let buf = null, cache = null;
  try {                                       // repeat visits: load from the browser's own storage
    cache = await caches.open(CACHE_NAME);
    const hit = await cache.match(MODEL_FILE);
    if (hit) buf = new Uint8Array(await hit.arrayBuffer());
  } catch { cache = null; }
  if (!buf) {
    setStatus("Downloading the model (21 MB, only on the first visit)…");
    let lastError;
    for (const url of MODEL_SOURCES) {
      try { buf = await download(url); break; } catch (e) { lastError = e; }
    }
    if (!buf) throw new Error(`Model download failed (${lastError.message})`);
    try { await cache?.put(MODEL_FILE, new Response(buf)); } catch { /* storage full or blocked: fine */ }
  }
  setStatus("Preparing the model…");
  ort.env.wasm.numThreads = 1;               // GitHub Pages can't enable cross-origin isolation for threads
  session = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"] });
  setStatus("Model ready. Choose an X-ray.", "ok");
}

function letterbox(img) {
  const w = img.naturalWidth || img.width, h = img.naturalHeight || img.height;
  const r = Math.min(IN_H / h, IN_W / w);
  const rw = Math.round(w * r), rh = Math.round(h * r);
  const left = Math.floor((IN_W - rw) / 2), top = Math.floor((IN_H - rh) / 2);
  const c = document.createElement("canvas"); c.width = IN_W; c.height = IN_H;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "rgb(114,114,114)"; ctx.fillRect(0, 0, IN_W, IN_H);
  ctx.drawImage(img, left, top, rw, rh);
  const px = ctx.getImageData(0, 0, IN_W, IN_H).data, n = IN_W * IN_H;
  const x = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    x[i] = px[4 * i] / 255; x[n + i] = px[4 * i + 1] / 255; x[2 * n + i] = px[4 * i + 2] / 255;
  }
  return { tensor: new ort.Tensor("float32", x, [1, 3, IN_H, IN_W]), r, left, top, rw, rh, w, h };
}

function iou(a, b) {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = ix * iy, ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return inter / (ua + 1e-9);
}

function decode(out0, conf) {
  const N = out0.dims[2], d = out0.data, cands = [];
  for (let i = 0; i < N; i++) {
    let best = -1, score = conf;
    for (let c = 0; c < NC; c++) { const s = d[(4 + c) * N + i]; if (s > score) { score = s; best = c; } }
    if (best < 0) continue;
    const cx = d[i], cy = d[N + i], bw = d[2 * N + i], bh = d[3 * N + i];
    cands.push({ i, cls: best, score, box: [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2] });
  }
  cands.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const c of cands) {                         // per-class NMS
    if (keep.every((k) => k.cls !== c.cls || iou(k.box, c.box) <= IOU)) keep.push(c);
    if (keep.length === MAX_DET) break;
  }
  return keep.map((k) => ({ ...k, fdi: FDI[k.cls], coeffs: Array.from({ length: NM }, (_, m) => d[(4 + NC + m) * N + k.i]) }));
}

// One RGBA overlay at prototype resolution; each pixel takes the most confident tooth mask over 0.5.
function masksOverlay(dets, protos) {
  const [, , PH, PW] = protos.dims, P = protos.data, sx = PW / IN_W, sy = PH / IN_H;
  const best = new Float32Array(PH * PW), owner = new Int16Array(PH * PW).fill(-1);
  dets.forEach((det, j) => {
    const x0 = Math.max(Math.floor(det.box[0] * sx), 0), x1 = Math.min(Math.ceil(det.box[2] * sx), PW);
    const y0 = Math.max(Math.floor(det.box[1] * sy), 0), y1 = Math.min(Math.ceil(det.box[3] * sy), PH);
    let area = 0, mx = 0, my = 0;
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
      const p = y * PW + x; let v = 0;
      for (let m = 0; m < NM; m++) v += det.coeffs[m] * P[m * PH * PW + p];
      const prob = 1 / (1 + Math.exp(-v));
      if (prob > 0.5) {
        area++; mx += x; my += y;
        if (prob > best[p]) { best[p] = prob; owner[p] = j; }
      }
    }
    det.center = area ? [mx / area / sx, my / area / sy] : [(det.box[0] + det.box[2]) / 2, (det.box[1] + det.box[3]) / 2];
  });
  const img = new ImageData(PW, PH);
  for (let p = 0; p < PH * PW; p++) {
    if (owner[p] < 0) continue;
    const c = RGB[dets[owner[p]].fdi];
    img.data[4 * p] = c[0]; img.data[4 * p + 1] = c[1]; img.data[4 * p + 2] = c[2]; img.data[4 * p + 3] = 150;
  }
  const c = document.createElement("canvas"); c.width = PW; c.height = PH;
  c.getContext("2d").putImageData(img, 0, 0);
  return c;
}

function draw(img, lb, dets, overlay) {
  const cv = $("view"), ctx = cv.getContext("2d");
  cv.width = lb.w; cv.height = lb.h;
  ctx.drawImage(img, 0, 0);
  if ($("show-masks").checked) {
    const s = overlay.width / IN_W;
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(overlay, lb.left * s, lb.top * s, lb.rw * s, lb.rh * s, 0, 0, lb.w, lb.h);
  }
  if ($("show-numbers").checked) {
    const fs = Math.max(12, Math.round(lb.w / 75));
    ctx.font = `700 ${fs}px "IBM Plex Sans", sans-serif`;
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    for (const d of dets) {
      const x = (d.center[0] - lb.left) / lb.r, y = (d.center[1] - lb.top) / lb.r;
      ctx.lineWidth = Math.max(3, fs / 4); ctx.strokeStyle = "rgba(10,20,30,.85)";
      ctx.strokeText(String(d.fdi), x, y); ctx.fillStyle = "#fff"; ctx.fillText(String(d.fdi), x, y);
    }
  }
}

function chart(dets) {
  const byFdi = {};
  for (const d of dets) (byFdi[d.fdi] ||= []).push(d);
  const rows = [[18,17,16,15,14,13,12,11,21,22,23,24,25,26,27,28], [48,47,46,45,44,43,42,41,31,32,33,34,35,36,37,38]];
  $("chart").innerHTML = rows.map((row) => `<div class="arch">${row.map((f) => {
    const hit = byFdi[f], dup = hit && hit.length > 1;
    const title = `${f}: ${toothName(f)}` + (hit ? ` (confidence ${Math.max(...hit.map((h) => h.score)).toFixed(2)})` : ", not detected");
    return `<span class="tooth${hit ? " hit" : ""}${dup ? " dup" : ""}" style="${hit ? `--c:${toothColor(f)}` : ""}" title="${title}">${f}</span>`;
  }).join("")}</div>`).join("");
  const found = Object.keys(byFdi).length, dups = Object.entries(byFdi).filter(([, v]) => v.length > 1).map(([k]) => k);
  const missing = FDI.filter((f) => !byFdi[f]).sort((a, b) => a - b);
  $("summary").innerHTML =
    `<p><strong>${found}</strong> of 32 tooth positions found.</p>` +
    (missing.length ? `<p>Not detected: ${missing.join(", ")}. Third molars (18, 28, 38, 48) are often absent or unerupted.</p>` : "") +
    (dups.length ? `<p class="warn">Number used twice: ${dups.join(", ")}. This is the model's most common mistake: numbering a tooth as its neighbour, usually next to a gap.</p>` : "");
}

async function run(img) {
  if (!session) return;
  currentImage = img;
  $("run-info").textContent = "Analysing…";
  await new Promise((r) => setTimeout(r, 30));   // let the UI paint
  const t0 = performance.now();
  const lb = letterbox(img);
  const out = await session.run({ [session.inputNames[0]]: lb.tensor });
  const [o0, o1] = session.outputNames.map((n) => out[n]);
  const dets = decode(o0, Number($("conf").value));
  const overlay = masksOverlay(dets, o1);
  const ms = Math.round(performance.now() - t0);
  draw(img, lb, dets, overlay);
  chart(dets);
  $("run-info").textContent = `${dets.length} teeth · ${ms} ms in your browser`;
  $("result").hidden = false;
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img); img.onerror = () => reject(new Error("That file isn't an image this browser can open."));
    img.src = src;
  });
}

async function handleSource(src) {
  try { await run(await loadImage(src)); }
  catch (e) { setStatus(e.message, "error"); }
}

$("file").addEventListener("change", (e) => {
  const f = e.target.files[0];
  if (f) { exampleButtons.forEach((o) => o.setAttribute("aria-pressed", "false")); handleSource(URL.createObjectURL(f)); }
});
const exampleButtons = document.querySelectorAll("[data-example]");
exampleButtons.forEach((b) => b.addEventListener("click", () => {
  exampleButtons.forEach((o) => o.setAttribute("aria-pressed", String(o === b)));
  handleSource(b.dataset.example);
}));
$("conf").addEventListener("input", () => { $("conf-val").textContent = Number($("conf").value).toFixed(2); });
$("conf").addEventListener("change", () => currentImage && run(currentImage));
["show-masks", "show-numbers"].forEach((id) => $(id).addEventListener("change", () => currentImage && run(currentImage)));

const drop = $("drop");
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) handleSource(URL.createObjectURL(f)); });

loadModel().then(() => {
  document.querySelectorAll("[data-needs-model]").forEach((el) => (el.disabled = false));
}).catch((e) => setStatus(`${e.message}. Reload the page to try again.`, "error"));
