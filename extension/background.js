/**
 * ja-furigana Firefox Extension — Persistent Background Inference Engine
 *
 * - Split encoder + length-bucketed scorer ONNX inference (0 non-WebGPU ops).
 * - Auto-downloads & permanently caches weights/dictionaries from Hugging Face
 *   (`didmar/ja-furigana`) via browser Cache API on first run, while preferring
 *   local `assets/` files when staged for offline development.
 * - Multi-core WASM Web Worker pool (no SharedArrayBuffer required) + WebGPU support.
 * - Auto-annotates Japanese pages (CLD2 language check + visible kana/kanji check).
 */

import {
  FuriganaSplitter,
  Lexicon,
  runFuriganaDocument,
} from "./vendor/ja_furigana_runtime.mjs";

const HF_REPO_BASE = "https://huggingface.co/didmar/ja-furigana/resolve/main";
const CACHE_NAME = "ja-furigana-assets-v1";

const DEFAULT_MODELS = [
  {
    id: "small6l_int8",
    dir: "small6l",
    hfVariant: "small-6l",
    encoderFile: "encoder_int8.onnx",
    scorerFile: "scorer_int8.onnx",
    label: "Small-6L INT8 — Fast CPU",
    sizeMb: 107,
    providers: ["wasm"],
  },
  {
    id: "base12l_int8",
    dir: "base12l",
    hfVariant: "base-12l",
    encoderFile: "encoder_int8.onnx",
    scorerFile: "scorer_int8.onnx",
    label: "Base-12L INT8 — Best CPU",
    sizeMb: 162,
    providers: ["wasm"],
  },
  {
    id: "small6l_fp16",
    dir: "small6l",
    hfVariant: "small-6l",
    encoderFile: "encoder_fp16.onnx",
    scorerFile: "scorer_fp16.onnx",
    wasmFallbackEncoderFile: "encoder_int8.onnx",
    wasmFallbackScorerFile: "scorer_int8.onnx",
    wasmFallbackSizeMb: 107,
    label: "Small-6L FP16 — WebGPU",
    sizeMb: 148,
    providers: ["webgpu", "wasm"],
  },
  {
    id: "base12l_fp16",
    dir: "base12l",
    hfVariant: "base-12l",
    encoderFile: "encoder_fp16.onnx",
    scorerFile: "scorer_fp16.onnx",
    wasmFallbackEncoderFile: "encoder_int8.onnx",
    wasmFallbackScorerFile: "scorer_int8.onnx",
    wasmFallbackSizeMb: 162,
    label: "Base-12L FP16 — Best WebGPU",
    sizeMb: 229,
    providers: ["webgpu", "wasm"],
  },
];

const DEFAULT_SETTINGS = {
  presetId: "small6l_int8",
  numeralMode: "all",
  highlightLowConf: true,
  viewportOnly: true,
  autoAnnotate: true,
  cpuWorkers: "auto",
};

if (typeof globalThis.ort !== "undefined") {
  globalThis.ort.env.wasm.wasmPaths = browser.runtime.getURL("vendor/");
  globalThis.ort.env.wasm.numThreads = 1;
  globalThis.ort.env.wasm.proxy = false;
  if (globalThis.ort.env.webgpu) {
    globalThis.ort.env.webgpu.powerPreference = "high-performance";
  }
}

function resolveWorkerCount(setting) {
  const hw =
    typeof navigator !== "undefined" && navigator.hardwareConcurrency
      ? navigator.hardwareConcurrency
      : 4;
  if (setting === "auto" || !setting) {
    return Math.min(4, Math.max(2, Math.floor(hw / 2)));
  }
  const n = Number(setting);
  return Number.isFinite(n) && n >= 1 ? Math.min(8, Math.floor(n)) : 2;
}

class WasmWorkerPool {
  constructor() {
    this.workers = [];
    this.idle = [];
    this.waiters = [];
    this.reqId = 1;
  }

  async initSplitFromBytes(encBytes, scrBytes, count) {
    await this.dispose();
    const wasmPaths = browser.runtime.getURL("vendor/");
    const workerUrl = browser.runtime.getURL("ort_worker.js");

    const initPromises = [];
    for (let i = 0; i < count; i++) {
      const w = new Worker(workerUrl);
      const slot = { worker: w, pending: new Map() };
      w.onmessage = (event) => {
        const msg = event.data;
        const p = slot.pending.get(msg.id);
        if (!p) return;
        slot.pending.delete(msg.id);
        if (msg.type === "INIT_OK") {
          p.resolve();
        } else if (msg.type === "RUN_OK") {
          p.resolve(msg.scores);
        } else {
          p.reject(new Error(msg.error || "Worker error"));
        }
      };
      w.onerror = (err) => {
        for (const p of slot.pending.values()) {
          p.reject(new Error(err?.message || "Worker crashed"));
        }
        slot.pending.clear();
      };

      // Each worker gets its own transferred copy (last worker reuses the original buffer).
      const isLast = i === count - 1;
      const eBuf = isLast ? encBytes.buffer : encBytes.slice().buffer;
      const sBuf = isLast ? scrBytes.buffer : scrBytes.slice().buffer;

      const id = this.reqId++;
      const p = new Promise((resolve, reject) => {
        slot.pending.set(id, { resolve, reject });
      });
      w.postMessage(
        {
          type: "INIT_SPLIT",
          id,
          wasmPaths,
          encoderBytes: eBuf,
          scorerBytes: sBuf,
        },
        [eBuf, sBuf]
      );
      this.workers.push(slot);
      initPromises.push(p);
    }

    await Promise.all(initPromises);
    this.idle = [...this.workers];
  }

  _acquire() {
    if (this.idle.length > 0) return Promise.resolve(this.idle.pop());
    return new Promise((resolve) => this.waiters.push(resolve));
  }

  _release(slot) {
    if (this.waiters.length > 0) {
      const next = this.waiters.shift();
      next(slot);
    } else {
      this.idle.push(slot);
    }
  }

  async runSplit(splitPack) {
    const slot = await this._acquire();
    try {
      const id = this.reqId++;
      const transfers = [];
      for (const spec of Object.values(splitPack.encoderFeeds)) {
        if (spec?.data?.buffer) transfers.push(spec.data.buffer);
      }
      for (const bucket of splitPack.scorerBuckets) {
        if (bucket.nodeIds?.buffer) transfers.push(bucket.nodeIds.buffer);
        for (const spec of Object.values(bucket.feeds)) {
          if (spec?.data?.buffer) transfers.push(spec.data.buffer);
        }
      }
      return await new Promise((resolve, reject) => {
        slot.pending.set(id, { resolve, reject });
        slot.worker.postMessage({ type: "RUN_SPLIT", id, splitPack }, transfers);
      });
    } finally {
      this._release(slot);
    }
  }

  async dispose() {
    for (const slot of this.workers) {
      for (const p of slot.pending.values()) {
        p.reject(new Error("Worker pool disposed"));
      }
      slot.pending.clear();
      try {
        slot.worker.postMessage({ type: "DISPOSE" });
        slot.worker.terminate();
      } catch {
        // Ignore terminate errors.
      }
    }
    this.workers = [];
    this.idle = [];
    this.waiters = [];
  }
}

let availableModels = [];
let dictsPromise = null;
let lexicon = null;
let splitter = null;

let activeSession = null; // WebGPU { encoderSession, scorerSession }
let activePool = null; // Multi-core WASM worker pool
let activeEngineKey = null;
let activeUseWebgpu = false;
let activeConcurrency = 1;
let activeCharVocab = null;
let activeKanaVocab = null;
let activeModelMeta = null;
let modelLoadPromise = null;

const modelState = {
  status: "idle", // "idle" | "loading" | "ready" | "error"
  presetId: null,
  backendUsed: null,
  gpuFallbackReason: null,
  downloadPct: 0,
  detail: "Model not loaded yet",
  loadMs: 0,
  error: null,
  hwCores: typeof navigator !== "undefined" ? navigator.hardwareConcurrency || 4 : 4,
};

const tabStates = new Map();
let globalJobCounter = 0;

function getTabState(tabId) {
  let st = tabStates.get(tabId);
  if (!st) {
    st = {
      status: "idle",
      jobId: 0,
      doneBlocks: 0,
      totalBlocks: 0,
      deferredBlocks: 0,
      spanCount: 0,
      elapsedMs: 0,
      avgOnnxMs: 0,
      batchesRun: 0,
      totalOnnxMs: 0,
      viewportOnly: true,
      numeralMode: "all",
      highlightLowConf: true,
      error: null,
      queue: [],
      processing: false,
      autoCheckedUrl: null,
      suppressedUrl: null,
    };
    tabStates.set(tabId, st);
  }
  return st;
}

function normalizePageUrl(url) {
  if (!url || typeof url !== "string") return "";
  const hashIdx = url.indexOf("#");
  return hashIdx >= 0 ? url.slice(0, hashIdx) : url;
}

function isAnnotatableUrl(url) {
  if (!url || typeof url !== "string") return false;
  return (
    url.startsWith("http://") ||
    url.startsWith("https://") ||
    url.startsWith("file://")
  );
}

async function setBadge(tabId, text, color = "#0284c7") {
  try {
    await browser.browserAction.setBadgeText({ tabId, text });
    if (text) {
      await browser.browserAction.setBadgeBackgroundColor({ tabId, color });
    }
  } catch {
    // Tab may have closed.
  }
}

/**
 * Fetch an asset as Uint8Array:
 * 1. Local bundled `extension/assets/...` (if present, instant offline dev)
 * 2. Persistent Cache Storage (`ja-furigana-assets-v1`)
 * 3. Streaming download from Hugging Face (`didmar/ja-furigana`) with progress + caching
 */
async function getCacheStats() {
  if (typeof caches === "undefined") return { bytes: 0, entries: 0 };
  try {
    const cache = await caches.open(CACHE_NAME);
    const keys = await cache.keys();
    let bytes = 0;
    for (const req of keys) {
      const resp = await cache.match(req);
      if (!resp) continue;
      const cl = Number(resp.headers.get("content-length") || 0);
      if (cl > 0) {
        bytes += cl;
      } else {
        const blob = await resp.blob();
        bytes += blob.size;
      }
    }
    return { bytes, entries: keys.length };
  } catch {
    return { bytes: 0, entries: 0 };
  }
}

async function clearModelCache() {
  await disposeActiveModel();
  lexicon = null;
  splitter = null;
  dictsPromise = null;
  modelState.status = "idle";
  modelState.presetId = null;
  modelState.backendUsed = null;
  modelState.gpuFallbackReason = null;
  modelState.downloadPct = 0;
  modelState.loadMs = 0;
  modelState.error = null;
  modelState.detail = "Offline model cache cleared";
  if (typeof caches !== "undefined") {
    try {
      await caches.delete(CACHE_NAME);
    } catch {
      // Ignore cache delete errors.
    }
  }
}

async function fetchAssetBytes(localRelPath, hfRelPath, displayLabel) {
  // 1. Try local packaged asset first.
  if (localRelPath) {
    try {
      const localResp = await fetch(browser.runtime.getURL(localRelPath));
      if (localResp.ok) {
        return new Uint8Array(await localResp.arrayBuffer());
      }
    } catch {
      // Not bundled locally; fall through to Cache API / Hugging Face.
    }
  }

  const remoteUrl = `${HF_REPO_BASE}/${hfRelPath}`;
  let cache = null;
  if (typeof caches !== "undefined") {
    try {
      cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(remoteUrl);
      if (cached && cached.ok) {
        return new Uint8Array(await cached.arrayBuffer());
      }
    } catch {
      cache = null;
    }
  }

  modelState.detail = `Downloading ${displayLabel}…`;
  modelState.downloadPct = 1;

  const resp = await fetch(remoteUrl);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} downloading ${hfRelPath}`);
  }

  const totalBytes = Number(resp.headers.get("content-length") || 0);
  let bytes;
  if (resp.body && totalBytes > 0) {
    const reader = resp.body.getReader();
    const chunks = [];
    let received = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.byteLength;
      const pct = Math.min(99, Math.round((received / totalBytes) * 100));
      modelState.downloadPct = pct;
      const recMb = (received / (1024 * 1024)).toFixed(1);
      const totMb = (totalBytes / (1024 * 1024)).toFixed(1);
      modelState.detail = `Downloading ${displayLabel} (${recMb} / ${totMb} MB)…`;
    }
    bytes = new Uint8Array(received);
    let off = 0;
    for (const c of chunks) {
      bytes.set(c, off);
      off += c.byteLength;
    }
  } else {
    bytes = new Uint8Array(await resp.arrayBuffer());
  }

  if (cache) {
    try {
      await cache.put(
        remoteUrl,
        new Response(bytes, {
          status: 200,
          headers: {
            "content-type": "application/octet-stream",
            "content-length": String(bytes.byteLength),
          },
        })
      );
    } catch (cacheErr) {
      console.warn("[ja-furigana] Failed to cache asset:", cacheErr);
    }
  }

  modelState.downloadPct = 100;
  return bytes;
}

async function fetchAssetJson(localRelPath, hfRelPath, displayLabel) {
  const bytes = await fetchAssetBytes(localRelPath, hfRelPath, displayLabel);
  return JSON.parse(new TextDecoder("utf-8").decode(bytes));
}

async function fetchAssetGzipText(localRelPath, hfRelPath, displayLabel) {
  const gzBytes = await fetchAssetBytes(localRelPath, hfRelPath, displayLabel);
  const stream = new Response(gzBytes).body.pipeThrough(new DecompressionStream("gzip"));
  return await new Response(stream).text();
}

async function loadAvailableModels() {
  if (availableModels.length > 0) return availableModels;
  try {
    const resp = await fetch(browser.runtime.getURL("assets/models.json"));
    if (resp.ok) {
      const data = await resp.json();
      if (Array.isArray(data.models) && data.models.length > 0) {
        availableModels = data.models;
        return availableModels;
      }
    }
  } catch {
    // Use built-in HF catalog.
  }
  availableModels = DEFAULT_MODELS;
  return availableModels;
}

async function getSettings() {
  const stored = await browser.storage.local.get(DEFAULT_SETTINGS);
  const models = await loadAvailableModels();
  const merged = { ...DEFAULT_SETTINGS, ...stored };
  if (models.length > 0 && !models.some((m) => m.id === merged.presetId)) {
    merged.presetId = models[0].id;
  }
  return merged;
}

async function ensureDictionaries() {
  if (lexicon && splitter) return;
  if (!dictsPromise) {
    dictsPromise = (async () => {
      modelState.detail = "Loading Japanese reading dictionaries…";
      const [lexTsv, splitTsv] = await Promise.all([
        fetchAssetGzipText(
          "assets/lexicon.tsv.gz",
          "dictionaries/lexicon_v5_pruned.tsv.gz",
          "lexicon"
        ),
        fetchAssetGzipText(
          "assets/furigana_splits.tsv.gz",
          "dictionaries/furigana_splits.tsv.gz",
          "furigana splits"
        ),
      ]);
      lexicon = Lexicon.fromTsvText(lexTsv);
      splitter = FuriganaSplitter.fromTsvText(splitTsv);
      if (typeof splitter._ensureCanonIndex === "function") {
        splitter._ensureCanonIndex();
      }
    })().catch((err) => {
      dictsPromise = null;
      throw err;
    });
  }
  await dictsPromise;
}

async function disposeActiveModel() {
  if (activeSession) {
    for (const s of [activeSession.encoderSession, activeSession.scorerSession]) {
      if (!s) continue;
      try {
        await s.release();
      } catch {
        // Ignore release errors.
      }
    }
    activeSession = null;
  }
  if (activePool) {
    await activePool.dispose();
    activePool = null;
  }
  activeEngineKey = null;
  activeUseWebgpu = false;
  activeConcurrency = 1;
}

async function ensureModelLoaded(presetId, cpuWorkersSetting = "auto") {
  const models = await loadAvailableModels();
  const preset = models.find((m) => m.id === presetId) || models[0];
  const wantWebgpu = preset.providers.includes("webgpu");
  const workerCount = resolveWorkerCount(cpuWorkersSetting);
  const desiredKey = `${preset.id}:w${workerCount}`;

  if (activeEngineKey === desiredKey && modelState.status === "ready") {
    return preset;
  }
  if (modelLoadPromise) {
    await modelLoadPromise;
    if (activeEngineKey === desiredKey && modelState.status === "ready") {
      return preset;
    }
  }

  modelLoadPromise = (async () => {
    const t0 = performance.now();
    modelState.status = "loading";
    modelState.presetId = preset.id;
    modelState.error = null;
    modelState.backendUsed = null;
    modelState.gpuFallbackReason = null;
    modelState.downloadPct = 0;

    try {
      await ensureDictionaries();

      modelState.detail = `Loading vocabularies (${preset.label})…`;
      const baseDir = `assets/${preset.dir}`;
      const hfBase = preset.hfVariant || (preset.dir === "small6l" ? "small-6l" : "base-12l");

      const [cv, kv, meta] = await Promise.all([
        fetchAssetJson(`${baseDir}/char_vocab.json`, `${hfBase}/char_vocab.json`, "char vocab"),
        fetchAssetJson(`${baseDir}/kana_vocab.json`, `${hfBase}/kana_vocab.json`, "kana vocab"),
        fetchAssetJson(`${baseDir}/model_meta.json`, `${hfBase}/model_meta.json`, "model metadata"),
      ]);

      await disposeActiveModel();

      let useGpu = false;
      let backendLabel = "";
      let gpuFallbackReason = null;

      if (wantWebgpu) {
        let hasAdapter = false;
        if (typeof navigator === "undefined" || !navigator.gpu) {
          gpuFallbackReason =
            "WebGPU disabled in Firefox (set dom.webgpu.enabled=true in about:config)";
        } else {
          try {
            const adapter = await navigator.gpu.requestAdapter({
              powerPreference: "high-performance",
            });
            hasAdapter = Boolean(adapter);
            if (!hasAdapter) {
              gpuFallbackReason =
                "No WebGPU adapter (try gfx.webgpu.ignore-blocklist=true in about:config)";
            }
          } catch (adErr) {
            hasAdapter = false;
            gpuFallbackReason = `WebGPU adapter error: ${adErr?.message || String(adErr)}`;
          }
        }

        if (hasAdapter) {
          try {
            const encBytes = await fetchAssetBytes(
              `${baseDir}/${preset.encoderFile}`,
              `${hfBase}/onnx/${preset.encoderFile}`,
              `${hfBase} ${preset.encoderFile}`
            );
            const scrBytes = await fetchAssetBytes(
              `${baseDir}/${preset.scorerFile}`,
              `${hfBase}/onnx/${preset.scorerFile}`,
              `${hfBase} ${preset.scorerFile}`
            );
            modelState.detail = `Initializing WebGPU (${preset.label})…`;
            const encoderSession = await globalThis.ort.InferenceSession.create(encBytes, {
              executionProviders: ["webgpu"],
              graphOptimizationLevel: "all",
            });
            const scorerSession = await globalThis.ort.InferenceSession.create(scrBytes, {
              executionProviders: ["webgpu"],
              graphOptimizationLevel: "all",
            });
            activeSession = { encoderSession, scorerSession };
            useGpu = true;
            activeUseWebgpu = true;
            activeConcurrency = 1;
            backendLabel = "WebGPU";
          } catch (gpuErr) {
            gpuFallbackReason = `WebGPU init failed: ${gpuErr?.message || String(gpuErr)}`;
            console.warn("[ja-furigana] WebGPU init failed, falling back to WASM:", gpuErr);
            await disposeActiveModel();
          }
        }
      }

      if (!useGpu) {
        const useInt8Fallback = Boolean(
          wantWebgpu && preset.wasmFallbackEncoderFile && preset.wasmFallbackScorerFile
        );
        const encFile = useInt8Fallback ? preset.wasmFallbackEncoderFile : preset.encoderFile;
        const scrFile = useInt8Fallback ? preset.wasmFallbackScorerFile : preset.scorerFile;

        const encBytes = await fetchAssetBytes(
          `${baseDir}/${encFile}`,
          `${hfBase}/onnx/${encFile}`,
          `${hfBase} ${encFile}`
        );
        const scrBytes = await fetchAssetBytes(
          `${baseDir}/${scrFile}`,
          `${hfBase}/onnx/${scrFile}`,
          `${hfBase} ${scrFile}`
        );

        modelState.detail = `Starting ${workerCount} CPU worker${workerCount === 1 ? "" : "s"}…`;
        modelState.downloadPct = 0;
        const pool = new WasmWorkerPool();
        await pool.initSplitFromBytes(encBytes, scrBytes, workerCount);

        activePool = pool;
        activeUseWebgpu = false;
        activeConcurrency = workerCount;
        backendLabel = wantWebgpu
          ? useInt8Fallback
            ? `WASM ×${workerCount} INT8 (GPU off)`
            : `WASM ×${workerCount} (GPU off)`
          : `WASM ×${workerCount}`;
      }

      activeEngineKey = desiredKey;
      activeCharVocab = cv;
      activeKanaVocab = kv;
      activeModelMeta = meta || {};

      const dt = Math.round(performance.now() - t0);
      modelState.status = "ready";
      modelState.backendUsed = backendLabel;
      modelState.gpuFallbackReason = gpuFallbackReason;
      modelState.downloadPct = 0;
      modelState.loadMs = dt;
      modelState.detail = `${preset.label} ready (${backendLabel}) in ${(dt / 1000).toFixed(1)}s`;
    } catch (err) {
      modelState.status = "error";
      modelState.downloadPct = 0;
      modelState.error = err?.message || String(err);
      modelState.detail = `Load failed: ${modelState.error}`;
      console.error("[ja-furigana] Model load failed:", err);
      throw err;
    } finally {
      modelLoadPromise = null;
    }
  })();

  await modelLoadPromise;
  return preset;
}

async function ensureContentScript(tabId) {
  try {
    const pong = await browser.tabs.sendMessage(tabId, { type: "PING" });
    if (pong && pong.ok) return;
  } catch {
    // Not injected yet.
  }
  await browser.tabs.insertCSS(tabId, { file: "content.css" });
  await browser.tabs.executeScript(tabId, { file: "content.js" });
}

function packBlocksIntoBatches(blocks, { isWebgpu = false } = {}) {
  const batches = [];
  let idx = 0;

  while (idx < blocks.length) {
    const maxChars = isWebgpu ? 365 : batches.length < 2 ? 220 : 380;
    const maxItems = 12;

    const first = blocks[idx];
    if (first.charLen > maxChars) {
      batches.push({
        packedText: first.text,
        items: [{ id: first.id, offset: 0, charLen: first.charLen }],
      });
      idx++;
      continue;
    }

    const items = [];
    const parts = [];
    let cursor = 0;

    while (idx < blocks.length && items.length < maxItems) {
      const blk = blocks[idx];
      const sepLen = items.length > 0 ? 2 : 0;
      if (items.length > 0 && cursor + sepLen + blk.charLen > maxChars) break;
      if (sepLen > 0) {
        parts.push("\n\n");
        cursor += sepLen;
      }
      items.push({ id: blk.id, offset: cursor, charLen: blk.charLen });
      parts.push(blk.text);
      cursor += blk.charLen;
      idx++;
    }

    batches.push({ packedText: parts.join(""), items });
  }

  return batches;
}

async function runSingleBatch(tabId, st, jobId, batch) {
  if (st.jobId !== jobId) return;

  const runOpts = {
    lexicalFeatDim: activeModelMeta?.lexical_feat_dim ?? 8,
    transitions: activeModelMeta?.transitions ?? null,
    numeralMode: st.numeralMode,
    documentConsistency: true,
    padBuckets: activeUseWebgpu,
    prune: true,
    skipForced: true,
    runSplitFeedsFn: activePool ? (splitPack) => activePool.runSplit(splitPack) : null,
  };

  const res = await runFuriganaDocument(
    globalThis.ort,
    activeSession,
    batch.packedText,
    lexicon,
    activeCharVocab,
    activeKanaVocab,
    splitter,
    runOpts
  );

  if (st.jobId !== jobId) return;

  const runs = res?.furigana?.runs || [];
  const results = [];

  if (batch.items.length === 1) {
    results.push({ id: batch.items[0].id, runs });
  } else {
    for (const item of batch.items) {
      const itemEnd = item.offset + item.charLen;
      const itemRuns = [];
      for (const run of runs) {
        if (run.start >= item.offset && run.end <= itemEnd) {
          itemRuns.push({
            ...run,
            start: run.start - item.offset,
            end: run.end - item.offset,
          });
        }
      }
      results.push({ id: item.id, runs: itemRuns });
    }
  }

  const applied = await browser.tabs.sendMessage(tabId, {
    type: "APPLY_BATCH",
    jobId,
    highlightLowConf: st.highlightLowConf,
    results,
  });

  if (st.jobId !== jobId) return;

  st.doneBlocks += batch.items.length;
  st.spanCount += applied?.spansAdded || 0;
  st.batchesRun += 1;
  st.totalOnnxMs += res?.onnxMs || 0;
  st.avgOnnxMs = Math.round(st.totalOnnxMs / st.batchesRun);

  if (st.totalBlocks > 0 && st.doneBlocks < st.totalBlocks) {
    const pct = Math.min(99, Math.round((st.doneBlocks / st.totalBlocks) * 100));
    await setBadge(tabId, `${pct}%`, "#0284c7");
  }
}

async function drainTabQueue(tabId, jobId) {
  const st = getTabState(tabId);
  if (st.processing || st.jobId !== jobId) return;
  st.processing = true;
  const tStart = performance.now();

  try {
    while (st.jobId === jobId && st.queue.length > 0) {
      st.status = "running";
      const concurrency = Math.max(1, activeConcurrency);
      const wave = st.queue.splice(0, concurrency);
      await Promise.all(wave.map((batch) => runSingleBatch(tabId, st, jobId, batch)));
      st.elapsedMs += Math.round(performance.now() - tStart);
    }

    if (st.jobId !== jobId) return;
    st.status = st.spanCount > 0 || st.deferredBlocks > 0 ? "annotated" : "idle";
    await setBadge(tabId, st.status === "annotated" ? "ON" : "", "#16a34a");
  } catch (err) {
    if (st.jobId !== jobId) return;
    st.status = "error";
    st.error = err?.message || String(err);
    await setBadge(tabId, "ERR", "#dc2626");
    console.error("[ja-furigana] Batch error:", err);
  } finally {
    st.processing = false;
  }
}

async function startAnnotationJob(
  tabId,
  { presetId, numeralMode, highlightLowConf, viewportOnly, cpuWorkers, scope, isAuto = false }
) {
  const st = getTabState(tabId);
  const jobId = ++globalJobCounter;
  if (!isAuto) st.suppressedUrl = null;
  st.status = "running";
  st.jobId = jobId;
  st.doneBlocks = 0;
  st.totalBlocks = 0;
  st.deferredBlocks = 0;
  st.spanCount = 0;
  st.elapsedMs = 0;
  st.batchesRun = 0;
  st.totalOnnxMs = 0;
  st.avgOnnxMs = 0;
  st.viewportOnly = scope === "page" && viewportOnly !== false;
  st.numeralMode = numeralMode || "all";
  st.highlightLowConf = highlightLowConf !== false;
  st.error = null;
  st.queue = [];
  st.processing = false;

  const tStart = performance.now();
  await setBadge(tabId, "…", "#0284c7");

  try {
    await ensureContentScript(tabId);
    if (st.jobId !== jobId) return;

    await ensureModelLoaded(presetId, cpuWorkers);
    if (st.jobId !== jobId) return;

    const extracted = await browser.tabs.sendMessage(tabId, {
      type: "EXTRACT_BLOCKS",
      jobId,
      scope: scope || "page",
      viewportOnly: st.viewportOnly,
      numeralMode: st.numeralMode,
      highlightLowConf: st.highlightLowConf,
    });
    if (st.jobId !== jobId) return;

    const blocks = extracted?.blocks || [];
    st.totalBlocks = blocks.length;
    st.deferredBlocks = extracted?.deferredCount || 0;

    if (blocks.length === 0) {
      st.status = extracted?.alreadyAnnotated || st.deferredBlocks > 0 ? "annotated" : "idle";
      st.elapsedMs = Math.round(performance.now() - tStart);
      await setBadge(tabId, st.status === "annotated" ? "ON" : "", "#16a34a");
      return;
    }

    const batches = packBlocksIntoBatches(blocks, { isWebgpu: activeUseWebgpu });
    st.queue.push(...batches);
    await drainTabQueue(tabId, jobId);
    if (st.jobId === jobId) {
      st.elapsedMs = Math.round(performance.now() - tStart);
    }
  } catch (err) {
    if (st.jobId !== jobId) return;
    st.status = "error";
    st.error = err?.message || String(err);
    st.elapsedMs = Math.round(performance.now() - tStart);
    await setBadge(tabId, "ERR", "#dc2626");
    console.error("[ja-furigana] Annotation error:", err);
  }
}

async function stopTab(tabId) {
  const st = getTabState(tabId);
  st.jobId = ++globalJobCounter;
  st.queue = [];
  st.deferredBlocks = 0;
  st.processing = false;
  st.error = null;
  st.status = st.spanCount > 0 ? "stopped" : "idle";
  try {
    const tab = await browser.tabs.get(tabId);
    if (tab?.url) st.suppressedUrl = normalizePageUrl(tab.url);
  } catch {
    // Tab may have closed.
  }
  await setBadge(tabId, st.spanCount > 0 ? "ON" : "", "#16a34a");

  try {
    await browser.tabs.sendMessage(tabId, { type: "STOP_ANNOTATE" });
  } catch {
    // Content script wasn't injected on this tab.
  }
}

async function clearTab(tabId) {
  const st = getTabState(tabId);
  st.jobId = ++globalJobCounter;
  st.status = "idle";
  st.doneBlocks = 0;
  st.totalBlocks = 0;
  st.deferredBlocks = 0;
  st.spanCount = 0;
  st.elapsedMs = 0;
  st.batchesRun = 0;
  st.totalOnnxMs = 0;
  st.avgOnnxMs = 0;
  st.error = null;
  st.queue = [];
  st.processing = false;
  try {
    const tab = await browser.tabs.get(tabId);
    if (tab?.url) st.suppressedUrl = normalizePageUrl(tab.url);
  } catch {
    // Tab may have closed.
  }
  await setBadge(tabId, "");

  try {
    await browser.tabs.sendMessage(tabId, { type: "CLEAR_FURIGANA" });
  } catch {
    // Content script wasn't injected on this tab.
  }
}

async function maybeAutoAnnotateTab(tabId, rawUrl, { forceRecheck = false } = {}) {
  const settings = await getSettings();
  if (!settings.autoAnnotate) return;

  let url = rawUrl;
  if (!url) {
    try {
      const tab = await browser.tabs.get(tabId);
      url = tab?.url || "";
      if (tab?.status === "loading") return;
    } catch {
      return;
    }
  }
  if (!isAnnotatableUrl(url)) return;

  const normUrl = normalizePageUrl(url);
  const st = getTabState(tabId);
  if (!forceRecheck && st.suppressedUrl === normUrl) return;
  if (!forceRecheck && st.autoCheckedUrl === normUrl) return;
  if (st.status === "running" || st.status === "annotated") return;

  st.autoCheckedUrl = normUrl;

  try {
    const lang = (await browser.tabs.detectLanguage(tabId)) || "";
    const low = lang.toLowerCase();
    if (low && low !== "und" && low !== "ja" && !low.startsWith("ja-")) {
      return;
    }
  } catch {
    // Fall through to DOM check.
  }

  try {
    await ensureContentScript(tabId);
    const det = await browser.tabs.sendMessage(tabId, { type: "DETECT_JAPANESE" });
    if (!det || !det.isJapanese) return;
  } catch {
    return;
  }

  if (st.suppressedUrl === normUrl || st.autoCheckedUrl !== normUrl) return;
  if (st.status === "running" || st.status === "annotated") return;

  startAnnotationJob(tabId, {
    ...settings,
    scope: "page",
    isAuto: true,
  });
}

browser.runtime.onMessage.addListener((msg, sender) => {
  if (!msg || typeof msg !== "object") return undefined;

  if (msg.type === "GET_STATE") {
    return (async () => {
      const [models, settings, cacheStats] = await Promise.all([
        loadAvailableModels(),
        getSettings(),
        getCacheStats(),
      ]);
      let tabState = null;
      if (msg.tabId != null) {
        const s = getTabState(msg.tabId);
        tabState = {
          status: s.status,
          doneBlocks: s.doneBlocks,
          totalBlocks: s.totalBlocks,
          deferredBlocks: s.deferredBlocks,
          spanCount: s.spanCount,
          elapsedMs: s.elapsedMs,
          avgOnnxMs: s.avgOnnxMs,
          batchesRun: s.batchesRun,
          viewportOnly: s.viewportOnly,
          error: s.error,
        };
      }
      return {
        modelState: { ...modelState },
        models,
        settings,
        tabState,
        cacheStats,
      };
    })();
  }

  if (msg.type === "CLEAR_CACHE") {
    return clearModelCache().then(() => ({ ok: true }));
  }

  if (msg.type === "SAVE_SETTINGS") {
    return browser.storage.local.set(msg.settings || {}).then(() => ({ ok: true }));
  }

  if (msg.type === "START_ANNOTATE") {
    const tabId = msg.tabId;
    if (tabId == null) return Promise.resolve({ ok: false, error: "Missing tabId" });
    startAnnotationJob(tabId, {
      presetId: msg.presetId,
      numeralMode: msg.numeralMode || "all",
      highlightLowConf: msg.highlightLowConf !== false,
      viewportOnly: msg.viewportOnly !== false,
      cpuWorkers: msg.cpuWorkers || "auto",
      scope: msg.scope || "page",
    });
    return Promise.resolve({ ok: true });
  }

  if (msg.type === "SCROLL_BLOCKS") {
    const tabId = sender?.tab?.id;
    if (tabId == null) return Promise.resolve({ ok: false });
    const st = getTabState(tabId);
    if (st.jobId !== msg.jobId || !Array.isArray(msg.blocks) || msg.blocks.length === 0) {
      return Promise.resolve({ ok: false });
    }
    st.totalBlocks += msg.blocks.length;
    st.deferredBlocks = Math.max(0, st.deferredBlocks - msg.blocks.length);
    const batches = packBlocksIntoBatches(msg.blocks, { isWebgpu: activeUseWebgpu });
    st.queue.push(...batches);
    drainTabQueue(tabId, msg.jobId);
    return Promise.resolve({ ok: true });
  }

  if (msg.type === "STOP_TAB") {
    return stopTab(msg.tabId).then(() => ({ ok: true }));
  }

  if (msg.type === "CLEAR_TAB") {
    return clearTab(msg.tabId).then(() => ({ ok: true }));
  }

  if (msg.type === "SET_HIGHLIGHT") {
    return browser.tabs
      .sendMessage(msg.tabId, {
        type: "SET_HIGHLIGHT",
        highlightLowConf: Boolean(msg.highlightLowConf),
      })
      .then(() => ({ ok: true }))
      .catch(() => ({ ok: false }));
  }

  if (msg.type === "AUTO_CHECK_TAB") {
    if (msg.tabId != null) {
      const st = getTabState(msg.tabId);
      st.suppressedUrl = null;
      maybeAutoAnnotateTab(msg.tabId, null, { forceRecheck: true });
    }
    return Promise.resolve({ ok: true });
  }

  return undefined;
});

browser.commands.onCommand.addListener(async (command) => {
  if (command !== "toggle-furigana") return;
  const tabs = await browser.tabs.query({ active: true, currentWindow: true });
  const tab = tabs[0];
  if (!tab || tab.id == null) return;
  const st = getTabState(tab.id);
  if (st.status === "running" || st.status === "annotated") {
    await clearTab(tab.id);
  } else {
    const settings = await getSettings();
    startAnnotationJob(tab.id, { ...settings, scope: "page" });
  }
});

browser.tabs.onRemoved.addListener((tabId) => {
  tabStates.delete(tabId);
});

browser.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  if (changeInfo.status === "loading") {
    const st = tabStates.get(tabId);
    if (st) {
      const nextUrl = normalizePageUrl(changeInfo.url || tab?.url || "");
      st.jobId = ++globalJobCounter;
      st.status = "idle";
      st.doneBlocks = 0;
      st.totalBlocks = 0;
      st.deferredBlocks = 0;
      st.spanCount = 0;
      st.queue = [];
      st.processing = false;
      st.error = null;
      st.autoCheckedUrl = null;
      if (nextUrl && st.suppressedUrl && st.suppressedUrl !== nextUrl) {
        st.suppressedUrl = null;
      }
    }
    setBadge(tabId, "");
    return;
  }

  if (changeInfo.status === "complete" && tab?.active && tab?.url) {
    maybeAutoAnnotateTab(tabId, tab.url);
  }
});

browser.tabs.onActivated.addListener(({ tabId }) => {
  maybeAutoAnnotateTab(tabId, null);
});
