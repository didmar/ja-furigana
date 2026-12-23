/**
 * ja-furigana Dedicated WASM Worker
 *
 * Runs one single-threaded ONNX Runtime Web WASM session (split encoder + scorer
 * for length-bucketed inference) on its own OS thread, enabling true multi-core CPU
 * parallelism in Firefox extensions without SharedArrayBuffer.
 */

/* global importScripts, ort */

importScripts("./vendor/ort.webgpu.min.js");

let encoderSession = null;
let scorerSession = null;

async function releaseAll() {
  for (const s of [encoderSession, scorerSession]) {
    if (s) {
      try {
        await s.release();
      } catch {
        // Ignore release errors.
      }
    }
  }
  encoderSession = null;
  scorerSession = null;
}

async function resolveBytes(bytes, url) {
  if (bytes) {
    return bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  }
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} loading ${url}`);
  }
  return new Uint8Array(await resp.arrayBuffer());
}

self.onmessage = async (event) => {
  const msg = event.data;
  if (!msg || typeof msg !== "object") return;

  if (msg.type === "INIT_SPLIT") {
    try {
      ort.env.wasm.wasmPaths = msg.wasmPaths;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      await releaseAll();

      const [encBytes, scrBytes] = await Promise.all([
        resolveBytes(msg.encoderBytes, msg.encoderUrl),
        resolveBytes(msg.scorerBytes, msg.scorerUrl),
      ]);
      encoderSession = await ort.InferenceSession.create(encBytes, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      scorerSession = await ort.InferenceSession.create(scrBytes, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      self.postMessage({ type: "INIT_OK", id: msg.id });
    } catch (err) {
      self.postMessage({
        type: "INIT_ERR",
        id: msg.id,
        error: err?.message || String(err),
      });
    }
    return;
  }

  if (msg.type === "RUN_SPLIT") {
    try {
      if (!encoderSession || !scorerSession) {
        throw new Error("Worker ONNX sessions not initialized");
      }
      const { numNodes, encoderFeeds, scorerBuckets } = msg.splitPack;
      const scores = new Float32Array(numNodes);

      if (scorerBuckets && scorerBuckets.length > 0) {
        const encFeeds = {};
        for (const [name, spec] of Object.entries(encoderFeeds)) {
          encFeeds[name] = new ort.Tensor(spec.type, spec.data, spec.dims);
        }
        const encOut = await encoderSession.run(encFeeds);
        const memory = encOut.memory;
        const memBias = encOut.mem_bias;

        for (let b = 0; b < scorerBuckets.length; b++) {
          const bucket = scorerBuckets[b];
          const scrFeeds = { memory, mem_bias: memBias };
          for (const [name, spec] of Object.entries(bucket.feeds)) {
            scrFeeds[name] = new ort.Tensor(spec.type, spec.data, spec.dims);
          }
          const out = await scorerSession.run(scrFeeds);
          const raw = out.node_scores.data;
          const ids = bucket.nodeIds;
          for (let i = 0; i < bucket.rawCount; i++) {
            scores[ids[i]] = raw[i];
          }
        }
      }

      self.postMessage({ type: "RUN_OK", id: msg.id, scores }, [scores.buffer]);
    } catch (err) {
      self.postMessage({
        type: "RUN_ERR",
        id: msg.id,
        error: err?.message || String(err),
      });
    }
    return;
  }

  if (msg.type === "DISPOSE") {
    await releaseAll();
    self.close();
  }
};
