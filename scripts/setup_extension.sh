#!/usr/bin/env bash
set -euo pipefail

# Stage onnxruntime-web and web/ja_furigana_runtime.mjs into extension/vendor/.
#
# By default, the extension auto-downloads & caches ONNX models and dictionaries
# from https://huggingface.co/didmar/ja-furigana on first use (<500 KB extension).
#
# Optional offline development mode:
#   ./scripts/setup_extension.sh --from-local <exports_dir> <dicts_dir>
#   (expects <exports_dir>/small-6l and/or <exports_dir>/base-12l, plus <dicts_dir>/*.tsv.gz)

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXT_DIR="${ROOT_DIR}/extension"
VENDOR_DIR="${EXT_DIR}/vendor"
ASSETS_DIR="${EXT_DIR}/assets"
ORT_VERSION="1.21.0"
ORT_URL="https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-${ORT_VERSION}.tgz"

mkdir -p "${VENDOR_DIR}"

link_or_copy() {
  local src="$1"
  local dst="$2"
  mkdir -p "$(dirname "${dst}")"
  rm -f "${dst}"
  ln "${src}" "${dst}" 2>/dev/null || cp "${src}" "${dst}"
}

# 1. Vendor onnxruntime-web locally (Firefox extension CSP blocks external CDNs).
if [[ ! -f "${VENDOR_DIR}/ort.webgpu.min.js" || ! -f "${VENDOR_DIR}/ort-wasm-simd-threaded.jsep.wasm" ]]; then
  echo "Downloading onnxruntime-web@${ORT_VERSION} into extension/vendor/..."
  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "${TMP_DIR}"' EXIT
  curl -fsSL "${ORT_URL}" | tar -xz -C "${TMP_DIR}" \
    package/dist/ort.webgpu.min.js \
    package/dist/ort-wasm-simd-threaded.jsep.mjs \
    package/dist/ort-wasm-simd-threaded.jsep.wasm \
    package/dist/ort-wasm-simd-threaded.mjs \
    package/dist/ort-wasm-simd-threaded.wasm
  cp -f "${TMP_DIR}/package/dist/"* "${VENDOR_DIR}/"
fi

# 2. Link/copy our zero-dependency JS inference runtime.
link_or_copy "${ROOT_DIR}/web/ja_furigana_runtime.mjs" "${VENDOR_DIR}/ja_furigana_runtime.mjs"

# 3. Optional: link local ONNX exports & dictionaries for offline development.
if [[ "${1:-}" == "--from-local" ]]; then
  EXPORTS_DIR="${2:?Pass exports directory}"
  DICTS_DIR="${3:?Pass dictionaries directory}"
  mkdir -p "${ASSETS_DIR}"

  LEX_SRC="${DICTS_DIR}/lexicon_v5_pruned.tsv.gz"
  SPLITS_SRC="${DICTS_DIR}/furigana_splits.tsv.gz"
  link_or_copy "${LEX_SRC}" "${ASSETS_DIR}/lexicon.tsv.gz"
  link_or_copy "${SPLITS_SRC}" "${ASSETS_DIR}/furigana_splits.tsv.gz"

  stage_tier() {
    local src_dir="$1"
    local dst_name="$2"
    [[ -d "${src_dir}" ]] || return 0
    local dst_dir="${ASSETS_DIR}/${dst_name}"
    mkdir -p "${dst_dir}"
    for fname in char_vocab.json kana_vocab.json model_meta.json \
      encoder_int8.onnx scorer_int8.onnx encoder_fp16.onnx scorer_fp16.onnx; do
      if [[ -f "${src_dir}/${fname}" ]]; then
        link_or_copy "${src_dir}/${fname}" "${dst_dir}/${fname}"
      elif [[ -f "${src_dir}/onnx/${fname}" ]]; then
        link_or_copy "${src_dir}/onnx/${fname}" "${dst_dir}/${fname}"
      fi
    done
  }

  stage_tier "${EXPORTS_DIR}/small-6l" "small6l"
  stage_tier "${EXPORTS_DIR}/base-12l" "base12l"
  echo "Linked local ONNX exports & dictionaries into extension/assets/."
else
  echo "Extension runtime vendored! Models will auto-download & cache from Hugging Face on first use."
fi

echo "Done! Load ${EXT_DIR}/manifest.json in Firefox via about:debugging#/runtime/this-firefox"
