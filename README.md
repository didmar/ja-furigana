# ja-furigana

Context-aware Japanese furigana & kanji-to-kana reading inference runtime (JavaScript/WebGPU/WASM + lightweight ONNX-only Python package) and Firefox browser extension for the **[`didmar/ja-furigana`](https://huggingface.co/didmar/ja-furigana)** Lattice-CRF models.

- **Try it live in your browser:** **[didmar.github.io/ja-furigana](https://didmar.github.io/ja-furigana/)** (downloads & caches weights once from Hugging Face; runs 100% locally).
- **100% local inference:** Runs directly in Firefox (multi-core WASM or WebGPU) or locally via Python / Node.js ONNX Runtime — no server required.
- **Context-aware disambiguation:** Resolves heteronyms (`生物` *なまもの* vs. *せいぶつ*, `日本橋` *にほんばし* vs. *にっぽんばし*), numeral + counter sandhi (`4月1日` *しがつついたち* vs. `1日3回` *いちにちさんかい*, `20日` *はつか*), and particle readings (`は`/`へ`/`を`).
- **Fast split ONNX runtime:** Runs the character encoder once per window and scores pruned, length-bucketed lattice nodes (eliminating ~80% padding waste and skipping forced spans losslessly).
- **Calibrated confidence & alternatives:** Exact float64 DAG CRF per-span posterior probabilities and top-3 alternative readings.

> **Scope note:** `ja-furigana` predicts reading-level Japanese kana / furigana (`yomi`), not full TTS phonetic G2P (it does not output IPA/OpenJTalk phonemes, pitch accent, or katakana readings for Latin/English text).

---

## Repository Layout

```text
.
├── web/
│   ├── ja_furigana_runtime.mjs   # Zero-dependency ES module (Browser & Node.js)
│   └── demo.html                 # Interactive in-browser demo
├── extension/                    # Firefox extension (auto-downloads & caches HF weights)
├── python/ja_furigana/           # Lightweight ONNX-only Python package (no PyTorch)
├── scripts/setup_extension.sh    # Vendors onnxruntime-web for the Firefox extension
└── tests/                        # Python unit tests & Python <-> JS parity verifier
```

Model weights (`small-6l` 77M and `base-12l` 119M) and companion dictionaries are hosted on Hugging Face at **[`didmar/ja-furigana`](https://huggingface.co/didmar/ja-furigana)** (CC BY-SA 4.0).

---

## 1. Firefox Extension

The extension runs 100% locally in your browser:
- **Auto-annotates Japanese pages** (toggleable in the popup; skips English/Chinese/non-Japanese pages with zero overhead).
- **Viewport-first lazy annotation** (annotates visible text immediately and annotates remaining paragraphs as you scroll).
- **Multi-core WASM worker pool** (works out of the box without `SharedArrayBuffer`) + optional **WebGPU** acceleration.
- **Auto-downloads & caches** ONNX weights and dictionaries from Hugging Face on first use (offline thereafter).

### Setup & Load in Firefox

```bash
./scripts/setup_extension.sh
```

1. Open `about:debugging#/runtime/this-firefox` in Firefox.
2. Click **Load Temporary Add-on…** and select `extension/manifest.json`.
3. Visit any Japanese web page (or click the **字(じ)** toolbar icon / press `Alt+Shift+F`).

### Package `.xpi` for Permanent Firefox Install (AMO Self-Signing / Submission)

```bash
./scripts/package_xpi.sh
# Produces dist/ja-furigana-0.1.0.xpi (~6.5 MB, excludes model weights)
```

Upload `dist/ja-furigana-0.1.0.xpi` to [addons.mozilla.org](https://addons.mozilla.org/developers/addon/submit/distribution) (*On your own* for private self-signing, or *On this site* for public listing), then drag the signed `.xpi` into Firefox so it persists across restarts.

*(Offline dev tip: pass `./scripts/setup_extension.sh --from-local <exports_dir> <dicts_dir>` to bundle local weights instead of downloading from Hugging Face.)*

---

## 2. Python ONNX Inference (No PyTorch Required)

```bash
pip install -e .
```

```python
from ja_furigana import FuriganaAnnotator

# Downloads & caches ONNX weights and dictionaries from Hugging Face automatically
annotator = FuriganaAnnotator.from_pretrained(
    "didmar/ja-furigana",
    variant="base-12l",   # or "small-6l"
    precision="int8",     # or "fp16"
)

text = "近所のスーパーで新鮮な刺身を買ってきた。生物は傷みやすいので急いで帰った。"
rec = annotator.annotate(text)

print(rec.format_bracketed())
# 近所=きん.じょ 新鮮=しん.せん 刺身=さし.み 買=か 生物=なま.もの 傷=いた 急=いそ 帰=かえ

print(rec.format_html_ruby())
```

### CLI

```bash
ja-furigana "4月1日の午前7時30分に3人で1,000円の本を2冊買った。"
ja-furigana --html --file article.txt > article_ruby.html
```

---

## 3. JavaScript / Browser / Node.js Runtime

`web/ja_furigana_runtime.mjs` has **zero runtime dependencies** — bring your own `onnxruntime-web` or `onnxruntime-node`:

```js
import {
  FuriganaSplitter,
  Lexicon,
  formatBracketed,
  formatHtmlRuby,
  runFuriganaDocument,
} from "./web/ja_furigana_runtime.mjs";
```

To try the standalone browser demo locally:

```bash
python3 -m http.server 8080
# Open http://localhost:8080/web/demo.html
```

---

## License

- **Source code in this repository:** [MIT License](LICENSE).
- **Model weights & dictionaries (`didmar/ja-furigana` on Hugging Face):** [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (derived from `ku-nlp/deberta-v2-base-japanese-char-wwm`, UniDic 2.1.2 BSD, JMdict/KANJIDIC2/JmdictFurigana CC BY-SA 4.0, and Japanese Wikipedia CC BY-SA 4.0).
