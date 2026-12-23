"""Split length-bucketed ONNX Runtime inference wrapper for `didmar/ja-furigana`."""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort

from ja_furigana.chunking import annotate_long_text
from ja_furigana.crf import DecodedPath, viterbi_decode
from ja_furigana.furigana import (
    DEFAULT_NUMERAL_MODE,
    FuriganaSplitter,
    NumeralMode,
    decoded_path_to_furigana,
)
from ja_furigana.lattice import (
    LEXICAL_FEAT_DIM,
    Lattice,
    Lexicon,
    build_lattice,
    find_unforced_node_indices,
    prune_lattice,
)
from ja_furigana.schema import PredictionRecord

DEFAULT_REPO_ID = "didmar/ja-furigana"
Variant = Literal["small-6l", "base-12l"]
Precision = Literal["int8", "fp16"]

_LENGTH_BUCKETS = (3, 5, 8, 12)


def encode_chars(text: str, char_vocab: dict) -> list[int]:
    """1-to-1 character tokenizer matching the exported ONNX models (`len == len(text) + 2`)."""
    vocab: dict[str, int] = char_vocab["vocab"]
    unk_id = int(char_vocab["unk_id"])
    ids = [int(char_vocab["cls_id"])]
    for ch in text:
        tid = vocab.get(ch)
        if tid is None:
            norm = unicodedata.normalize("NFKC", ch)
            tid = vocab.get(norm)
            if tid is None and norm:
                tid = vocab.get(norm[0])
        ids.append(unk_id if tid is None else int(tid))
    ids.append(int(char_vocab["sep_id"]))
    return ids


def _encode_reading(
    reading: str, tok_to_id: dict[str, int], empty_id: int, unk_id: int
) -> list[int]:
    if not reading:
        return [empty_id]
    return [tok_to_id.get(ch, unk_id) for ch in reading]


def _pick_bucket(val: int, caps: tuple[int, ...] = _LENGTH_BUCKETS) -> int:
    for cap in caps:
        if val <= cap:
            return cap
    return 64 * ((val + 63) // 64)


class FuriganaAnnotator:
    """High-level ONNX Runtime annotator for `ja-furigana` (no PyTorch required)."""

    def __init__(
        self,
        encoder_session: ort.InferenceSession,
        scorer_session: ort.InferenceSession,
        lexicon: Lexicon,
        splitter: FuriganaSplitter,
        char_vocab: dict,
        kana_vocab: dict,
        model_meta: dict,
        *,
        prune: bool = True,
        skip_forced: bool = True,
        numeral_mode: NumeralMode = DEFAULT_NUMERAL_MODE,
        document_consistency: bool = True,
    ) -> None:
        self.encoder_session = encoder_session
        self.scorer_session = scorer_session
        self.lexicon = lexicon
        self.splitter = splitter
        self.char_vocab = char_vocab
        self.kana_vocab = kana_vocab
        self.model_meta = model_meta
        self.prune = prune
        self.skip_forced = skip_forced
        self.numeral_mode = numeral_mode
        self.document_consistency = document_consistency

        self._tok_to_id = {t: i for i, t in enumerate(kana_vocab["id_to_token"])}
        self._empty_id = int(kana_vocab["empty_id"])
        self._unk_id = int(kana_vocab["unk_id"])
        self._fdim = int(model_meta.get("lexical_feat_dim", LEXICAL_FEAT_DIM))
        self._transitions = model_meta.get("transitions")

    @classmethod
    def from_local_dir(
        cls,
        model_dir: str | Path,
        lexicon_path: str | Path,
        splits_path: str | Path,
        *,
        precision: Precision = "int8",
        providers: Sequence[str] | None = None,
        num_threads: int = 4,
        prune: bool = True,
        skip_forced: bool = True,
        numeral_mode: NumeralMode = DEFAULT_NUMERAL_MODE,
        document_consistency: bool = True,
    ) -> FuriganaAnnotator:
        """Load split ONNX models and dictionaries from local paths."""
        mdir = Path(model_dir)
        onnx_dir = mdir / "onnx" if (mdir / "onnx").is_dir() else mdir
        enc_path = onnx_dir / f"encoder_{precision}.onnx"
        scr_path = onnx_dir / f"scorer_{precision}.onnx"
        if not enc_path.is_file() or not scr_path.is_file():
            raise FileNotFoundError(f"Expected {enc_path} and {scr_path}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        eps = list(providers) if providers is not None else ["CPUExecutionProvider"]

        enc_sess = ort.InferenceSession(str(enc_path), sess_options=opts, providers=eps)
        scr_sess = ort.InferenceSession(str(scr_path), sess_options=opts, providers=eps)
        char_vocab = json.loads((mdir / "char_vocab.json").read_text(encoding="utf-8"))
        kana_vocab = json.loads((mdir / "kana_vocab.json").read_text(encoding="utf-8"))
        model_meta = json.loads((mdir / "model_meta.json").read_text(encoding="utf-8"))
        lexicon = Lexicon.load_tsv_gz(lexicon_path)
        splitter = FuriganaSplitter.load_tsv_gz(splits_path)

        return cls(
            enc_sess,
            scr_sess,
            lexicon,
            splitter,
            char_vocab,
            kana_vocab,
            model_meta,
            prune=prune,
            skip_forced=skip_forced,
            numeral_mode=numeral_mode,
            document_consistency=document_consistency,
        )

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = DEFAULT_REPO_ID,
        *,
        variant: Variant = "base-12l",
        precision: Precision = "int8",
        revision: str | None = None,
        token: str | bool | None = None,
        providers: Sequence[str] | None = None,
        num_threads: int = 4,
        prune: bool = True,
        skip_forced: bool = True,
        numeral_mode: NumeralMode = DEFAULT_NUMERAL_MODE,
        document_consistency: bool = True,
    ) -> FuriganaAnnotator:
        """Download (and cache) ONNX weights & dictionaries from Hugging Face Hub."""
        from huggingface_hub import hf_hub_download

        def _dl(filename: str) -> Path:
            return Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    revision=revision,
                    token=token,
                )
            )

        enc_path = _dl(f"{variant}/onnx/encoder_{precision}.onnx")
        scr_path = _dl(f"{variant}/onnx/scorer_{precision}.onnx")
        cv_path = _dl(f"{variant}/char_vocab.json")
        kv_path = _dl(f"{variant}/kana_vocab.json")
        meta_path = _dl(f"{variant}/model_meta.json")
        lex_path = _dl("dictionaries/lexicon_v5_pruned.tsv.gz")
        splits_path = _dl("dictionaries/furigana_splits.tsv.gz")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        eps = list(providers) if providers is not None else ["CPUExecutionProvider"]

        enc_sess = ort.InferenceSession(str(enc_path), sess_options=opts, providers=eps)
        scr_sess = ort.InferenceSession(str(scr_path), sess_options=opts, providers=eps)
        char_vocab = json.loads(cv_path.read_text(encoding="utf-8"))
        kana_vocab = json.loads(kv_path.read_text(encoding="utf-8"))
        model_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        lexicon = Lexicon.load_tsv_gz(lex_path)
        splitter = FuriganaSplitter.load_tsv_gz(splits_path)

        return cls(
            enc_sess,
            scr_sess,
            lexicon,
            splitter,
            char_vocab,
            kana_vocab,
            model_meta,
            prune=prune,
            skip_forced=skip_forced,
            numeral_mode=numeral_mode,
            document_consistency=document_consistency,
        )

    def _score_lattice(self, text: str, lattice: Lattice) -> np.ndarray:
        n_nodes = len(lattice.nodes)
        scores = np.zeros(n_nodes, dtype=np.float32)
        if n_nodes == 0:
            return scores

        target_ids = (
            find_unforced_node_indices(lattice) if self.skip_forced else list(range(n_nodes))
        )
        if not target_ids:
            return scores

        char_ids = encode_chars(text, self.char_vocab)
        input_ids = np.array([char_ids], dtype=np.int64)
        attention_mask = np.ones_like(input_ids, dtype=np.int64)
        memory, mem_bias = self.encoder_session.run(
            ["memory", "mem_bias"],
            {"input_ids": input_ids, "attention_mask": attention_mask},
        )

        # Group unforced nodes by tight token length bucket T = len(surface) + len(reading).
        buckets: dict[int, list[tuple[int, int, list[int]]]] = {}
        for nid in target_ids:
            nd = lattice.nodes[nid]
            s_len = nd.end - nd.start
            r_seq = _encode_reading(nd.reading, self._tok_to_id, self._empty_id, self._unk_id)
            cap = _pick_bucket(s_len + len(r_seq))
            buckets.setdefault(cap, []).append((nid, s_len, r_seq))

        fdim = self._fdim
        for items in buckets.values():
            bn = len(items)
            bt = max(s_len + len(r_seq) for _, s_len, r_seq in items)
            surf_idx = np.zeros((bn, bt), dtype=np.int64)
            is_surf = np.zeros((bn, bt), dtype=np.float32)
            read_ids = np.zeros((bn, bt), dtype=np.int64)
            is_read = np.zeros((bn, bt), dtype=np.float32)
            node_valid = np.zeros((bn, bt), dtype=np.float32)
            node_feats = np.zeros((bn, fdim), dtype=np.float32)

            for row_i, (nid, s_len, r_seq) in enumerate(items):
                nd = lattice.nodes[nid]
                for k in range(s_len):
                    surf_idx[row_i, k] = nd.start + k
                    is_surf[row_i, k] = 1.0
                    node_valid[row_i, k] = 1.0
                for k, rid in enumerate(r_seq):
                    read_ids[row_i, s_len + k] = rid
                    is_read[row_i, s_len + k] = 1.0
                    node_valid[row_i, s_len + k] = 1.0
                node_feats[row_i, :] = nd.feats[:fdim]

            out = self.scorer_session.run(
                ["node_scores"],
                {
                    "memory": memory,
                    "mem_bias": mem_bias,
                    "surf_char_idx": surf_idx,
                    "is_surf": is_surf,
                    "read_ids": read_ids,
                    "is_read": is_read,
                    "node_valid": node_valid,
                    "node_feats": node_feats,
                },
            )[0]
            for row_i, (nid, _, _) in enumerate(items):
                scores[nid] = out[row_i]

        return scores

    def decode_window(self, text: str) -> tuple[DecodedPath, Lattice, np.ndarray]:
        """Run Lattice-CRF decoding on a single window (<= 510 chars)."""
        lattice = build_lattice(text, self.lexicon)
        if self.prune:
            lattice = prune_lattice(lattice, self.lexicon)
        scores = self._score_lattice(text, lattice)
        decoded = viterbi_decode(scores.tolist(), lattice, transitions=self._transitions)
        return decoded, lattice, scores

    def annotate_window(
        self,
        text: str,
        *,
        numeral_mode: NumeralMode | None = None,
        top_k_alternatives: int = 3,
    ) -> PredictionRecord:
        """Annotate a single window (<= 510 chars) with structured per-kanji furigana."""
        decoded, lattice, scores = self.decode_window(text)
        return decoded_path_to_furigana(
            text,
            decoded,
            self.splitter,
            scores=scores.tolist(),
            lattice=lattice,
            transitions=self._transitions,
            top_k_alternatives=top_k_alternatives,
            numeral_mode=numeral_mode or self.numeral_mode,
        )

    def annotate(
        self,
        text: str,
        *,
        max_chars: int = 480,
        context_chars: int = 120,
        numeral_mode: NumeralMode | None = None,
        document_consistency: bool | None = None,
        top_k_alternatives: int = 3,
    ) -> PredictionRecord:
        """Annotate arbitrary-length Japanese text with context-preserving chunking."""
        mode = numeral_mode or self.numeral_mode
        use_cons = (
            self.document_consistency if document_consistency is None else document_consistency
        )
        return annotate_long_text(
            text,
            lambda win: self.annotate_window(
                win, numeral_mode=mode, top_k_alternatives=top_k_alternatives
            ),
            max_chars=max_chars,
            context_chars=context_chars,
            document_consistency=use_cons,
            splitter=self.splitter,
        )

    def annotate_bracketed(self, text: str, **kwargs) -> str:
        return self.annotate(text, **kwargs).format_bracketed()

    def annotate_html_ruby(self, text: str, **kwargs) -> str:
        return self.annotate(text, **kwargs).format_html_ruby()
