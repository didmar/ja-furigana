"""Unit tests for lightweight ONNX-only Python inference package `ja_furigana`."""

from __future__ import annotations

import itertools

from ja_furigana.chunking import (
    apply_document_consistency,
    chunk_text_for_inference,
)
from ja_furigana.crf import viterbi_decode
from ja_furigana.furigana import FuriganaSplitter, decoded_path_to_furigana
from ja_furigana.lattice import (
    NUM_NODE_TYPES,
    Lexicon,
    build_lattice,
    find_unforced_node_indices,
    prune_lattice,
)
from ja_furigana.schema import PredictedRun, PredictionRecord


def test_lattice_pruning_and_forced_node_invariance() -> None:
    lex = Lexicon(
        entries={
            "東京": ("トウキョウ",),
            "東": ("ヒガシ", "トウ", "アズマ", "トン"),
            "京": ("キョウ", "ケイ", "ミヤコ"),
        },
        priors={
            ("東京", "トウキョウ"): (3, 3000),
            ("東", "ヒガシ"): (3, 5000),
            ("東", "トウ"): (3, 6000),
            ("東", "アズマ"): (3, 9000),
            ("東", "トン"): (0, 15000),
            ("京", "キョウ"): (3, 5000),
            ("京", "ケイ"): (1, 15000),
            ("京", "ミヤコ"): (0, 15000),
        },
    )
    lat = build_lattice("東京。", lex)
    pruned = prune_lattice(lat, lex, max_covered_unidic=2)

    assert {n.reading for n in pruned.nodes if n.surface == "東"} == {"ヒガシ", "トウ"}
    assert {n.reading for n in pruned.nodes if n.surface == "京"} == {"キョウ"}

    unforced = set(find_unforced_node_indices(pruned))
    assert len(unforced) < len(pruned.nodes)  # punctuation `。` is forced

    scores = [
        0.2 * (i % 5) + (2.0 if n.surface == "東京" else 0.0) for i, n in enumerate(pruned.nodes)
    ]
    masked = [scores[i] if i in unforced else 0.0 for i in range(len(pruned.nodes))]
    transitions = [
        [0.05 * ((r + c) % 3) for c in range(NUM_NODE_TYPES)] for r in range(NUM_NODE_TYPES + 2)
    ]

    d1 = viterbi_decode(scores, pruned, transitions=transitions)
    d2 = viterbi_decode(masked, pruned, transitions=transitions)
    assert d1.reading == d2.reading == "トウキョウ"
    assert abs(d1.confidence - d2.confidence) < 1e-6


def test_furigana_decoder_and_html_formatting() -> None:
    lex = Lexicon({"今日": ("キョウ",), "食べる": ("タベル",)})
    splitter = FuriganaSplitter()
    splitter.add_curated("今日", "きょう", [("今日", "きょう")])

    lat = build_lattice("今日は食べる", lex)
    scores = [3.0 if n.surface in {"今日", "食べる"} else 0.0 for n in lat.nodes]
    decoded = viterbi_decode(scores, lat)
    rec = decoded_path_to_furigana("今日は食べる", decoded, splitter, scores=scores, lattice=lat)

    assert rec.format_bracketed() == "今日=きょう 食=た"
    html_out = rec.format_html_ruby()
    assert "<ruby" in html_out and "<rt>きょう</rt>" in html_out and "<rt>た</rt>" in html_out


def test_chunking_and_document_consistency() -> None:
    text = "。".join(f"第{i}章の本文です" for i in range(60)) + "。"
    chunks = chunk_text_for_inference(text, max_chars=200, context_chars=40)
    assert len(chunks) > 1
    assert chunks[0].keep_start == 0
    assert chunks[-1].keep_end == len(text)
    for prev, cur in itertools.pairwise(chunks):
        assert prev.keep_end == cur.keep_start
        assert len(cur.text) <= 200

    rec = PredictionRecord(
        text="日本橋（にっぽんばし）は大阪にある。日本橋を歩いた。",
        runs=[
            PredictedRun(
                0, 3, "日本橋", [("日本橋", "にほんばし")], 0.90, [("にっぽんばし", 0.09)]
            ),
            PredictedRun(
                18, 21, "日本橋", [("日本橋", "にほんばし")], 0.60, [("にっぽんばし", 0.35)]
            ),
        ],
    )
    cons = apply_document_consistency(rec)
    assert [r.reading for r in cons.runs] == ["にっぽんばし", "にっぽんばし"]
