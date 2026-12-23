"""Dictionary-derived word lattice DAG builder and inference-time pruning."""

from __future__ import annotations

import gzip
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from ja_furigana.numerals import generate_numeral_candidates
from ja_furigana.text import hira_to_kata, is_arabic_digit, is_kana_char, is_kanji

_CHAR_EXTRA_READINGS: dict[str, tuple[str, ...]] = {
    "は": ("ハ", "ワ"),
    "へ": ("ヘ", "エ"),
    "を": ("オ", "ヲ"),
    "ヶ": ("カ", "ガ", "ケ"),
    "ヵ": ("カ", "ガ"),
    "ケ": ("ケ", "カ", "ガ"),
    "ー": ("ー",),
}

_RENDAKU_MAP: dict[str, tuple[str, ...]] = {
    "カ": ("ガ",),
    "キ": ("ギ",),
    "ク": ("グ",),
    "ケ": ("ゲ",),
    "コ": ("ゴ",),
    "サ": ("ザ",),
    "シ": ("ジ",),
    "ス": ("ズ",),
    "セ": ("ゼ",),
    "ソ": ("ゾ",),
    "タ": ("ダ",),
    "チ": ("ジ", "ヂ"),
    "ツ": ("ズ", "ヅ"),
    "テ": ("デ",),
    "ト": ("ド",),
    "ハ": ("バ", "パ"),
    "ヒ": ("ビ", "ピ"),
    "フ": ("ブ", "プ"),
    "ヘ": ("ベ", "ペ"),
    "ホ": ("ボ", "ポ"),
}

_DEFAULT_ABSENT_COST = 15000
LEXICAL_FEAT_DIM = 8
NUM_NODE_TYPES = 8


def _is_separator(ch: str) -> bool:
    return unicodedata.category(ch)[0] in {"P", "S", "Z"} or ch.isspace()


def _rendaku_variants(reading: str) -> list[str]:
    if not reading:
        return []
    out = [reading]
    for voiced in _RENDAKU_MAP.get(reading[0], ()):
        out.append(voiced + reading[1:])
    return out


def classify_node_type(surface: str, reading: str, flags: int, is_numeral: bool) -> int:
    """Map a lattice node to its discrete class ID in `0 .. NUM_NODE_TYPES - 1`."""
    if not reading:
        return 0
    s_len = len(surface)
    if is_numeral and (flags & 2) == 0:
        return 6
    if s_len >= 2:
        if (flags & 2) != 0:
            return 2
        if (flags & 1) != 0:
            return 3
    if all(is_kana_char(ch) or ch == "ー" for ch in surface):
        return 1
    if s_len == 1 and is_kanji(surface[0]):
        return 4 if (flags & 3) != 0 else 5
    return 7


class Lexicon:
    """Compact surface -> tuple[reading, ...] dictionary with lexical-prior metadata."""

    def __init__(
        self,
        entries: dict[str, tuple[str, ...]],
        priors: dict[tuple[str, str], tuple[int, int]] | None = None,
    ) -> None:
        self.entries = entries
        self.priors: dict[tuple[str, str], tuple[int, int]] = priors or {}
        max_by_first: dict[str, int] = {}
        for surface in entries:
            if not surface:
                continue
            first = surface[0]
            prev = max_by_first.get(first, 0)
            if len(surface) > prev:
                max_by_first[first] = len(surface)
        self._max_len_by_first = max_by_first

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, surface: str) -> tuple[str, ...]:
        return self.entries.get(surface, ())

    def get_prior(self, surface: str, reading: str) -> tuple[int, int]:
        return self.priors.get((surface, reading), (0, _DEFAULT_ABSENT_COST))

    def matches_at(self, text: str, start: int) -> list[tuple[int, str, tuple[str, ...]]]:
        max_len = self._max_len_by_first.get(text[start], 0)
        if max_len == 0:
            return []
        limit = min(len(text), start + max_len)
        out: list[tuple[int, str, tuple[str, ...]]] = []
        for end in range(start + 1, limit + 1):
            sub = text[start:end]
            readings = self.entries.get(sub)
            if readings:
                out.append((end, sub, readings))
        return out

    @classmethod
    def load_tsv_gz(cls, path: str | Path) -> Lexicon:
        entries: dict[str, tuple[str, ...]] = {}
        priors: dict[tuple[str, str], tuple[int, int]] = {}
        with gzip.open(Path(path), "rt", encoding="utf-8") as fh:
            for line in fh:
                line = line.rstrip("\n")
                if not line:
                    continue
                surface, raw_readings = line.split("\t", 1)
                if "|" in raw_readings:
                    reads: list[str] = []
                    for tok in raw_readings.split(","):
                        parts = tok.split("|")
                        r = parts[0]
                        reads.append(r)
                        if len(parts) == 3:
                            priors[(surface, r)] = (int(parts[1]), int(parts[2]))
                    entries[surface] = tuple(reads)
                else:
                    entries[surface] = tuple(raw_readings.split(","))
        return cls(entries, priors if priors else None)


@dataclass(frozen=True)
class LatticeNode:
    """One candidate (span, reading) node in the sentence word lattice DAG."""

    id: int
    start: int
    end: int
    surface: str
    reading: str
    feats: tuple[float, ...] = (0.0, 0.0, 0.0, -1.0, 1.0, 1.0 / 6.0, 0.0, 0.0)
    node_type: int = 7


@dataclass(frozen=True)
class Lattice:
    """Word lattice DAG covering character indices 0..len(text)."""

    text: str
    nodes: tuple[LatticeNode, ...]
    by_start: tuple[tuple[LatticeNode, ...], ...]
    by_end: tuple[tuple[LatticeNode, ...], ...]

    @property
    def length(self) -> int:
        return len(self.text)


def build_lattice(
    text: str,
    lexicon: Lexicon,
    *,
    include_iteration_fallback: bool = True,
    include_numerals: bool = True,
) -> Lattice:
    """Construct a connected word lattice DAG over *text* from *lexicon* + semiotic/char nodes."""
    n = len(text)
    seen: set[tuple[int, int, str]] = set()
    numeral_keys: set[tuple[int, int, str]] = set()
    raw_nodes: list[tuple[int, int, str, str]] = []

    def _add(start: int, end: int, surface: str, reading: str, *, is_numeral: bool = False) -> None:
        key = (start, end, reading)
        if is_numeral:
            numeral_keys.add(key)
        if key not in seen:
            seen.add(key)
            raw_nodes.append((start, end, surface, reading))

    for i in range(n):
        ch = text[i]
        mid_number = (
            include_numerals and i > 0 and is_arabic_digit(text[i - 1]) and is_arabic_digit(ch)
        )
        if not mid_number:
            for end, surface, readings in lexicon.matches_at(text, i):
                if (
                    include_numerals
                    and is_arabic_digit(ch)
                    and end < n
                    and is_arabic_digit(text[end])
                    and all(is_arabic_digit(c) for c in surface)
                ):
                    continue
                for reading in readings:
                    _add(i, end, surface, reading)

        if include_numerals:
            is_ar = is_arabic_digit(ch)
            for end, surface, readings in generate_numeral_candidates(text, i):
                if not is_ar and lexicon.get(surface):
                    continue
                for reading in readings:
                    _add(i, end, surface, reading, is_numeral=True)

        if _is_separator(ch):
            _add(i, i + 1, ch, "")
        elif ch in _CHAR_EXTRA_READINGS:
            for r in _CHAR_EXTRA_READINGS[ch]:
                _add(i, i + 1, ch, r)
        elif is_kana_char(ch):
            _add(i, i + 1, ch, hira_to_kata(ch))
        elif include_iteration_fallback and ch == "々" and i > 0 and is_kanji(text[i - 1]):
            for base_r in lexicon.get(text[i - 1]):
                for variant in _rendaku_variants(base_r):
                    _add(i, i + 1, ch, variant)

        if not any(s == i and e == i + 1 for s, e, _ in seen):
            _add(i, i + 1, ch, hira_to_kata(unicodedata.normalize("NFKC", ch)))

    raw_nodes.sort(key=lambda item: (item[0], item[1], item[3]))
    span_counts: dict[tuple[int, int], int] = defaultdict(int)
    dict_spans_set: set[tuple[int, int]] = set()
    priors_cache: list[tuple[int, int, bool]] = []
    for s, e, surf, r in raw_nodes:
        span_counts[(s, e)] += 1
        flags, cost = lexicon.get_prior(surf, r)
        is_num = (s, e, r) in numeral_keys
        priors_cache.append((flags, cost, is_num))
        if (e - s) >= 2 and ((flags & 3) != 0 or is_num):
            dict_spans_set.add((s, e))
    dict_spans = tuple(dict_spans_set)

    node_list: list[LatticeNode] = []
    for idx, ((s, e, surf, r), (flags, cost, is_num)) in enumerate(
        zip(raw_nodes, priors_cache, strict=True)
    ):
        s_len = e - s
        is_whole_word = 1.0 if (s_len >= 2 and ((flags & 3) != 0 or is_num)) else 0.0
        is_jmdict = 1.0 if (flags & 1) != 0 else 0.0
        is_unidic = 1.0 if (flags & 2) != 0 else 0.0
        if (flags & 2) != 0 or ((flags & 1) != 0 and cost < _DEFAULT_ABSENT_COST):
            unidic_prior = max(-1.0, min(1.0, (10000.0 - float(cost)) / 5000.0))
        elif is_num:
            unidic_prior = 0.5
        else:
            unidic_prior = -1.0
        inv_cands = 1.0 / float(span_counts[(s, e)])
        span_len_norm = min(s_len, 6) / 6.0
        covered_by_longer = (
            1.0 if any(ls <= s and le >= e and (le - ls) > s_len for ls, le in dict_spans) else 0.0
        )
        kanji_ratio = sum(1 for ch in surf if is_kanji(ch)) / float(s_len)
        node_type = classify_node_type(surf, r, flags, is_num)
        node_list.append(
            LatticeNode(
                id=idx,
                start=s,
                end=e,
                surface=surf,
                reading=r,
                feats=(
                    is_whole_word,
                    is_jmdict,
                    is_unidic,
                    unidic_prior,
                    inv_cands,
                    span_len_norm,
                    covered_by_longer,
                    kanji_ratio,
                ),
                node_type=node_type,
            )
        )
    nodes = tuple(node_list)

    starts: list[list[LatticeNode]] = [[] for _ in range(n)]
    ends: list[list[LatticeNode]] = [[] for _ in range(n + 1)]
    for node in nodes:
        starts[node.start].append(node)
        ends[node.end].append(node)

    return Lattice(
        text=text,
        nodes=nodes,
        by_start=tuple(tuple(bucket) for bucket in starts),
        by_end=tuple(tuple(bucket) for bucket in ends),
    )


def prune_lattice(
    lattice: Lattice,
    lexicon: Lexicon,
    *,
    max_covered_unidic: int = 2,
) -> Lattice:
    """Prune redundant covered single-kanji fallback nodes while preserving all lexical features."""
    n = lattice.length
    if n == 0 or not lattice.nodes:
        return lattice

    cov_any_multi = [False] * n
    cov_unidic_multi = [False] * n
    single_has_dict = [False] * n
    single_has_unidic = [False] * n
    single_unidic_costs: list[list[tuple[int, int]]] = [[] for _ in range(n)]

    for nd in lattice.nodes:
        sl = nd.end - nd.start
        flags, cost = lexicon.get_prior(nd.surface, nd.reading)
        if sl >= 2 and (flags & 3) != 0:
            for p in range(nd.start, nd.end):
                cov_any_multi[p] = True
                if (flags & 2) != 0:
                    cov_unidic_multi[p] = True
        elif sl == 1 and is_kanji(nd.surface):
            if (flags & 3) != 0:
                single_has_dict[nd.start] = True
            if (flags & 2) != 0:
                single_has_unidic[nd.start] = True
                single_unidic_costs[nd.start].append((cost, nd.id))

    keep_unidic_ids: set[int] = set()
    for p in range(n):
        if cov_unidic_multi[p] and single_unidic_costs[p]:
            single_unidic_costs[p].sort()
            for _, nid in single_unidic_costs[p][:max_covered_unidic]:
                keep_unidic_ids.add(nid)

    new_nodes: list[LatticeNode] = []
    for nd in lattice.nodes:
        sl = nd.end - nd.start
        if sl == 1 and is_kanji(nd.surface):
            p = nd.start
            flags, _ = lexicon.get_prior(nd.surface, nd.reading)
            if flags == 0 and cov_any_multi[p] and single_has_dict[p]:
                continue
            if cov_unidic_multi[p] and single_has_unidic[p] and nd.id not in keep_unidic_ids:
                continue
        new_nodes.append(
            LatticeNode(
                id=len(new_nodes),
                start=nd.start,
                end=nd.end,
                surface=nd.surface,
                reading=nd.reading,
                feats=nd.feats,
                node_type=nd.node_type,
            )
        )

    starts: list[list[LatticeNode]] = [[] for _ in range(n)]
    ends: list[list[LatticeNode]] = [[] for _ in range(n + 1)]
    for nd in new_nodes:
        starts[nd.start].append(nd)
        ends[nd.end].append(nd)

    return Lattice(
        text=lattice.text,
        nodes=tuple(new_nodes),
        by_start=tuple(tuple(bucket) for bucket in starts),
        by_end=tuple(tuple(bucket) for bucket in ends),
    )


def find_unforced_node_indices(lattice: Lattice) -> list[int]:
    """Return node IDs participating in a branching choice (skipping forced `cover == 1` nodes)."""
    n = lattice.length
    cover = [0] * n
    for nd in lattice.nodes:
        for p in range(nd.start, nd.end):
            cover[p] += 1
    return [
        nd.id for nd in lattice.nodes if not all(cover[p] == 1 for p in range(nd.start, nd.end))
    ]
