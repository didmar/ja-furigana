"""Structured per-kanji hiragana furigana decoder with exact CRF span confidence & alternatives."""

from __future__ import annotations

import gzip
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

from ja_furigana.crf import (
    _NEG_INF,
    DecodedPath,
    normalize_transitions,
    py_logsumexp,
    unconstrained_alpha_beta,
    unconstrained_alpha_beta_fo,
)
from ja_furigana.lattice import NUM_NODE_TYPES, Lattice, LatticeNode, _rendaku_variants
from ja_furigana.numerals import strip_splittable_counter_reading
from ja_furigana.schema import PredictedRun, PredictionRecord, SubSpan
from ja_furigana.text import (
    extract_kanji_runs,
    hira_to_kata,
    is_arabic_digit,
    is_kana_char,
    is_kanji,
    kata_to_hira,
    normalize_baseline_reading,
    normalize_jkyb_kana,
)

NumeralMode = Literal["all", "counters", "jukujikun_only"]
DEFAULT_NUMERAL_MODE: NumeralMode = "all"

_UNSPLITTABLE_DIGIT_JUKUJIKUN: frozenset[tuple[str, str]] = frozenset(
    {
        ("1日", "ついたち"),
        ("１日", "ついたち"),
        ("2日", "ふつか"),
        ("２日", "ふつか"),
        ("3日", "みっか"),
        ("３日", "みっか"),
        ("4日", "よっか"),
        ("４日", "よっか"),
        ("5日", "いつか"),
        ("５日", "いつか"),
        ("6日", "むいか"),
        ("６日", "むいか"),
        ("7日", "なのか"),
        ("７日", "なのか"),
        ("8日", "ようか"),
        ("８日", "ようか"),
        ("9日", "ここのか"),
        ("９日", "ここのか"),
        ("10日", "とおか"),
        ("１０日", "とおか"),
        ("14日", "じゅうよっか"),
        ("１４日", "じゅうよっか"),
        ("20日", "はつか"),
        ("２０日", "はつか"),
        ("24日", "にじゅうよっか"),
        ("２４日", "にじゅうよっか"),
        ("1人", "ひとり"),
        ("１人", "ひとり"),
        ("2人", "ふたり"),
        ("２人", "ふたり"),
        ("20歳", "はたち"),
        ("２０歳", "はたち"),
        ("20才", "はたち"),
        ("２０才", "はたち"),
    }
)

_ANCHOR_EQUIVALENTS: dict[str, tuple[str, ...]] = {
    "は": ("は", "わ"),
    "へ": ("へ", "え"),
    "を": ("を", "お"),
    "ヶ": ("か", "が", "け"),
    "ヵ": ("か", "が"),
    "ケ": ("け", "か", "が"),
}

_INVALID_KANJI_HEAD = frozenset({"を", "っ", "ん", "ー"})


def _has_kana(text: str) -> bool:
    return any(is_kana_char(ch) for ch in text)


def _is_unsplittable_digit_jukujikun(surface: str, hira_reading: str) -> bool:
    if (surface, hira_reading) in _UNSPLITTABLE_DIGIT_JUKUJIKUN:
        return True
    ascii_surf = "".join(
        chr(ord(ch) - 0xFF10 + 0x0030) if 0xFF10 <= ord(ch) <= 0xFF19 else ch for ch in surface
    )
    return (ascii_surf, hira_reading) in _UNSPLITTABLE_DIGIT_JUKUJIKUN


def _anchor_candidates(segment: str) -> list[tuple[str, int]]:
    choices: list[tuple[tuple[str, int], ...]] = []
    for ch in segment:
        if ch in _ANCHOR_EQUIVALENTS:
            opts = _ANCHOR_EQUIVALENTS[ch]
            choices.append(tuple((opt, 0 if idx == 0 else 1) for idx, opt in enumerate(opts)))
        elif is_kana_char(ch):
            choices.append(((kata_to_hira(ch), 0),))
        elif ch == "ー":
            choices.append((("ー", 0), ("あ", 1), ("い", 1), ("う", 1), ("え", 1), ("お", 1)))
        else:
            choices.append((("", 0),))

    results: list[tuple[str, int]] = [("", 0)]
    for opts in choices:
        next_res: list[tuple[str, int]] = []
        for prefix, p_cost in results:
            for opt, o_cost in opts:
                next_res.append((prefix + opt, p_cost + o_cost))
                if len(next_res) >= 16:
                    break
            if len(next_res) >= 16:
                break
        results = next_res
    return results


def _align_mixed_surface(
    surface: str,
    hira_reading: str,
) -> list[tuple[int, int, str, str | None]] | None:
    pieces: list[tuple[bool, int, int, str]] = []
    i = 0
    n = len(surface)
    while i < n:
        flag = is_kanji(surface[i])
        j = i + 1
        while j < n and is_kanji(surface[j]) == flag:
            j += 1
        pieces.append((flag, i, j, surface[i:j]))
        i = j

    num_p = len(pieces)
    r_len = len(hira_reading)
    memo: dict[tuple[int, int], tuple[int, list[tuple[int, int, str, str | None]]] | None] = {}

    def _solve(p_idx: int, r_idx: int) -> tuple[int, list[tuple[int, int, str, str | None]]] | None:
        key = (p_idx, r_idx)
        if key in memo:
            return memo[key]
        if p_idx == num_p:
            res = (0, []) if r_idx == r_len else None
            memo[key] = res
            return res

        is_k, s_start, s_end, sub = pieces[p_idx]
        best: tuple[int, list[tuple[int, int, str, str | None]]] | None = None

        if not is_k:
            for cand, a_cost in _anchor_candidates(sub):
                if hira_reading.startswith(cand, r_idx):
                    rest = _solve(p_idx + 1, r_idx + len(cand))
                    if rest is not None:
                        total_cost = a_cost + rest[0]
                        if best is None or total_cost < best[0]:
                            best = (total_cost, [(s_start, s_end, sub, None), *rest[1]])
            memo[key] = best
            return best

        if p_idx == num_p - 1:
            if r_idx < r_len:
                sub_r = hira_reading[r_idx:]
                pen = 2 if sub_r[0] in _INVALID_KANJI_HEAD else 0
                res = (pen, [(s_start, s_end, sub, sub_r)])
                memo[key] = res
                return res
            memo[key] = None
            return None

        for next_r in range(r_idx + 1, r_len + 1):
            rest = _solve(p_idx + 1, next_r)
            if rest is not None:
                sub_r = hira_reading[r_idx:next_r]
                pen = 2 if sub_r[0] in _INVALID_KANJI_HEAD else 0
                total_cost = pen + rest[0]
                if best is None or total_cost < best[0]:
                    best = (total_cost, [(s_start, s_end, sub, sub_r), *rest[1]])

        memo[key] = best
        return best

    solved = _solve(0, 0)
    return solved[1] if solved is not None else None


class FuriganaSplitter:
    """Curated JmdictFurigana per-kanji splitter with DP compound fallback."""

    def __init__(self) -> None:
        self.curated: dict[tuple[str, str], tuple[SubSpan, ...]] = {}
        self._curated_canon: dict[tuple[str, str], tuple[SubSpan, ...]] = {}
        self.single_kanji: dict[str, set[str]] = defaultdict(set)
        self._max_curated_len: dict[str, int] = {}

    def add_curated(
        self,
        surface: str,
        reading_hira: str,
        units: Sequence[SubSpan],
        *,
        overwrite: bool = False,
    ) -> None:
        if not surface or not reading_hira or not units:
            return
        units_t = tuple(units)
        key = (surface, reading_hira)
        if overwrite or key not in self.curated:
            self.curated[key] = units_t
        canon = normalize_jkyb_kana(reading_hira)
        if canon:
            ckey = (surface, canon)
            if overwrite or ckey not in self._curated_canon:
                self._curated_canon[ckey] = units_t
        first = surface[0]
        if len(surface) > self._max_curated_len.get(first, 0):
            self._max_curated_len[first] = len(surface)
        for sub, rt in units_t:
            if len(sub) == 1 and is_kanji(sub) and rt:
                self.single_kanji[sub].add(rt)

    def lookup_curated(self, surface: str, reading_hira: str) -> tuple[SubSpan, ...] | None:
        hit = self.curated.get((surface, reading_hira))
        if hit is not None:
            return hit
        canon = normalize_jkyb_kana(reading_hira)
        if canon:
            return self._curated_canon.get((surface, canon))
        return None

    @classmethod
    def load_tsv_gz(cls, path: str | Path) -> FuriganaSplitter:
        splitter = cls()
        with gzip.open(Path(path), "rt", encoding="utf-8") as fh:
            for line in fh:
                line = line.rstrip("\n")
                if not line:
                    continue
                parts = line.split("\t")
                if parts[0] == "#S" and len(parts) == 3:
                    splitter.single_kanji[parts[1]].update(parts[2].split(","))
                elif len(parts) == 3:
                    surface, reading, encoded = parts
                    units: list[SubSpan] = []
                    for tok in encoded.split("|"):
                        sub, rt = tok.split(":", 1)
                        units.append((sub, rt))
                    splitter.add_curated(surface, reading, units, overwrite=False)
        return splitter

    def _single_kanji_matches(self, surface: str, idx: int, cand_hira: str) -> bool:
        ch = surface[idx]
        if cand_hira in self.single_kanji.get(ch, ()):
            return True
        if ch == "々" and idx > 0 and is_kanji(surface[idx - 1]):
            prev_ch = surface[idx - 1]
            cand_kata = hira_to_kata(cand_hira)
            for base in self.single_kanji.get(prev_ch, ()):
                if cand_kata in _rendaku_variants(hira_to_kata(base)):
                    return True
        return False

    def split_kanji_run(self, surface: str, reading_hira: str) -> list[SubSpan]:
        if not surface:
            return []
        if len(surface) == 1:
            return [(surface, reading_hira)]

        direct = self.lookup_curated(surface, reading_hira)
        if direct is not None:
            return list(direct)

        n = len(surface)
        m = len(reading_hira)
        dp: dict[tuple[int, int], tuple[float, list[SubSpan]]] = {(0, 0): (0.0, [])}

        for i in range(n):
            max_c_len = self._max_curated_len.get(surface[i], 0)
            reachable_js = [j for (ii, j) in dp if ii == i]
            for j in reachable_js:
                base_cost, base_units = dp[(i, j)]
                if max_c_len >= 2:
                    hi_i = min(n, i + max_c_len)
                    for i2 in range(i + 2, hi_i + 1):
                        sub = surface[i:i2]
                        max_j2 = min(m, j + (i2 - i) * 6)
                        for j2 in range(j + 1, max_j2 + 1):
                            sub_r = reading_hira[j:j2]
                            hit = self.lookup_curated(sub, sub_r)
                            if hit is not None:
                                new_cost = base_cost + 0.5
                                state = (i2, j2)
                                prev = dp.get(state)
                                if prev is None or new_cost < prev[0]:
                                    dp[state] = (new_cost, [*base_units, *hit])

                max_j2 = min(m, j + 6)
                for j2 in range(j + 1, max_j2 + 1):
                    sub_r = reading_hira[j:j2]
                    if self._single_kanji_matches(surface, i, sub_r):
                        new_cost = base_cost + 1.0
                        state = (i + 1, j2)
                        prev = dp.get(state)
                        if prev is None or new_cost < prev[0]:
                            dp[state] = (new_cost, [*base_units, (surface[i], sub_r)])

        goal = dp.get((n, m))
        if goal is not None:
            return goal[1]
        return [(surface, reading_hira)]

    def extract_node_kanji_units(
        self,
        node: LatticeNode,
        *,
        numeral_mode: NumeralMode = DEFAULT_NUMERAL_MODE,
    ) -> list[tuple[int, int, str, str]]:
        surface = node.surface
        has_kanji = any(is_kanji(ch) for ch in surface)
        if not has_kanji:
            if numeral_mode == "all" and any(is_arabic_digit(ch) for ch in surface):
                raw_hira = kata_to_hira(node.reading)
                k_start = len(surface)
                while k_start > 0 and (
                    is_kana_char(surface[k_start - 1]) or surface[k_start - 1] == "ー"
                ):
                    k_start -= 1
                if 0 < k_start < len(surface):
                    suffix_hira = kata_to_hira(surface[k_start:])
                    if raw_hira.endswith(suffix_hira) and len(raw_hira) > len(suffix_hira):
                        num_hira = normalize_baseline_reading(raw_hira[: -len(suffix_hira)])
                        if num_hira and _has_kana(num_hira):
                            return [(node.start, node.start + k_start, surface[:k_start], num_hira)]
                hira = normalize_baseline_reading(node.reading)
                if hira and _has_kana(hira):
                    return [(node.start, node.end, surface, hira)]
            return []

        hira = normalize_baseline_reading(node.reading)
        if not hira:
            return []

        if is_arabic_digit(surface[0]):
            if numeral_mode in ("all", "counters") or _is_unsplittable_digit_jukujikun(
                surface, hira
            ):
                return [(node.start, node.end, surface, hira)]
            counter_r = strip_splittable_counter_reading(surface, hira)
            if counter_r is not None:
                d_end = 0
                while d_end < len(surface) and (
                    is_arabic_digit(surface[d_end])
                    or surface[d_end] in {",", "，", "、", ".", "．"}
                ):
                    d_end += 1
                counter_surf = surface[d_end:]
                if all(is_kanji(ch) for ch in counter_surf):
                    units = self.split_kanji_run(counter_surf, counter_r)
                    out_c: list[tuple[int, int, str, str]] = []
                    cur_c = node.start + d_end
                    for sub, rt in units:
                        out_c.append((cur_c, cur_c + len(sub), sub, rt))
                        cur_c += len(sub)
                    return out_c
                aligned_c = _align_mixed_surface(counter_surf, counter_r)
                if aligned_c is not None:
                    out_c = []
                    for rel_s, _rel_e, sub, sub_r in aligned_c:
                        if sub_r is None:
                            continue
                        sub_units = self.split_kanji_run(sub, sub_r)
                        cur_c = node.start + d_end + rel_s
                        for u_surf, u_rt in sub_units:
                            out_c.append((cur_c, cur_c + len(u_surf), u_surf, u_rt))
                            cur_c += len(u_surf)
                    return out_c

        if all(is_kanji(ch) for ch in surface):
            units = self.split_kanji_run(surface, hira)
            out: list[tuple[int, int, str, str]] = []
            cursor = node.start
            for sub, rt in units:
                out.append((cursor, cursor + len(sub), sub, rt))
                cursor += len(sub)
            return out

        aligned = _align_mixed_surface(surface, hira)
        if aligned is not None:
            out = []
            for rel_s, _rel_e, sub, sub_r in aligned:
                if sub_r is None:
                    continue
                sub_units = self.split_kanji_run(sub, sub_r)
                cursor = node.start + rel_s
                for u_surf, u_rt in sub_units:
                    out.append((cursor, cursor + len(u_surf), u_surf, u_rt))
                    cursor += len(u_surf)
            return out

        k_runs = extract_kanji_runs(surface)
        if len(k_runs) == 1:
            kr = k_runs[0]
            return [(node.start + kr.start, node.start + kr.end, kr.surface, hira)]
        out = []
        for idx, kr in enumerate(k_runs):
            r_part = hira if idx == 0 else hira[-1:]
            out.append((node.start + kr.start, node.start + kr.end, kr.surface, r_part))
        return out


def _local_nbest_paths(
    lattice: Lattice,
    score_list: Sequence[float],
    b_start: int,
    b_end: int,
    *,
    beam_k: int = 24,
    trans_rows: list[list[float]] | None = None,
) -> list[tuple[float, tuple[LatticeNode, ...]]]:
    span_len = b_end - b_start
    beam: list[list[tuple[float, tuple[LatticeNode, ...]]]] = [[] for _ in range(span_len + 1)]
    beam[0] = [(0.0, ())]

    for pos in range(b_start + 1, b_end + 1):
        cands: list[tuple[float, tuple[LatticeNode, ...]]] = []
        for node in lattice.by_end[pos]:
            if node.start < b_start:
                continue
            prev_list = beam[node.start - b_start]
            if not prev_list:
                continue
            ns = score_list[node.id]
            nc = node.node_type
            for ps, pnodes in prev_list:
                tr = trans_rows[pnodes[-1].node_type][nc] if (trans_rows and pnodes) else 0.0
                cands.append((ps + tr + ns, (*pnodes, node)))
        cands.sort(key=lambda item: item[0], reverse=True)
        beam[pos - b_start] = cands[:beam_k]

    return beam[span_len]


def _fo_prefix_score(
    start_pos: int,
    first_type: int,
    alpha_fo: list[list[float]],
    trans_rows: list[list[float]],
) -> float:
    k = NUM_NODE_TYPES
    if start_pos == 0:
        return trans_rows[k][first_type]
    a_row = alpha_fo[start_pos]
    terms = [a_row[p] + trans_rows[p][first_type] for p in range(k) if a_row[p] > _NEG_INF * 0.5]
    return py_logsumexp(terms) if terms else _NEG_INF


def _project_nodes_reading_for_span(
    nodes: Iterable[LatticeNode],
    span_start: int,
    span_end: int,
    splitter: FuriganaSplitter,
    *,
    numeral_mode: NumeralMode = DEFAULT_NUMERAL_MODE,
) -> str | None:
    parts: list[str] = []
    covered_end = span_start
    for node in nodes:
        if node.end <= span_start or node.start >= span_end:
            continue
        for u_s, u_e, _u_surf, u_rt in splitter.extract_node_kanji_units(
            node, numeral_mode=numeral_mode
        ):
            if u_s >= span_start and u_e <= span_end:
                parts.append(u_rt)
                covered_end = max(covered_end, u_e)
    if not parts or covered_end < span_end:
        return None
    return "".join(parts)


def _compute_span_confidence_and_alts(
    run_start: int,
    run_end: int,
    chosen_reading: str,
    decoded_nodes: Sequence[LatticeNode],
    lattice: Lattice,
    score_list: Sequence[float],
    log_z: float,
    alpha: Sequence[Any],
    beta: Sequence[Any],
    splitter: FuriganaSplitter,
    *,
    trans_rows: list[list[float]] | None = None,
    top_k_alternatives: int = 3,
    min_alt_prob: float = 1e-4,
    numeral_mode: NumeralMode = DEFAULT_NUMERAL_MODE,
) -> tuple[float, list[tuple[str, float]] | None]:
    covering = [n for n in decoded_nodes if n.end > run_start and n.start < run_end]
    if not covering:
        return 0.0, ([] if top_k_alternatives > 0 else None)

    b_start = covering[0].start
    b_end = covering[-1].end
    prob_by_reading: dict[str, float] = defaultdict(float)

    local_paths = _local_nbest_paths(
        lattice, score_list, b_start, b_end, beam_k=24, trans_rows=trans_rows
    )
    for local_score, path_nodes in local_paths:
        if not path_nodes:
            continue
        if trans_rows is None:
            log_p = alpha[b_start] + local_score + beta[b_end] - log_z
        else:
            left = _fo_prefix_score(b_start, path_nodes[0].node_type, alpha, trans_rows)
            right = beta[b_end][path_nodes[-1].node_type]
            log_p = left + local_score + right - log_z
        if log_p < -20.0:
            continue
        prob = math.exp(min(0.0, log_p))
        proj = _project_nodes_reading_for_span(
            path_nodes, run_start, run_end, splitter, numeral_mode=numeral_mode
        )
        if proj:
            prob_by_reading[proj] += prob

    for node in lattice.nodes:
        if (
            node.start <= run_start
            and node.end >= run_end
            and (node.start < b_start or node.end > b_end)
        ):
            if trans_rows is None:
                log_p = alpha[node.start] + score_list[node.id] + beta[node.end] - log_z
            else:
                left = _fo_prefix_score(node.start, node.node_type, alpha, trans_rows)
                right = beta[node.end][node.node_type]
                log_p = left + score_list[node.id] + right - log_z
            if log_p < -12.0:
                continue
            prob = math.exp(min(0.0, log_p))
            proj = _project_nodes_reading_for_span(
                (node,), run_start, run_end, splitter, numeral_mode=numeral_mode
            )
            if proj:
                prob_by_reading[proj] += prob

    conf = min(1.0, max(0.0, prob_by_reading.get(chosen_reading, 0.0)))
    if top_k_alternatives <= 0:
        return conf, None

    alts = [
        (r, min(1.0, p))
        for r, p in sorted(prob_by_reading.items(), key=lambda kv: (-kv[1], kv[0]))
        if r != chosen_reading and p >= min_alt_prob
    ][:top_k_alternatives]
    return conf, alts


def decoded_path_to_furigana(
    text: str,
    decoded: DecodedPath,
    splitter: FuriganaSplitter,
    *,
    record_id: str = "",
    scores: Sequence[float] | None = None,
    lattice: Lattice | None = None,
    transitions: Sequence[Sequence[float]] | None = None,
    top_k_alternatives: int = 3,
    numeral_mode: NumeralMode = DEFAULT_NUMERAL_MODE,
) -> PredictionRecord:
    """Convert a decoded Lattice-CRF path into structured per-kanji furigana runs."""
    kanji_runs = extract_kanji_runs(text)
    if numeral_mode == "jukujikun_only" and not kanji_runs:
        return PredictionRecord(id=record_id, text=text, runs=[])

    raw_units: list[tuple[int, int, str, str]] = []
    for node in decoded.nodes:
        raw_units.extend(splitter.extract_node_kanji_units(node, numeral_mode=numeral_mode))
    raw_units.sort(key=lambda u: (u[0], u[1]))

    if not raw_units and not kanji_runs:
        return PredictionRecord(id=record_id, text=text, runs=[])

    trans_rows = normalize_transitions(transitions)
    fb_state: tuple[list[float], float, Sequence[Any], Sequence[Any]] | None = None
    if scores is not None and lattice is not None:
        score_list = [float(x) for x in scores]
        if trans_rows is None:
            log_z, alpha, beta = unconstrained_alpha_beta(score_list, lattice)
            fb_state = (score_list, log_z, alpha, beta)
        else:
            log_z, alpha_fo, beta_fo = unconstrained_alpha_beta_fo(score_list, lattice, trans_rows)
            fb_state = (score_list, log_z, alpha_fo, beta_fo)

    span_groups: list[tuple[int, int, list[tuple[int, int, str, str]]]] = []
    if numeral_mode == "jukujikun_only":
        for k_run in kanji_runs:
            matched = [
                u
                for u in raw_units
                if (u[0] < k_run.end and u[1] > k_run.start)
                or (
                    u[1] == k_run.end
                    and u[0] < k_run.start
                    and all(is_arabic_digit(ch) for ch in text[u[0] : k_run.start])
                )
            ]
            matched.sort(key=lambda u: u[0])
            span_start = k_run.start
            if matched and matched[0][0] < k_run.start:
                prefix = text[matched[0][0] : k_run.start]
                if all(is_arabic_digit(ch) for ch in prefix):
                    span_start = matched[0][0]
            span_groups.append((span_start, k_run.end, matched))
    else:
        for u in raw_units:
            if span_groups and u[0] == span_groups[-1][1]:
                g_s, _g_e, g_units = span_groups[-1]
                g_units.append(u)
                span_groups[-1] = (g_s, u[1], g_units)
            elif not span_groups or u[0] >= span_groups[-1][1]:
                span_groups.append((u[0], u[1], [u]))
        for k_run in kanji_runs:
            covered = any(g_s <= k_run.start and g_e >= k_run.end for g_s, g_e, _ in span_groups)
            if not covered:
                overlapped = [u for u in raw_units if u[0] < k_run.end and u[1] > k_run.start]
                span_groups.append((k_run.start, k_run.end, overlapped))
        span_groups.sort(key=lambda g: (g[0], g[1]))

    pred_runs: list[PredictedRun] = []
    for span_start, span_end, matched in span_groups:
        span_surface = text[span_start:span_end]
        units: list[SubSpan] = [(u[2], u[3]) for u in matched]

        joined_surf = "".join(sub for sub, _ in units)
        pure_kanji = all(is_kanji(ch) for ch in span_surface)
        if joined_surf == span_surface and units:
            if pure_kanji and len(span_surface) >= 2:
                full_hira = "".join(rt for _, rt in units)
                curated_full = splitter.lookup_curated(span_surface, full_hira)
                if curated_full is not None:
                    units = list(curated_full)
        else:
            fallback_parts = [
                normalize_baseline_reading(n.reading)
                for n in decoded.nodes
                if n.end > span_start and n.start < span_end and n.reading
            ]
            fallback_hira = "".join(fallback_parts) or "・"
            units = (
                splitter.split_kanji_run(span_surface, fallback_hira)
                if pure_kanji
                else [(span_surface, fallback_hira)]
            )

        chosen_reading = "".join(rt for _, rt in units)
        if fb_state is not None and lattice is not None:
            score_list, log_z, alpha, beta = fb_state
            conf, alts = _compute_span_confidence_and_alts(
                span_start,
                span_end,
                chosen_reading,
                decoded.nodes,
                lattice,
                score_list,
                log_z,
                alpha,
                beta,
                splitter,
                trans_rows=trans_rows,
                top_k_alternatives=top_k_alternatives,
                numeral_mode=numeral_mode,
            )
        else:
            conf = decoded.confidence
            alts = None

        pred_runs.append(
            PredictedRun(
                start=span_start,
                end=span_end,
                surface=span_surface,
                units=units,
                confidence=conf,
                alternatives=alts,
            )
        )

    return PredictionRecord(id=record_id, text=text, runs=pred_runs)
