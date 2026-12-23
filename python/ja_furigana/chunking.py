"""Context-preserving sentence-boundary chunking & document consistency for long texts."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ja_furigana.schema import PredictedRun, PredictionRecord, SubSpan
from ja_furigana.text import is_arabic_digit, is_kanji

_SENT_ENDS = frozenset({"。", "！", "？", "!", "?", "\n"})
_CLOSING_QUOTES = frozenset({"」", "』", "）", ")", "】", "》", '"', "'"})
_CLAUSE_BREAKS = frozenset({"、", "，", ",", " ", "　", "・", "；", ";"})


@dataclass(frozen=True)
class TextChunk:
    window_start: int
    window_end: int
    keep_start: int
    keep_end: int
    text: str


def _split_sentence_spans(text: str) -> list[tuple[int, int]]:
    n = len(text)
    if n == 0:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    i = 0
    while i < n:
        ch = text[i]
        if ch in _SENT_ENDS:
            end = i + 1
            if ch == "\n":
                while end < n and text[end] == "\n":
                    end += 1
            else:
                while end < n and text[end] in _CLOSING_QUOTES:
                    end += 1
            spans.append((start, end))
            start = end
            i = end
        else:
            i += 1
    if start < n:
        spans.append((start, n))
    return spans


def _subsplit_long_span(text: str, start: int, end: int, max_len: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    cur = start
    while end - cur > max_len:
        limit = cur + max_len
        split_at = -1
        min_pos = cur + max(1, max_len // 2)
        for pos in range(limit - 1, min_pos - 1, -1):
            if text[pos] in _CLAUSE_BREAKS:
                split_at = pos + 1
                break
        if split_at == -1:
            split_at = limit
            while split_at > min_pos and (
                (is_kanji(text[split_at - 1]) and is_kanji(text[split_at]))
                or (is_arabic_digit(text[split_at - 1]) and is_arabic_digit(text[split_at]))
                or (is_arabic_digit(text[split_at - 1]) and is_kanji(text[split_at]))
            ):
                split_at -= 1
            if split_at <= cur:
                split_at = limit
        out.append((cur, split_at))
        cur = split_at
    if cur < end:
        out.append((cur, end))
    return out


def chunk_text_for_inference(
    text: str,
    *,
    max_chars: int = 480,
    context_chars: int = 120,
) -> list[TextChunk]:
    """Partition *text* into overlapping context windows of length <= `max_chars`."""
    if max_chars < 16:
        raise ValueError("max_chars must be >= 16")
    effective_ctx = min(max(0, context_chars), max_chars // 2)
    n = len(text)
    if n == 0:
        return []
    if n <= max_chars:
        return [TextChunk(0, n, 0, n, text)]

    max_payload = max(16, max_chars - effective_ctx)
    raw_spans = _split_sentence_spans(text)
    spans: list[tuple[int, int]] = []
    for s, e in raw_spans:
        if e - s > max_payload:
            spans.extend(_subsplit_long_span(text, s, e, max_payload))
        else:
            spans.append((s, e))

    chunks: list[TextChunk] = []
    idx = 0
    num_spans = len(spans)
    while idx < num_spans:
        keep_start = spans[idx][0]
        window_start = keep_start
        if effective_ctx > 0 and idx > 0:
            back = idx - 1
            while back >= 0 and (keep_start - spans[back][0]) <= effective_ctx:
                window_start = spans[back][0]
                back -= 1
        keep_end = spans[idx][1]
        idx += 1
        while idx < num_spans and (spans[idx][1] - window_start) <= max_chars:
            keep_end = spans[idx][1]
            idx += 1
        chunks.append(
            TextChunk(
                window_start=window_start,
                window_end=keep_end,
                keep_start=keep_start,
                keep_end=keep_end,
                text=text[window_start:keep_end],
            )
        )
    return chunks


def merge_chunk_predictions(
    full_text: str,
    chunks: list[TextChunk],
    chunk_records: list[PredictionRecord],
    *,
    record_id: str = "",
) -> PredictionRecord:
    if len(chunks) != len(chunk_records):
        raise ValueError("chunks and chunk_records length mismatch")
    merged_runs: list[PredictedRun] = []
    for chunk, rec in zip(chunks, chunk_records, strict=True):
        if rec.alignment_error is not None:
            return PredictionRecord(
                id=record_id, text=full_text, alignment_error=rec.alignment_error
            )
        rel_keep_start = chunk.keep_start - chunk.window_start
        rel_keep_end = chunk.keep_end - chunk.window_start
        for run in rec.runs:
            if run.start >= rel_keep_start and run.end <= rel_keep_end:
                alts = list(run.alternatives) if run.alternatives is not None else None
                merged_runs.append(
                    PredictedRun(
                        start=chunk.window_start + run.start,
                        end=chunk.window_start + run.end,
                        surface=run.surface,
                        units=list(run.units),
                        confidence=run.confidence,
                        alternatives=alts,
                    )
                )
    return PredictionRecord(id=record_id, text=full_text, runs=merged_runs)


def _is_hiragana_gloss(text: str) -> bool:
    if not text:
        return False
    return all((0x3041 <= ord(ch) <= 0x3096) or ch == "ー" for ch in text)


def extract_parenthetical_glosses(full_text: str) -> dict[str, str]:
    n = len(full_text)
    found: dict[str, set[str]] = defaultdict(set)
    i = 0
    while i < n:
        ch = full_text[i]
        if ch in {"（", "("} and i > 0 and is_kanji(full_text[i - 1]):
            close_ch = "）" if ch == "（" else ")"
            close_idx = full_text.find(close_ch, i + 1, min(n, i + 26))
            if close_idx != -1:
                gloss = full_text[i + 1 : close_idx]
                if _is_hiragana_gloss(gloss):
                    k_start = i - 1
                    while k_start > 0 and is_kanji(full_text[k_start - 1]):
                        k_start -= 1
                    surf = full_text[k_start:i]
                    if 1 <= len(surf) <= 8 and len(surf) <= len(gloss) <= 4 * len(surf):
                        found[surf].add(gloss)
                    i = close_idx + 1
                    continue
        i += 1
    return {surf: next(iter(gs)) for surf, gs in found.items() if len(gs) == 1}


def _re_split_units(surface: str, reading: str, splitter: Any | None) -> list[SubSpan]:
    if splitter is not None and hasattr(splitter, "split_kanji_run"):
        return list(splitter.split_kanji_run(surface, reading))
    return [(surface, reading)]


def apply_document_consistency(
    record: PredictionRecord,
    *,
    splitter: Any | None = None,
    anchor_conf_threshold: float = 0.92,
    uncertain_conf_threshold: float = 0.72,
    min_alt_prob: float = 0.20,
) -> PredictionRecord:
    if record.alignment_error is not None or not record.runs:
        return record

    full_text = record.text
    explicit_gloss = extract_parenthetical_glosses(full_text)
    seen_anchors: dict[str, set[str]] = defaultdict(set)
    updated_runs: list[PredictedRun] = []
    changed = False

    for run in record.runs:
        surf = run.surface
        conf = float(run.confidence) if run.confidence is not None else 1.0
        alts = list(run.alternatives) if run.alternatives is not None else []
        alt_map = dict(alts)
        promoted_r: str | None = None
        new_conf = conf

        gloss = explicit_gloss.get(surf)
        if gloss is not None and gloss != run.reading:
            direct_follow = full_text.startswith(f"（{gloss}）", run.end) or full_text.startswith(
                f"({gloss})", run.end
            )
            if direct_follow:
                promoted_r = gloss
                new_conf = 0.99
            else:
                max_override_conf = 0.995 if len(surf) >= 2 else 0.85
                min_gloss_alt = 0.005 if len(surf) >= 2 else 0.05
                if conf < max_override_conf and alt_map.get(gloss, 0.0) >= min_gloss_alt:
                    promoted_r = gloss
                    p_alt = alt_map[gloss]
                    new_conf = min(0.95, (p_alt * 0.98) / (p_alt * 0.98 + conf * 0.02))

        if (
            promoted_r is None
            and len(surf) >= 2
            and all(is_kanji(ch) for ch in surf)
            and conf < uncertain_conf_threshold
        ):
            prior_set = seen_anchors.get(surf)
            if prior_set and len(prior_set) == 1:
                best_r = next(iter(prior_set))
                if best_r != run.reading:
                    p_alt = alt_map.get(best_r, 0.0)
                    if p_alt >= min_alt_prob:
                        promoted_r = best_r
                        new_conf = min(0.90, (p_alt * 0.90) / (p_alt * 0.90 + conf * 0.10))

        if promoted_r is not None:
            changed = True
            new_alts = [(r, p) for r, p in alts if r != promoted_r]
            new_alts.append((run.reading, conf))
            new_alts.sort(key=lambda kv: -kv[1])
            final_run = PredictedRun(
                start=run.start,
                end=run.end,
                surface=surf,
                units=_re_split_units(surf, promoted_r, splitter),
                confidence=new_conf,
                alternatives=new_alts[: len(alts)] if alts else new_alts[:3],
            )
        else:
            final_run = run

        updated_runs.append(final_run)
        if (
            len(surf) >= 2
            and all(is_kanji(ch) for ch in surf)
            and final_run.confidence is not None
            and final_run.confidence >= anchor_conf_threshold
        ):
            seen_anchors[surf].add(final_run.reading)

    if not changed:
        return record
    return PredictionRecord(id=record.id, text=full_text, runs=updated_runs)


def annotate_long_text(
    text: str,
    annotate_window: Callable[[str], PredictionRecord],
    *,
    max_chars: int = 480,
    context_chars: int = 120,
    record_id: str = "",
    document_consistency: bool = True,
    splitter: Any | None = None,
) -> PredictionRecord:
    chunks = chunk_text_for_inference(text, max_chars=max_chars, context_chars=context_chars)
    if not chunks:
        return PredictionRecord(id=record_id, text=text, runs=[])
    if len(chunks) == 1:
        rec = annotate_window(text)
        rec = PredictionRecord(
            id=record_id or rec.id,
            text=rec.text,
            runs=rec.runs,
            alignment_error=rec.alignment_error,
        )
    else:
        chunk_records = [annotate_window(chunk.text) for chunk in chunks]
        rec = merge_chunk_predictions(text, chunks, chunk_records, record_id=record_id)
    if document_consistency:
        rec = apply_document_consistency(rec, splitter=splitter)
    return rec
