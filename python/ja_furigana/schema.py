"""Data structures for structured per-kanji Japanese furigana predictions."""

from __future__ import annotations

import html
from dataclasses import dataclass, field

SubSpan = tuple[str, str]


@dataclass
class PredictedRun:
    """One annotated kanji/numeral run with structured per-kanji furigana and confidence."""

    start: int
    end: int
    surface: str
    units: list[SubSpan]
    confidence: float | None = None
    alternatives: list[tuple[str, float]] | None = None

    @property
    def reading(self) -> str:
        return "".join(rt for _, rt in self.units)


@dataclass
class PredictionRecord:
    """Structured furigana output for a Japanese sentence or document."""

    text: str
    runs: list[PredictedRun] = field(default_factory=list)
    id: str = ""
    alignment_error: str | None = None

    def format_bracketed(self) -> str:
        """Format runs as canonical bracketed furigana (e.g. `東京都庁=とう.きょう.と.ちょう`)."""
        parts: list[str] = []
        for run in self.runs:
            if len(run.units) == 1:
                parts.append(f"{run.units[0][0]}={run.units[0][1]}")
            else:
                lhs = "".join(f"[{sub}]" if len(sub) > 1 else sub for sub, _ in run.units)
                rhs = ".".join(rt for _, rt in run.units)
                parts.append(f"{lhs}={rhs}")
        return " ".join(parts)

    def format_html_ruby(self, *, low_conf_threshold: float = 0.70) -> str:
        """Render the full text with HTML `<ruby>` tags and hover confidence tooltips."""
        parts: list[str] = []
        cursor = 0
        for run in self.runs:
            if run.start > cursor:
                parts.append(html.escape(self.text[cursor : run.start]))
            conf = 1.0 if run.confidence is None else run.confidence
            alt_str = ""
            if run.alternatives:
                alt_items = ", ".join(f"{r} ({p * 100:.1f}%)" for r, p in run.alternatives)
                alt_str = f" | alt: {alt_items}"
            title = f"p={conf * 100:.1f}%{alt_str}"
            cls = ' class="ja-furigana-low"' if conf < low_conf_threshold else ""
            inner = "".join(
                f"{html.escape(sub)}<rt>{html.escape(rt)}</rt>" for sub, rt in run.units
            )
            parts.append(f'<ruby{cls} title="{html.escape(title, quote=True)}">{inner}</ruby>')
            cursor = run.end
        if cursor < len(self.text):
            parts.append(html.escape(self.text[cursor:]))
        return "".join(parts)
