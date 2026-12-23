"""Character classification, kanji-run extraction, kana normalization, and edit distance."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

try:
    from rapidfuzz.distance import Levenshtein as _RapidFuzzLevenshtein
except ImportError:  # pragma: no cover
    _RapidFuzzLevenshtein = None

# Special ideographic characters treated as kanji under F-4.
_EXTRA_KANJI_CHARS = frozenset({"々", "〇", "〆"})

# Genuine loanword readings of kanji where chōonpu (ー) is standard even in hiragana.
_LOANWORD_CHOONPU_READINGS = frozenset(
    {
        "ぺーじ",
        "こーひー",
        "めーとる",
        "らーめん",
        "びーる",
        "きろめーとる",
        "せんちめーとる",
        "みりめーとる",
        "まいる",
        "いんち",
        "ぽんど",
        "どる",
        "ゆーろ",
        "わっと",
    }
)

# Vowel mapping for normalizing pronunciation-style chōonpu into standard hiragana spelling.
_HIRA_TO_LONG_VOWEL: dict[str, str] = {}
for _chars, _vowel in (
    ("あかさたなはまやらわがざだばぱぁゃ", "あ"),
    ("いきしちにひみりぎじぢびぴぃ", "い"),
    ("うくすつぬふむゆるぐずづぶぷぅゅゔ", "う"),
    ("えけせてねへめれげぜでべぺぇ", "い"),
    ("おこそとのほもよろをごぞどぼぽぉょ", "う"),
):
    for _ch in _chars:
        _HIRA_TO_LONG_VOWEL[_ch] = _vowel

# Exact katakana vowel table used by jvs_nonpara_kana (Koriyama 2026) and JKYB-Parakeet.
_KATA_VOWELS: dict[str, str] = {}
for _chars, _vowel in (
    ("アカサタナハマヤラワガザダバパァャヮ", "ア"),
    ("イキシチニヒミリギジヂビピィ", "イ"),
    ("ウクスツヌフムユルグズヅブプゥュヴ", "ウ"),
    ("エケセテネヘメレゲゼデベペェ", "エ"),
    ("オコソトノホモヨロヲゴゾドボポォョ", "オ"),
):
    for _ch in _chars:
        _KATA_VOWELS[_ch] = _vowel

_JVS_VOWEL_MAP: dict[str, str | None] = {**_KATA_VOWELS, "ン": "ン", "ッ": None, "ー": None}

_JKYB_SUBSTITUTIONS = {
    "ヂ": "ジ",
    "ヅ": "ズ",
    "ヲ": "オ",
    "ヰ": "イ",
    "ヱ": "エ",
}


@dataclass(frozen=True)
class KanjiRun:
    """A maximal contiguous run of kanji characters in input text."""

    start: int
    end: int
    surface: str


def is_kanji(ch: str) -> bool:
    """Return True if *ch* is a kanji character under F-4.

    Includes CJK Unified Ideographs (Basic and Extensions A-I),
    CJK Compatibility Ideographs (and Supplement), plus 々, 〇, and 〆.
    Excludes ヶ, ヵ, kana, kana iteration marks, Arabic numerals, and symbols.
    """
    if len(ch) != 1:
        return False
    if ch in _EXTRA_KANJI_CHARS:
        return True
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF  # CJK Unified Ideographs
        or 0x3400 <= cp <= 0x4DBF  # CJK Unified Ideographs Extension A
        or 0xF900 <= cp <= 0xFAFF  # CJK Compatibility Ideographs
        or 0x20000 <= cp <= 0x2A6DF  # Extension B
        or 0x2A700 <= cp <= 0x2B73F  # Extension C
        or 0x2B740 <= cp <= 0x2B81F  # Extension D
        or 0x2B820 <= cp <= 0x2CEAF  # Extension E
        or 0x2CEB0 <= cp <= 0x2EBEF  # Extension F
        or 0x2F800 <= cp <= 0x2FA1F  # CJK Compatibility Ideographs Supplement
        or 0x30000 <= cp <= 0x3134F  # Extension G
        or 0x31350 <= cp <= 0x323AF  # Extension H / I
    )


def is_arabic_digit(ch: str) -> bool:
    """Return True if *ch* is an ASCII or fullwidth Arabic digit."""
    if len(ch) != 1:
        return False
    cp = ord(ch)
    return (0x0030 <= cp <= 0x0039) or (0xFF10 <= cp <= 0xFF19)


def is_hiragana_char(ch: str) -> bool:
    """Return True if *ch* is a standard hiragana character (ぁ-ゔ)."""
    if len(ch) != 1:
        return False
    cp = ord(ch)
    return 0x3041 <= cp <= 0x3094


def is_katakana_char(ch: str) -> bool:
    """Return True if *ch* is a standard katakana character (ァ-ヶ)."""
    if len(ch) != 1:
        return False
    cp = ord(ch)
    return 0x30A1 <= cp <= 0x30F6


def is_kana_char(ch: str) -> bool:
    """Return True if *ch* is a hiragana or katakana character."""
    return is_hiragana_char(ch) or is_katakana_char(ch)


def is_valid_reading(reading: str) -> bool:
    """Return True if *reading* is a valid furigana reading under F-1.

    Readings must be non-empty hiragana; chōonpu (ー) is permitted only in
    non-leading position (for loanword kanji readings like ぺーじ / こーひー).
    """
    if not reading or reading[0] == "ー":
        return False
    return all(is_hiragana_char(ch) or ch == "ー" for ch in reading)


def kata_to_hira(text: str) -> str:
    """Convert standard katakana (ァ-ヴ) to hiragana (ぁ-ゔ), leaving other chars intact."""
    out: list[str] = []
    for ch in text:
        cp = ord(ch)
        if 0x30A1 <= cp <= 0x30F4:
            out.append(chr(cp - 0x60))
        else:
            out.append(ch)
    return "".join(out)


def hira_to_kata(text: str) -> str:
    """Convert standard hiragana (ぁ-ゔ) to katakana (ァ-ヴ), leaving other chars intact."""
    out: list[str] = []
    for ch in text:
        cp = ord(ch)
        if 0x3041 <= cp <= 0x3094:
            out.append(chr(cp + 0x60))
        else:
            out.append(ch)
    return "".join(out)


def normalize_baseline_reading(reading: str, *, expand_choonpu: bool = True) -> str:
    """Normalize a dictionary/analyzer reading to standard hiragana spelling (F-1).

    Converts katakana to hiragana and optionally expands pronunciation-style
    chōonpu (e.g. トウキョー -> とうきょう, ホントー -> ほんとう) while
    preserving known loanword readings (e.g. ぺーじ, こーひー).
    """
    hira = kata_to_hira(reading.strip())
    if not expand_choonpu or "ー" not in hira or hira in _LOANWORD_CHOONPU_READINGS:
        return hira

    out: list[str] = []
    for ch in hira:
        if ch == "ー" and out:
            vowel = _HIRA_TO_LONG_VOWEL.get(out[-1])
            out.append(vowel if vowel is not None else ch)
        else:
            out.append(ch)
    return "".join(out)


def normalize_jvs_kana(text: str) -> str:
    """Normalize katakana reading following Koriyama (2026) `jvs_nonpara_kana` (Section 4.1).

    Converts hiragana to katakana, strips punctuation/symbols/whitespace, and expands `ー`
    to the preceding katakana vowel (ア/イ/ウ/エ/オ/ン).
    """
    kata = hira_to_kata(unicodedata.normalize("NFKC", text.strip()))
    result: list[str] = []
    prev_vowel: str | None = None
    for ch in kata:
        if _is_unicode_separator(ch):
            continue
        if ch == "ー":
            result.append(prev_vowel or ch)
            continue
        result.append(ch)
        prev_vowel = _JVS_VOWEL_MAP.get(ch)
    return "".join(result)


def _is_unicode_separator(ch: str) -> bool:
    return unicodedata.category(ch)[0] in {"P", "S", "Z"} or ch.isspace()


def normalize_jkyb_kana(
    text: str,
    *,
    preserve_tags: bool = False,
    prev_char: str = "ア",
) -> str:
    """Normalize reading following JKYB-Parakeet (`jkyb_eval.normalization.canonicalize_yomi`).

    Applies NFKC, strips punctuation/symbols/whitespace, converts hiragana to katakana,
    folds ヂ/ヅ/ヲ/ヰ/ヱ -> ジ/ズ/オ/イ/エ, expands ー to preceding vowel, and folds
    o-row+ウ -> オ and e-row+イ -> エ.

    Passing *prev_char* (the last canonical katakana character emitted before *text*) makes
    piecewise canonicalization exact across segmentation boundaries:
        normalize_jkyb_kana(a) + normalize_jkyb_kana(b, prev_char=last_of_a)
        == normalize_jkyb_kana(a + b).
    """
    result: list[str] = []
    previous = prev_char
    for raw_ch in unicodedata.normalize("NFKC", text):
        if preserve_tags and raw_ch in {"<", ">"}:
            result.append(raw_ch)
            continue
        if _is_unicode_separator(raw_ch):
            continue

        ch = hira_to_kata(raw_ch)
        ch = _JKYB_SUBSTITUTIONS.get(ch, ch)

        if ch == "ー":
            expanded = _KATA_VOWELS.get(previous, previous)
            result.append(expanded)
            previous = expanded
            continue

        prev_vowel = _KATA_VOWELS.get(previous)
        if ch == "イ" and prev_vowel == "エ":
            result.append("エ")
            previous = "エ"
            continue
        if ch == "ウ" and prev_vowel == "オ":
            result.append("オ")
            previous = "オ"
            continue

        result.append(ch)
        previous = ch
    return "".join(result)


def edit_distance(a: str, b: str) -> int:
    """Compute Levenshtein edit distance between two strings."""
    if _RapidFuzzLevenshtein is not None:
        return int(_RapidFuzzLevenshtein.distance(a, b))
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        curr = [i]
        for j, ch_b in enumerate(b, start=1):
            curr.append(
                min(
                    curr[-1] + 1,
                    prev[j] + 1,
                    prev[j - 1] + (ch_a != ch_b),
                )
            )
        prev = curr
    return prev[-1]


def extract_kanji_runs(text: str) -> list[KanjiRun]:
    """Return all maximal contiguous kanji runs in *text* in left-to-right order."""
    runs: list[KanjiRun] = []
    n = len(text)
    i = 0
    while i < n:
        if is_kanji(text[i]):
            start = i
            while i < n and is_kanji(text[i]):
                i += 1
            runs.append(KanjiRun(start=start, end=i, surface=text[start:i]))
        else:
            i += 1
    return runs


def leading_digit_start(text: str, kanji_start: int) -> int:
    """Return the earliest index of contiguous Arabic digits immediately before *kanji_start*."""
    i = kanji_start
    while i > 0 and is_arabic_digit(text[i - 1]):
        i -= 1
    return i


def _kana_matches(reading_hira_ch: str, surface_ch: str) -> bool:
    return (
        reading_hira_ch == surface_ch
        or hira_to_kata(reading_hira_ch) == surface_ch
        or (reading_hira_ch in {"か", "が"} and surface_ch in {"ヶ", "ヵ", "ケ"})
    )


def strip_okurigana(surface: str, reading_hira: str) -> list[tuple[str, str | None]]:
    """Split a morpheme *(surface, reading_hira)* into kanji spans and unannotated kana spans.

    Uses our exact F-4 `is_kanji` definition (including 々, 〇, 〆) and strips leading,
    trailing, and embedded okurigana/kana (including ヶ/ヵ). Digit+kanji tokens such as
    `1日` / `2人` stay fused with their reading.
    """
    if not surface:
        return []
    if not reading_hira or not any(is_kanji(ch) for ch in surface):
        return [(surface, None)]
    if all(is_kanji(ch) or is_arabic_digit(ch) for ch in surface):
        return [(surface, reading_hira)]

    # Strip matching prefix kana (e.g. お話し -> お + 話し)
    prefix_end = 0
    r_start = 0
    while (
        prefix_end < len(surface)
        and not is_kanji(surface[prefix_end])
        and not is_arabic_digit(surface[prefix_end])
    ):
        ch = surface[prefix_end]
        if is_kana_char(ch):
            if r_start < len(reading_hira) and _kana_matches(reading_hira[r_start], ch):
                r_start += 1
            else:
                return [(surface, reading_hira)]
        prefix_end += 1

    # Strip matching suffix kana (e.g. 明るい -> 明 + るい, 短かっ -> 短 + かっ)
    suffix_start = len(surface)
    r_end = len(reading_hira)
    while (
        suffix_start > prefix_end
        and not is_kanji(surface[suffix_start - 1])
        and not is_arabic_digit(surface[suffix_start - 1])
    ):
        ch = surface[suffix_start - 1]
        if is_kana_char(ch):
            if r_end > r_start and _kana_matches(reading_hira[r_end - 1], ch):
                r_end -= 1
            else:
                break
        suffix_start -= 1

    result: list[tuple[str, str | None]] = []
    if prefix_end > 0:
        result.append((surface[:prefix_end], None))

    core_surface = surface[prefix_end:suffix_start]
    core_reading = reading_hira[r_start:r_end]

    if not core_surface:
        pass
    elif all(is_kanji(ch) or is_arabic_digit(ch) for ch in core_surface):
        result.append((core_surface, core_reading or None))
    else:
        # Handle embedded kana inside a compound morpheme (e.g. 駆け抜け, 青木ヶ原, ヶ月).
        result.extend(_split_embedded_kana(core_surface, core_reading))

    if suffix_start < len(surface):
        result.append((surface[suffix_start:], None))

    return result


def _split_embedded_kana(surface: str, reading: str) -> list[tuple[str, str | None]]:
    """Split a core surface containing embedded kana (e.g. 青木ヶ原, 駆け抜) into chunks."""
    out: list[tuple[str, str | None]] = []
    i = 0
    j = 0
    n = len(surface)
    m = len(reading)

    while i < n:
        if not is_kanji(surface[i]) and not is_arabic_digit(surface[i]):
            start_i = i
            while i < n and not is_kanji(surface[i]) and not is_arabic_digit(surface[i]):
                if is_kana_char(surface[i]):
                    if j < m and _kana_matches(reading[j], surface[i]):
                        j += 1
                    else:
                        out.append((surface[start_i:], reading[j:] or None))
                        return out
                i += 1
            out.append((surface[start_i:i], None))
            continue

        start_i = i
        start_j = j
        while i < n and (is_kanji(surface[i]) or is_arabic_digit(surface[i])):
            i += 1

        if i >= n:
            out.append((surface[start_i:i], reading[start_j:] or None))
            break

        # Find the next matching kana anchor in reading (at least 1 mora per kanji).
        anchor = surface[i]
        if is_kana_char(anchor):
            min_j = min(m, start_j + (i - start_i))
            j = min_j
            while j < m and not _kana_matches(reading[j], anchor):
                j += 1
            if j >= m:
                out.append((surface[start_i:], reading[start_j:] or None))
                return out
            out.append((surface[start_i:i], reading[start_j:j] or None))
        else:
            out.append((surface[start_i:], reading[start_j:] or None))
            return out

    return out
