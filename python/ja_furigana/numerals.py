"""Deterministic Japanese semiotic numeral & counter reading generator for word-lattice DAGs.

Inspired by Google Mecari (Mazovetskiy & Kudo, JLR 2024) and NHK STRL (Kurihara & Sano,
Interspeech 2024): injects Arabic numeral and numeral+counter candidate nodes directly into
the unified lattice DAG so the neural Lattice-CRF scorer disambiguates dates, counters, and
phonological assimilations (sokuon/rendaku) jointly with surrounding context.
"""

from __future__ import annotations

from ja_furigana.text import is_arabic_digit

_DIGIT_KANA: dict[int, tuple[str, ...]] = {
    0: ("ゼロ", "レイ"),
    1: ("イチ",),
    2: ("ニ",),
    3: ("サン",),
    4: ("ヨン", "シ"),
    5: ("ゴ",),
    6: ("ロク",),
    7: ("ナナ", "シチ"),
    8: ("ハチ",),
    9: ("キュウ", "ク"),
}

_HUNDREDS: dict[int, str] = {
    1: "ヒャク",
    2: "ニヒャク",
    3: "サンビャク",
    4: "ヨンヒャク",
    5: "ゴヒャク",
    6: "ロッピャク",
    7: "ナナヒャク",
    8: "ハッピャク",
    9: "キュウヒャク",
}

_THOUSANDS: dict[int, str] = {
    1: "セン",
    2: "ニセン",
    3: "サンゼン",
    4: "ヨンセン",
    5: "ゴセン",
    6: "ロクセン",
    7: "ナナセン",
    8: "ハッセン",
    9: "キュウセン",
}

# Unsplittable Option B jukujikun dates & counters (plus regular alternatives).
_SPECIAL_DAY: dict[int, tuple[str, ...]] = {
    1: ("ツイタチ", "イチニチ"),
    2: ("フツカ", "ニニチ"),
    3: ("ミッカ", "サンニチ"),
    4: ("ヨッカ", "ヨンニチ"),
    5: ("イツカ", "ゴニチ"),
    6: ("ムイカ", "ロクニチ"),
    7: ("ナノカ", "シチニチ", "ナナニチ"),
    8: ("ヨウカ", "ハチニチ"),
    9: ("ココノカ", "キュウニチ"),
    10: ("トオカ", "ジュウニチ"),
    14: ("ジュウヨッカ", "ジュウヨンニチ"),
    20: ("ハツカ", "ニジュウニチ"),
    24: ("ニジュウヨッカ", "ニジュウヨンニチ"),
}

_SPECIAL_PERSON: dict[int, tuple[str, ...]] = {
    1: ("ヒトリ", "イチニン"),
    2: ("フタリ", "ニニン"),
    4: ("ヨニン", "ヨンニン"),
    7: ("シチニン", "ナナニン"),
}

_SPECIAL_TSU: dict[int, str] = {
    1: "ヒトツ",
    2: "フタツ",
    3: "ミッツ",
    4: "ヨッツ",
    5: "イツツ",
    6: "ムッツ",
    7: "ナナツ",
    8: "ヤッツ",
    9: "ココノツ",
}

# Counter specification: surface -> (base_reading, overrides_by_last_digit, tens_override)
# Overrides map the trailing digit (1..9) or 0 (for multiples of 10 like 10, 20) to
# (num_stem_override_or_None, counter_reading_override).
_COUNTER_BASE: dict[str, tuple[str, str]] = {
    # (default_counter_reading, assimilation_class)
    # assimilation_class in {"plain", "k", "s", "t", "h", "p_only", "month", "year", "hour"}
    "月": ("ガツ", "month"),
    "年": ("ネン", "year"),
    "時": ("ジ", "hour"),
    "時間": ("ジカン", "hour"),
    "分": ("フン", "h"),
    "分間": ("フンカン", "h"),
    "秒": ("ビョウ", "plain"),
    "秒間": ("ビョウカン", "plain"),
    "週間": ("シュウカン", "s"),
    "週": ("シュウ", "s"),
    "回": ("カイ", "k"),
    "階": ("カイ", "k_voiced3"),
    "個": ("コ", "k"),
    "件": ("ケン", "k"),
    "軒": ("ケン", "k_voiced3"),
    "本": ("ホン", "h"),
    "匹": ("ヒキ", "h"),
    "杯": ("ハイ", "h"),
    "泊": ("ハク", "h"),
    "発": ("ハツ", "h"),
    "票": ("ヒョウ", "h"),
    "俵": ("ヒョウ", "h"),
    "百": ("ヒャク", "h"),
    "羽": ("ワ", "h_wa"),
    "石": ("コク", "k"),
    "丁": ("チョウ", "t"),
    "挺": ("チョウ", "t"),
    "歳": ("サイ", "s"),
    "才": ("サイ", "s"),
    "冊": ("サツ", "s"),
    "足": ("ソク", "s_voiced3"),
    "頭": ("トウ", "t"),
    "棟": ("トウ", "t"),
    "隻": ("セキ", "s"),
    "艘": ("ソウ", "s"),
    "通": ("ツウ", "t"),
    "点": ("テン", "t"),
    "着": ("チャク", "t"),
    "丁目": ("チョウメ", "t"),
    "ヶ月": ("カゲツ", "k"),
    "か月": ("カゲツ", "k"),
    "カ月": ("カゲツ", "k"),
    "ヵ月": ("カゲツ", "k"),
    "円": ("エン", "yen"),
    "枚": ("マイ", "plain"),
    "台": ("ダイ", "plain"),
    "名": ("メイ", "plain"),
    "番": ("バン", "plain"),
    "番目": ("バンメ", "plain"),
    "位": ("イ", "plain"),
    "割": ("ワリ", "plain"),
    "度": ("ド", "plain"),
    "倍": ("バイ", "plain"),
    "社": ("シャ", "plain"),
    "曲": ("キョク", "plain"),
    "話": ("ワ", "plain"),
    "巻": ("カン", "k"),
    "章": ("ショウ", "plain"),
    "条": ("ジョウ", "plain"),
    "号": ("ゴウ", "plain"),
    "人": ("ニン", "person"),
    "日": ("ニチ", "day"),
    "日間": ("ニチカン", "day_span"),
    "つ": ("ツ", "tsu"),
    "％": ("パーセント", "k"),
    "%": ("パーセント", "k"),
    "パーセント": ("パーセント", "k"),
    "万": ("マン", "plain"),
    "億": ("オク", "plain"),
    "千": ("セン", "plain"),
    "世紀": ("セイキ", "s"),
    "キロ": ("キロ", "k"),
    "メートル": ("メートル", "plain"),
    "センチ": ("センチ", "s"),
    "ミリ": ("ミリ", "plain"),
}

_COUNTER_MAX_LEN = max(len(k) for k in _COUNTER_BASE)

# Voicing helpers for counters (3本=サンボン, 3階=サンガイ, 3足=サンゾク, 1本=イッポン).
_HANDAKUTEN = {"ハ": "パ", "ヒ": "ピ", "フ": "プ", "ヘ": "ペ", "ホ": "ポ"}
_DAKUTEN = {
    "カ": "ガ",
    "キ": "ギ",
    "ク": "グ",
    "ケ": "ゲ",
    "コ": "ゴ",
    "サ": "ザ",
    "シ": "ジ",
    "ス": "ズ",
    "セ": "ゼ",
    "ソ": "ゾ",
    "ハ": "バ",
    "ヒ": "ビ",
    "フ": "ブ",
    "ヘ": "ベ",
    "ホ": "ボ",
}


def _to_ascii_digit(ch: str) -> str:
    cp = ord(ch)
    if 0xFF10 <= cp <= 0xFF19:
        return chr(cp - 0xFF10 + 0x0030)
    return ch


def _int_below_10000(n: int) -> str:
    """Canonical Japanese katakana reading for `1 <= n <= 9999`."""
    parts: list[str] = []
    th, rem = divmod(n, 1000)
    if th:
        parts.append(_THOUSANDS[th])
    hu, rem = divmod(rem, 100)
    if hu:
        parts.append(_HUNDREDS[hu])
    te, on = divmod(rem, 10)
    if te:
        parts.append("ジュウ" if te == 1 else _DIGIT_KANA[te][0] + "ジュウ")
    if on:
        parts.append(_DIGIT_KANA[on][0])
    return "".join(parts)


def int_to_kana(n: int) -> tuple[str, ...]:
    """Return standard katakana reading(s) for a non-negative integer `0 <= n < 10^12`."""
    if n == 0:
        return _DIGIT_KANA[0]
    if n < 10:
        return _DIGIT_KANA[n]
    if n >= 10**12:
        return ()

    parts: list[str] = []
    oku, rem = divmod(n, 100_000_000)
    if oku:
        parts.append(_int_below_10000(oku) + "オク")
    man, rem = divmod(rem, 10_000)
    if man:
        parts.append(_int_below_10000(man) + "マン")
    if rem:
        parts.append(_int_below_10000(rem))
    return ("".join(parts),)


def _split_num_prefix_and_tail(n: int) -> tuple[str, int]:
    """Split `n > 0` into `(prefix_kana_before_last_unit, last_unit)` for counter sandhi.

    Returns `last_unit == 10` for multiples of 10 (10, 20, 30, ...), `100` for multiples
    of 100, `1000` for multiples of 1000, or `1..9` for the trailing ones digit.
    """
    ones = n % 10
    if ones != 0:
        prefix = _int_below_10000(n - ones) if n < 10_000 else int_to_kana(n - ones)[0]
        return prefix, ones
    if n % 100 != 0:
        tens = (n % 100) // 10
        higher = n - (n % 100)
        high_s = int_to_kana(higher)[0] if higher > 0 else ""
        t_pref = "" if tens == 1 else _DIGIT_KANA[tens][0]
        return high_s + t_pref, 10
    if n % 1000 != 0:
        return int_to_kana(n)[0], 100
    return int_to_kana(n)[0], 1000


def _counter_readings(n: int, counter: str, base_r: str, cls: str) -> list[str]:
    """Generate candidate katakana readings for `n + counter` with Japanese sandhi rules."""
    if n <= 0 or n >= 10**9:
        if n == 0:
            return [f"ゼロ{base_r}", f"レイ{base_r}"]
        return []

    out: list[str] = []

    def _push(r: str) -> None:
        if r and r not in out:
            out.append(r)

    # Special irregular counters first.
    if cls == "day":
        if n in _SPECIAL_DAY:
            for r in _SPECIAL_DAY[n]:
                _push(r)
        if n == 4:
            _push("ヨッカ")
        elif n % 10 == 4 and n > 10:
            pref, _ = _split_num_prefix_and_tail(n)
            _push(pref + "ヨッカ")
        elif n % 10 == 7 and n > 10:
            pref, _ = _split_num_prefix_and_tail(n)
            _push(pref + "シチニチ")
            _push(pref + "ナナニチ")
        elif n % 10 == 9 and n > 10:
            pref, _ = _split_num_prefix_and_tail(n)
            _push(pref + "クニチ")
            _push(pref + "キュウニチ")
        _push(int_to_kana(n)[0] + "ニチ")
        return out

    if cls == "day_span":
        if n == 1:
            _push("イチニチカン")
        elif n in _SPECIAL_DAY:
            for r in _SPECIAL_DAY[n]:
                if r != "ツイタチ":
                    _push(r + "カン")
        _push(int_to_kana(n)[0] + "ニチカン")
        return out

    if cls == "person":
        if n in _SPECIAL_PERSON:
            for r in _SPECIAL_PERSON[n]:
                _push(r)
        _push(int_to_kana(n)[0] + "ニン")
        return out

    if cls == "tsu":
        if n in _SPECIAL_TSU:
            _push(_SPECIAL_TSU[n])
        return out

    if cls == "month":
        if n == 4:
            _push("シガツ")
        elif n == 7:
            _push("シチガツ")
        elif n == 9:
            _push("クガツ")
        elif 1 <= n <= 12:
            _push(int_to_kana(n)[0] + "ガツ")
        return out

    if cls == "year":
        if n == 4:
            _push("ヨネン")
            _push("ヨンネン")
        elif n == 7:
            _push("シチネン")
            _push("ナナネン")
        elif n == 9:
            _push("クネン")
            _push("キュウネン")
        else:
            _push(int_to_kana(n)[0] + "ネン")
        return out

    if cls == "hour":
        if n == 4:
            _push("ヨ" + base_r)
        elif n % 10 == 4 and n > 10:
            pref, _ = _split_num_prefix_and_tail(n)
            _push(pref + "ヨ" + base_r)
            _push(int_to_kana(n)[0] + base_r)
        elif n == 7:
            _push("シチ" + base_r)
            _push("ナナ" + base_r)
        elif n == 9:
            _push("ク" + base_r)
        else:
            _push(int_to_kana(n)[0] + base_r)
        return out

    if cls == "yen":
        if n == 4:
            _push("ヨエン")
            _push("ヨンエン")
        else:
            _push(int_to_kana(n)[0] + "エン")
        return out

    # Age 20 special reading.
    if counter in {"歳", "才"} and n == 20:
        _push("ハタチ")

    prefix, tail = _split_num_prefix_and_tail(n)
    p_counter = _HANDAKUTEN.get(base_r[0], base_r[0]) + base_r[1:]
    d_counter = _DAKUTEN.get(base_r[0], base_r[0]) + base_r[1:]

    if cls in {"k", "k_voiced3"}:
        if tail == 1:
            _push(prefix + "イッ" + base_r)
        elif tail == 6:
            _push(prefix + "ロッ" + base_r)
        elif tail == 8:
            _push(prefix + "ハッ" + base_r)
            _push(prefix + "ハチ" + base_r)
        elif tail == 10:
            _push(prefix + "ジュッ" + base_r)
            _push(prefix + "ジッ" + base_r)
        elif tail == 3 and cls == "k_voiced3":
            _push(prefix + "サン" + d_counter)
            _push(prefix + "サン" + base_r)
        elif tail == 100 and base_r[0] in {"カ", "キ", "ク", "ケ", "コ"}:
            _push(prefix[:-1] + "ッ" + base_r)
        _push(int_to_kana(n)[0] + base_r)
        return out

    if cls in {"s", "s_voiced3"}:
        if tail == 1:
            _push(prefix + "イッ" + base_r)
        elif tail == 8:
            _push(prefix + "ハッ" + base_r)
            _push(prefix + "ハチ" + base_r)
        elif tail == 10:
            _push(prefix + "ジュッ" + base_r)
            _push(prefix + "ジッ" + base_r)
        elif tail == 3 and cls == "s_voiced3":
            _push(prefix + "サン" + d_counter)
            _push(prefix + "サン" + base_r)
        _push(int_to_kana(n)[0] + base_r)
        return out

    if cls == "t":
        if tail == 1:
            _push(prefix + "イッ" + base_r)
        elif tail == 8:
            _push(prefix + "ハッ" + base_r)
            _push(prefix + "ハチ" + base_r)
        elif tail == 10:
            _push(prefix + "ジュッ" + base_r)
            _push(prefix + "ジッ" + base_r)
        _push(int_to_kana(n)[0] + base_r)
        return out

    if cls == "h":
        if tail == 1:
            _push(prefix + "イッ" + p_counter)
        elif tail == 3:
            if counter == "分" or counter == "分間":
                _push(prefix + "サン" + p_counter)
            else:
                _push(prefix + "サン" + d_counter)
                _push(prefix + "サン" + p_counter)
        elif tail == 4:
            if counter in {"分", "分間"}:
                _push(prefix + "ヨン" + p_counter)
            else:
                _push(prefix + "ヨン" + base_r)
        elif tail == 6:
            _push(prefix + "ロッ" + p_counter)
        elif tail == 8:
            _push(prefix + "ハッ" + p_counter)
            _push(prefix + "ハチ" + base_r)
        elif tail == 10:
            _push(prefix + "ジュッ" + p_counter)
            _push(prefix + "ジッ" + p_counter)
        elif tail == 100:
            _push(prefix[:-1] + "ッ" + p_counter)
        elif tail == 1000:
            _push(prefix + p_counter)
            _push(prefix + d_counter)
        _push(int_to_kana(n)[0] + base_r)
        return out

    if cls == "h_wa":
        # Traditional bird/rabbit counter `羽`: regular `ワ` plus traditional `3=サンバ`,
        # `6=ロッパ`, `10=ジュッパ`, `100=ヒャッパ`, `1000=センバ`.
        if tail == 3:
            _push(prefix + "サンワ")
            _push(prefix + "サンバ")
        elif tail == 6:
            _push(prefix + "ロクワ")
            _push(prefix + "ロッパ")
        elif tail == 10:
            _push(prefix + "ジュウワ")
            _push(prefix + "ジュッパ")
        elif tail == 100:
            _push(prefix + "ワ")
            _push(prefix[:-1] + "ッパ")
        elif tail == 1000:
            _push(prefix + "ワ")
            _push(prefix + "バ")
        _push(int_to_kana(n)[0] + base_r)
        return out

    # Plain counters (still allow 4->ヨン, 7->ナナ/シチ, 9->キュウ).
    _push(int_to_kana(n)[0] + base_r)
    if n == 7:
        _push("シチ" + base_r)
    return out


_KANJI_DIGITS: dict[str, int] = {
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_KANJI_SMALL_MULT: dict[str, int] = {"十": 10, "百": 100, "千": 1000}
_KANJI_NUM_CHARS: frozenset[str] = frozenset("〇一二三四五六七八九十百千万億")
_KANJI_COUNTER_SKIP: frozenset[str] = frozenset({"万", "億", "千", "百", "%", "％"})


def _parse_kanji_numeral(text: str, start: int) -> tuple[int, int] | None:
    """Parse a standard multiplicative Japanese kanji numeral (`1 <= n < 10^8`) at *start*.

    Returns `(end_pos, int_val)` or `None` if *start* does not begin a well-formed numeral.
    """
    n_len = len(text)
    if start >= n_len:
        return None
    ch0 = text[start]
    if ch0 not in _KANJI_DIGITS and ch0 not in _KANJI_SMALL_MULT:
        return None
    if start > 0 and text[start - 1] in _KANJI_NUM_CHARS:
        return None

    pos = start
    total = 0
    section = 0
    cur_digit = 0
    has_digit = False
    used_man = False
    max_mult = 10000  # Enforce strictly descending multipliers within each 万 section.

    while pos < n_len:
        ch = text[pos]
        if ch in _KANJI_DIGITS:
            if has_digit:
                # Two consecutive digits (e.g. `一二`, `一九九九`) -> positional/idiom, abort.
                return None
            cur_digit = _KANJI_DIGITS[ch]
            has_digit = True
            pos += 1
        elif ch in _KANJI_SMALL_MULT:
            mult = _KANJI_SMALL_MULT[ch]
            if mult >= max_mult:
                return None
            section += (cur_digit if has_digit else 1) * mult
            cur_digit = 0
            has_digit = False
            max_mult = mult
            pos += 1
        elif ch == "万":
            if used_man:
                return None
            sec_val = section + (cur_digit if has_digit else 0)
            if sec_val == 0:
                return None
            total += sec_val * 10_000
            section = 0
            cur_digit = 0
            has_digit = False
            used_man = True
            max_mult = 10000
            pos += 1
        else:
            break

    val = total + section + (cur_digit if has_digit else 0)
    if val <= 0 or pos == start:
        return None
    # Reject if immediately followed by `億` (not handled in `< 10^8` range).
    if pos < n_len and text[pos] == "億":
        return None
    return pos, val


def generate_numeral_candidates(
    text: str,
    start: int,
) -> list[tuple[int, str, tuple[str, ...]]]:
    """Generate semiotic numeral & numeral+counter lattice candidates starting at *start*.

    Handles both:
    1. Contiguous Arabic-digit spans (standalone numeral + fused `digits + counter`), and
    2. Multiplicative Kanji numerals immediately followed by a known Japanese counter
       (e.g. `二頭 -> ニトウ`, `三匹 -> サンビキ`, `十二回 -> ジュウニカイ`).
    """
    n_len = len(text)
    if start >= n_len:
        return []

    if not is_arabic_digit(text[start]):
        parsed = _parse_kanji_numeral(text, start)
        if parsed is None:
            return []
        pos, int_val = parsed
        for c_len in range(min(_COUNTER_MAX_LEN, n_len - pos), 0, -1):
            c_surf = text[pos : pos + c_len]
            if c_surf in _KANJI_COUNTER_SKIP:
                continue
            spec = _COUNTER_BASE.get(c_surf)
            if spec is not None:
                base_r, cls = spec
                c_reads = _counter_readings(int_val, c_surf, base_r, cls)
                if c_reads:
                    return [(pos + c_len, text[start : pos + c_len], tuple(c_reads))]
                break
        return []

    # Only fire at the start of an Arabic-digit run (not inside a multi-digit number).
    if start > 0 and is_arabic_digit(text[start - 1]):
        return []

    # Parse integer part (allowing thousands comma `,` / `，` if followed by 3 digits).
    pos = start
    ascii_digits: list[str] = []
    while pos < n_len:
        ch = text[pos]
        if is_arabic_digit(ch):
            ascii_digits.append(_to_ascii_digit(ch))
            pos += 1
        elif (
            ch in {",", "，", "、"}
            and pos + 3 < n_len
            and all(is_arabic_digit(text[pos + k]) for k in (1, 2, 3))
            and (pos + 4 >= n_len or not is_arabic_digit(text[pos + 4]))
        ):
            pos += 1
        else:
            break

    if not ascii_digits or len(ascii_digits) > 12:
        return []

    out: list[tuple[int, str, tuple[str, ...]]] = []

    # Check for decimal point (`.` / `．`) followed by digits.
    if pos + 1 < n_len and text[pos] in {".", "．"} and is_arabic_digit(text[pos + 1]):
        dec_pos = pos + 1
        dec_digits: list[str] = []
        while dec_pos < n_len and is_arabic_digit(text[dec_pos]):
            dec_digits.append(_to_ascii_digit(text[dec_pos]))
            dec_pos += 1
        if len(dec_digits) <= 6:
            int_val = int("".join(ascii_digits))
            int_reads = int_to_kana(int_val)
            frac_read = "".join(_DIGIT_KANA[int(d)][0] for d in dec_digits)
            dec_reads = tuple(f"{ir}テン{frac_read}" for ir in int_reads)
            if dec_reads:
                out.append((dec_pos, text[start:dec_pos], dec_reads))
                # Also allow trailing counter after decimal (e.g. 3.5% / 1.5倍 / 2.5時間).
                for c_len in range(min(_COUNTER_MAX_LEN, n_len - dec_pos), 0, -1):
                    c_surf = text[dec_pos : dec_pos + c_len]
                    if c_surf in _COUNTER_BASE:
                        base_r, _ = _COUNTER_BASE[c_surf]
                        out.append(
                            (
                                dec_pos + c_len,
                                text[start : dec_pos + c_len],
                                tuple(f"{dr}{base_r}" for dr in dec_reads),
                            )
                        )
                        break

    int_val = int("".join(ascii_digits))
    standalone = int_to_kana(int_val)
    if standalone:
        out.append((pos, text[start:pos], standalone))

    # Match longest known Japanese counter immediately following the integer.
    for c_len in range(min(_COUNTER_MAX_LEN, n_len - pos), 0, -1):
        c_surf = text[pos : pos + c_len]
        spec = _COUNTER_BASE.get(c_surf)
        if spec is not None:
            base_r, cls = spec
            c_reads = _counter_readings(int_val, c_surf, base_r, cls)
            if c_reads:
                out.append((pos + c_len, text[start : pos + c_len], tuple(c_reads)))
            break

    return out


def strip_splittable_counter_reading(surface: str, hira_reading: str) -> str | None:
    """For a splittable `digits + counter` node (e.g. `3人 -> さんにん`), return counter reading.

    Returns `None` if *surface* is not a `digits + known_counter` span.
    """
    idx = 0
    while idx < len(surface) and (
        is_arabic_digit(surface[idx]) or surface[idx] in {",", "，", "、", ".", "．"}
    ):
        idx += 1
    if idx == 0 or idx >= len(surface):
        return None
    counter = surface[idx:]
    spec = _COUNTER_BASE.get(counter)
    if spec is None:
        return None
    base_r, _ = spec
    from ja_furigana.text import kata_to_hira

    base_h = kata_to_hira(base_r)
    candidates = [base_h]
    if base_r[0] in _HANDAKUTEN:
        candidates.append(kata_to_hira(_HANDAKUTEN[base_r[0]] + base_r[1:]))
    if base_r[0] in _DAKUTEN:
        candidates.append(kata_to_hira(_DAKUTEN[base_r[0]] + base_r[1:]))
    for cand in candidates:
        if hira_reading.endswith(cand) and len(hira_reading) > len(cand):
            return cand
    return None
