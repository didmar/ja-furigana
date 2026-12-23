/**
 * Browser / Node ES module runtime for ja-furigana Lattice-CRF ONNX models.
 *
 * Zero runtime dependencies: pass `ort` (`onnxruntime-web` in browsers with WebGPU/WASM,
 * or `onnxruntime-node` in Node.js) to `runFuriganaSession`.
 *
 * Implements exact parity with Python `ja_furigana`:
 * - 1-to-1 character tokenization (`encodeChars`)
 * - Semiotic Arabic numeral & counter sandhi candidates (`generateNumeralCandidates`)
 * - Word-lattice DAG construction (`Lexicon`, `buildLattice`)
 * - ONNX feed packing (`prepareOnnxFeeds`)
 * - Exact Viterbi + float64 forward-backward CRF posterior (`viterbiDecode`, `unconstrainedAlphaBeta`)
 * - Structured per-kanji hiragana furigana decoding with exact per-span CRF confidence & top-K alts
 *   (`FuriganaSplitter`, `decodedPathToFurigana`, `formatBracketed`, `formatHtmlRuby`)
 */

const EXTRA_KANJI = new Set(["々", "〇", "〆"]);

const CHAR_EXTRA_READINGS = {
  は: ["ハ", "ワ"],
  へ: ["ヘ", "エ"],
  を: ["オ", "ヲ"],
  ヶ: ["カ", "ガ", "ケ"],
  ヵ: ["カ", "ガ"],
  ケ: ["ケ", "カ", "ガ"],
  ー: ["ー"],
};

const RENDAKU_MAP = {
  カ: ["ガ"],
  キ: ["ギ"],
  ク: ["グ"],
  ケ: ["ゲ"],
  コ: ["ゴ"],
  サ: ["ザ"],
  シ: ["ジ"],
  ス: ["ズ"],
  セ: ["ゼ"],
  ソ: ["ゾ"],
  タ: ["ダ"],
  チ: ["ジ", "ヂ"],
  ツ: ["ズ", "ヅ"],
  テ: ["デ"],
  ト: ["ド"],
  ハ: ["バ", "パ"],
  ヒ: ["ビ", "ピ"],
  フ: ["ブ", "プ"],
  ヘ: ["ベ", "ペ"],
  ホ: ["ボ", "ポ"],
};

const SEPARATOR_RE = /^[\p{P}\p{S}\p{Z}\s]$/u;

const LOANWORD_CHOONPU_READINGS = new Set([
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
]);

const HIRA_TO_LONG_VOWEL = (() => {
  const m = new Map();
  const groups = [
    ["あかさたなはまやらわがざだばぱぁゃ", "あ"],
    ["いきしちにひみりぎじぢびぴぃ", "い"],
    ["うくすつぬふむゆるぐずづぶぷぅゅゔ", "う"],
    ["えけせてねへめれげぜでべぺぇ", "い"],
    ["おこそとのほもよろをごぞどぼぽぉょ", "う"],
  ];
  for (const [chars, v] of groups) {
    for (const ch of chars) m.set(ch, v);
  }
  return m;
})();

const KATA_VOWELS = (() => {
  const m = new Map();
  const groups = [
    ["アカサタナハマヤラワガザダバパァャヮ", "ア"],
    ["イキシチニヒミリギジヂビピィ", "イ"],
    ["ウクスツヌフムユルグズヅブプゥュヴ", "ウ"],
    ["エケセテネヘメレゲゼデベペェ", "エ"],
    ["オコソトノホモヨロヲゴゾドボポォョ", "オ"],
  ];
  for (const [chars, v] of groups) {
    for (const ch of chars) m.set(ch, v);
  }
  return m;
})();

const JKYB_SUBSTITUTIONS = {
  ヂ: "ジ",
  ヅ: "ズ",
  ヲ: "オ",
  ヰ: "イ",
  ヱ: "エ",
};

// ---------------------------------------------------------------------------
// Character classification & kana normalization
// ---------------------------------------------------------------------------

export function isKanji(ch) {
  if (!ch) return false;
  if (EXTRA_KANJI.has(ch)) return true;
  const cp = ch.codePointAt(0);
  return (
    (cp >= 0x4e00 && cp <= 0x9fff) ||
    (cp >= 0x3400 && cp <= 0x4dbf) ||
    (cp >= 0xf900 && cp <= 0xfaff) ||
    (cp >= 0x20000 && cp <= 0x2a6df) ||
    (cp >= 0x2a700 && cp <= 0x2b73f) ||
    (cp >= 0x2b740 && cp <= 0x2b81f) ||
    (cp >= 0x2b820 && cp <= 0x2ceaf) ||
    (cp >= 0x2ceb0 && cp <= 0x2ebef) ||
    (cp >= 0x2f800 && cp <= 0x2fa1f) ||
    (cp >= 0x30000 && cp <= 0x3134f) ||
    (cp >= 0x31350 && cp <= 0x323af)
  );
}

export function isArabicDigit(ch) {
  if (!ch) return false;
  const cp = ch.codePointAt(0);
  return (cp >= 0x0030 && cp <= 0x0039) || (cp >= 0xff10 && cp <= 0xff19);
}

export function isKana(ch) {
  if (!ch) return false;
  const cp = ch.codePointAt(0);
  return (cp >= 0x3041 && cp <= 0x3094) || (cp >= 0x30a1 && cp <= 0x30f6);
}

export function hiraToKata(text) {
  let out = "";
  for (const ch of text) {
    const cp = ch.codePointAt(0);
    if (cp >= 0x3041 && cp <= 0x3094) {
      out += String.fromCodePoint(cp + 0x60);
    } else {
      out += ch;
    }
  }
  return out;
}

export function kataToHira(text) {
  let out = "";
  for (const ch of text) {
    const cp = ch.codePointAt(0);
    if (cp >= 0x30a1 && cp <= 0x30f4) {
      out += String.fromCodePoint(cp - 0x60);
    } else {
      out += ch;
    }
  }
  return out;
}

export function normalizeBaselineReading(reading, expandChoonpu = true) {
  const hira = kataToHira(reading.trim());
  if (!expandChoonpu || !hira.includes("ー") || LOANWORD_CHOONPU_READINGS.has(hira)) {
    return hira;
  }
  const out = [];
  for (const ch of hira) {
    if (ch === "ー" && out.length > 0) {
      const v = HIRA_TO_LONG_VOWEL.get(out[out.length - 1]);
      out.push(v !== undefined ? v : ch);
    } else {
      out.push(ch);
    }
  }
  return out.join("");
}

export function normalizeJkybKana(text, prevChar = "ア") {
  const out = [];
  let previous = prevChar;
  for (const rawCh of text.normalize("NFKC")) {
    if (SEPARATOR_RE.test(rawCh)) continue;
    let ch = hiraToKata(rawCh);
    if (JKYB_SUBSTITUTIONS[ch]) ch = JKYB_SUBSTITUTIONS[ch];
    if (ch === "ー") {
      const expanded = KATA_VOWELS.get(previous) ?? previous;
      out.push(expanded);
      previous = expanded;
      continue;
    }
    const prevVowel = KATA_VOWELS.get(previous);
    if (ch === "イ" && prevVowel === "エ") {
      out.push("エ");
      previous = "エ";
      continue;
    }
    if (ch === "ウ" && prevVowel === "オ") {
      out.push("オ");
      previous = "オ";
      continue;
    }
    out.push(ch);
    previous = ch;
  }
  return out.join("");
}

export function extractKanjiRuns(chars) {
  const arr = typeof chars === "string" ? Array.from(chars) : chars;
  const runs = [];
  let i = 0;
  while (i < arr.length) {
    if (isKanji(arr[i])) {
      let j = i + 1;
      while (j < arr.length && isKanji(arr[j])) j++;
      runs.push({ start: i, end: j, surface: arr.slice(i, j).join("") });
      i = j;
    } else {
      i++;
    }
  }
  return runs;
}

function rendakuVariants(reading) {
  if (!reading) return [];
  const out = [reading];
  const voiced = RENDAKU_MAP[reading[0]];
  if (voiced) {
    for (const v of voiced) {
      out.push(v + reading.slice(1));
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Semiotic Arabic numeral & counter reading generator (parity with numerals.py)
// ---------------------------------------------------------------------------

const DIGIT_KANA = {
  0: ["ゼロ", "レイ"],
  1: ["イチ"],
  2: ["ニ"],
  3: ["サン"],
  4: ["ヨン", "シ"],
  5: ["ゴ"],
  6: ["ロク"],
  7: ["ナナ", "シチ"],
  8: ["ハチ"],
  9: ["キュウ", "ク"],
};

const HUNDREDS = {
  1: "ヒャク",
  2: "ニヒャク",
  3: "サンビャク",
  4: "ヨンヒャク",
  5: "ゴヒャク",
  6: "ロッピャク",
  7: "ナナヒャク",
  8: "ハッピャク",
  9: "キュウヒャク",
};

const THOUSANDS = {
  1: "セン",
  2: "ニセン",
  3: "サンゼン",
  4: "ヨンセン",
  5: "ゴセン",
  6: "ロクセン",
  7: "ナナセン",
  8: "ハッセン",
  9: "キュウセン",
};

const SPECIAL_DAY = {
  1: ["ツイタチ", "イチニチ"],
  2: ["フツカ", "ニニチ"],
  3: ["ミッカ", "サンニチ"],
  4: ["ヨッカ", "ヨンニチ"],
  5: ["イツカ", "ゴニチ"],
  6: ["ムイカ", "ロクニチ"],
  7: ["ナノカ", "シチニチ", "ナナニチ"],
  8: ["ヨウカ", "ハチニチ"],
  9: ["ココノカ", "キュウニチ"],
  10: ["トオカ", "ジュウニチ"],
  14: ["ジュウヨッカ", "ジュウヨンニチ"],
  20: ["ハツカ", "ニジュウニチ"],
  24: ["ニジュウヨッカ", "ニジュウヨンニチ"],
};

const SPECIAL_PERSON = {
  1: ["ヒトリ", "イチニン"],
  2: ["フタリ", "ニニン"],
  4: ["ヨニン", "ヨンニン"],
  7: ["シチニン", "ナナニン"],
};

const SPECIAL_TSU = {
  1: "ヒトツ",
  2: "フタツ",
  3: "ミッツ",
  4: "ヨッツ",
  5: "イツツ",
  6: "ムッツ",
  7: "ナナツ",
  8: "ヤッツ",
  9: "ココノツ",
};

const COUNTER_BASE = new Map([
  ["月", ["ガツ", "month"]],
  ["年", ["ネン", "year"]],
  ["時", ["ジ", "hour"]],
  ["時間", ["ジカン", "hour"]],
  ["分", ["フン", "h"]],
  ["分間", ["フンカン", "h"]],
  ["秒", ["ビョウ", "plain"]],
  ["秒間", ["ビョウカン", "plain"]],
  ["週間", ["シュウカン", "s"]],
  ["週", ["シュウ", "s"]],
  ["回", ["カイ", "k"]],
  ["階", ["カイ", "k_voiced3"]],
  ["個", ["コ", "k"]],
  ["件", ["ケン", "k"]],
  ["軒", ["ケン", "k_voiced3"]],
  ["本", ["ホン", "h"]],
  ["匹", ["ヒキ", "h"]],
  ["杯", ["ハイ", "h"]],
  ["泊", ["ハク", "h"]],
  ["発", ["ハツ", "h"]],
  ["票", ["ヒョウ", "h"]],
  ["俵", ["ヒョウ", "h"]],
  ["百", ["ヒャク", "h"]],
  ["羽", ["ワ", "h_wa"]],
  ["石", ["コク", "k"]],
  ["丁", ["チョウ", "t"]],
  ["挺", ["チョウ", "t"]],
  ["歳", ["サイ", "s"]],
  ["才", ["サイ", "s"]],
  ["冊", ["サツ", "s"]],
  ["足", ["ソク", "s_voiced3"]],
  ["頭", ["トウ", "t"]],
  ["棟", ["トウ", "t"]],
  ["隻", ["セキ", "s"]],
  ["艘", ["ソウ", "s"]],
  ["通", ["ツウ", "t"]],
  ["点", ["テン", "t"]],
  ["着", ["チャク", "t"]],
  ["丁目", ["チョウメ", "t"]],
  ["ヶ月", ["カゲツ", "k"]],
  ["か月", ["カゲツ", "k"]],
  ["カ月", ["カゲツ", "k"]],
  ["ヵ月", ["カゲツ", "k"]],
  ["円", ["エン", "yen"]],
  ["枚", ["マイ", "plain"]],
  ["台", ["ダイ", "plain"]],
  ["名", ["メイ", "plain"]],
  ["番", ["バン", "plain"]],
  ["番目", ["バンメ", "plain"]],
  ["位", ["イ", "plain"]],
  ["割", ["ワリ", "plain"]],
  ["度", ["ド", "plain"]],
  ["倍", ["バイ", "plain"]],
  ["社", ["シャ", "plain"]],
  ["曲", ["キョク", "plain"]],
  ["話", ["ワ", "plain"]],
  ["巻", ["カン", "k"]],
  ["章", ["ショウ", "plain"]],
  ["条", ["ジョウ", "plain"]],
  ["号", ["ゴウ", "plain"]],
  ["人", ["ニン", "person"]],
  ["日", ["ニチ", "day"]],
  ["日間", ["ニチカン", "day_span"]],
  ["つ", ["ツ", "tsu"]],
  ["％", ["パーセント", "k"]],
  ["%", ["パーセント", "k"]],
  ["パーセント", ["パーセント", "k"]],
  ["万", ["マン", "plain"]],
  ["億", ["オク", "plain"]],
  ["千", ["セン", "plain"]],
  ["世紀", ["セイキ", "s"]],
  ["キロ", ["キロ", "k"]],
  ["メートル", ["メートル", "plain"]],
  ["センチ", ["センチ", "s"]],
  ["ミリ", ["ミリ", "plain"]],
]);

let COUNTER_MAX_LEN = 0;
for (const k of COUNTER_BASE.keys()) {
  const len = Array.from(k).length;
  if (len > COUNTER_MAX_LEN) COUNTER_MAX_LEN = len;
}

const HANDAKUTEN = { ハ: "パ", ヒ: "ピ", フ: "プ", ヘ: "ペ", ホ: "ポ" };
const DAKUTEN = {
  カ: "ガ",
  キ: "ギ",
  ク: "グ",
  ケ: "ゲ",
  コ: "ゴ",
  サ: "ザ",
  シ: "ジ",
  ス: "ズ",
  セ: "ゼ",
  ソ: "ゾ",
  ハ: "バ",
  ヒ: "ビ",
  フ: "ブ",
  ヘ: "ベ",
  ホ: "ボ",
};

function toAsciiDigit(ch) {
  const cp = ch.codePointAt(0);
  if (cp >= 0xff10 && cp <= 0xff19) {
    return String.fromCodePoint(cp - 0xff10 + 0x0030);
  }
  return ch;
}

function intBelow10000(n) {
  const parts = [];
  const th = Math.floor(n / 1000);
  let rem = n % 1000;
  if (th) parts.push(THOUSANDS[th]);
  const hu = Math.floor(rem / 100);
  rem = rem % 100;
  if (hu) parts.push(HUNDREDS[hu]);
  const te = Math.floor(rem / 10);
  const on = rem % 10;
  if (te) parts.push(te === 1 ? "ジュウ" : DIGIT_KANA[te][0] + "ジュウ");
  if (on) parts.push(DIGIT_KANA[on][0]);
  return parts.join("");
}

export function intToKana(n) {
  if (n === 0) return DIGIT_KANA[0];
  if (n < 10) return DIGIT_KANA[n];
  if (n >= 1e12) return [];
  const parts = [];
  const oku = Math.floor(n / 100_000_000);
  let rem = n % 100_000_000;
  if (oku) parts.push(intBelow10000(oku) + "オク");
  const man = Math.floor(rem / 10_000);
  rem = rem % 10_000;
  if (man) parts.push(intBelow10000(man) + "マン");
  if (rem) parts.push(intBelow10000(rem));
  return [parts.join("")];
}

function splitNumPrefixAndTail(n) {
  const ones = n % 10;
  if (ones !== 0) {
    const prefix = n < 10_000 ? intBelow10000(n - ones) : intToKana(n - ones)[0];
    return [prefix, ones];
  }
  if (n % 100 !== 0) {
    const tens = Math.floor((n % 100) / 10);
    const higher = n - (n % 100);
    const highS = higher > 0 ? intToKana(higher)[0] : "";
    const tPref = tens === 1 ? "" : DIGIT_KANA[tens][0];
    return [highS + tPref, 10];
  }
  if (n % 1000 !== 0) {
    return [intToKana(n)[0], 100];
  }
  return [intToKana(n)[0], 1000];
}

function counterReadings(n, counter, baseR, cls) {
  if (n <= 0 || n >= 1e9) {
    if (n === 0) return [`ゼロ${baseR}`, `レイ${baseR}`];
    return [];
  }
  const out = [];
  const push = (r) => {
    if (r && !out.includes(r)) out.push(r);
  };

  if (cls === "day") {
    if (SPECIAL_DAY[n]) {
      for (const r of SPECIAL_DAY[n]) push(r);
    }
    if (n === 4) {
      push("ヨッカ");
    } else if (n % 10 === 4 && n > 10) {
      const [pref] = splitNumPrefixAndTail(n);
      push(pref + "ヨッカ");
    } else if (n % 10 === 7 && n > 10) {
      const [pref] = splitNumPrefixAndTail(n);
      push(pref + "シチニチ");
      push(pref + "ナナニチ");
    } else if (n % 10 === 9 && n > 10) {
      const [pref] = splitNumPrefixAndTail(n);
      push(pref + "クニチ");
      push(pref + "キュウニチ");
    }
    push(intToKana(n)[0] + "ニチ");
    return out;
  }

  if (cls === "day_span") {
    if (n === 1) {
      push("イチニチカン");
    } else if (SPECIAL_DAY[n]) {
      for (const r of SPECIAL_DAY[n]) {
        if (r !== "ツイタチ") push(r + "カン");
      }
    }
    push(intToKana(n)[0] + "ニチカン");
    return out;
  }

  if (cls === "person") {
    if (SPECIAL_PERSON[n]) {
      for (const r of SPECIAL_PERSON[n]) push(r);
    }
    push(intToKana(n)[0] + "ニン");
    return out;
  }

  if (cls === "tsu") {
    if (SPECIAL_TSU[n]) push(SPECIAL_TSU[n]);
    return out;
  }

  if (cls === "month") {
    if (n === 4) push("シガツ");
    else if (n === 7) push("シチガツ");
    else if (n === 9) push("クガツ");
    else if (n >= 1 && n <= 12) push(intToKana(n)[0] + "ガツ");
    return out;
  }

  if (cls === "year") {
    if (n === 4) {
      push("ヨネン");
      push("ヨンネン");
    } else if (n === 7) {
      push("シチネン");
      push("ナナネン");
    } else if (n === 9) {
      push("クネン");
      push("キュウネン");
    } else {
      push(intToKana(n)[0] + "ネン");
    }
    return out;
  }

  if (cls === "hour") {
    if (n === 4) {
      push("ヨ" + baseR);
    } else if (n % 10 === 4 && n > 10) {
      const [pref] = splitNumPrefixAndTail(n);
      push(pref + "ヨ" + baseR);
      push(intToKana(n)[0] + baseR);
    } else if (n === 7) {
      push("シチ" + baseR);
      push("ナナ" + baseR);
    } else if (n === 9) {
      push("ク" + baseR);
    } else {
      push(intToKana(n)[0] + baseR);
    }
    return out;
  }

  if (cls === "yen") {
    if (n === 4) {
      push("ヨエン");
      push("ヨンエン");
    } else {
      push(intToKana(n)[0] + "エン");
    }
    return out;
  }

  if ((counter === "歳" || counter === "才") && n === 20) {
    push("ハタチ");
  }

  const [prefix, tail] = splitNumPrefixAndTail(n);
  const pCounter = (HANDAKUTEN[baseR[0]] || baseR[0]) + baseR.slice(1);
  const dCounter = (DAKUTEN[baseR[0]] || baseR[0]) + baseR.slice(1);

  if (cls === "k" || cls === "k_voiced3") {
    if (tail === 1) push(prefix + "イッ" + baseR);
    else if (tail === 6) push(prefix + "ロッ" + baseR);
    else if (tail === 8) {
      push(prefix + "ハッ" + baseR);
      push(prefix + "ハチ" + baseR);
    } else if (tail === 10) {
      push(prefix + "ジュッ" + baseR);
      push(prefix + "ジッ" + baseR);
    } else if (tail === 3 && cls === "k_voiced3") {
      push(prefix + "サン" + dCounter);
      push(prefix + "サン" + baseR);
    } else if (tail === 100 && "カキクケコ".includes(baseR[0])) {
      push(prefix.slice(0, -1) + "ッ" + baseR);
    }
    push(intToKana(n)[0] + baseR);
    return out;
  }

  if (cls === "s" || cls === "s_voiced3") {
    if (tail === 1) push(prefix + "イッ" + baseR);
    else if (tail === 8) {
      push(prefix + "ハッ" + baseR);
      push(prefix + "ハチ" + baseR);
    } else if (tail === 10) {
      push(prefix + "ジュッ" + baseR);
      push(prefix + "ジッ" + baseR);
    } else if (tail === 3 && cls === "s_voiced3") {
      push(prefix + "サン" + dCounter);
      push(prefix + "サン" + baseR);
    }
    push(intToKana(n)[0] + baseR);
    return out;
  }

  if (cls === "t") {
    if (tail === 1) push(prefix + "イッ" + baseR);
    else if (tail === 8) {
      push(prefix + "ハッ" + baseR);
      push(prefix + "ハチ" + baseR);
    } else if (tail === 10) {
      push(prefix + "ジュッ" + baseR);
      push(prefix + "ジッ" + baseR);
    }
    push(intToKana(n)[0] + baseR);
    return out;
  }

  if (cls === "h") {
    if (tail === 1) push(prefix + "イッ" + pCounter);
    else if (tail === 3) {
      if (counter === "分" || counter === "分間") {
        push(prefix + "サン" + pCounter);
      } else {
        push(prefix + "サン" + dCounter);
        push(prefix + "サン" + pCounter);
      }
    } else if (tail === 4) {
      if (counter === "分" || counter === "分間") {
        push(prefix + "ヨン" + pCounter);
      } else {
        push(prefix + "ヨン" + baseR);
      }
    } else if (tail === 6) push(prefix + "ロッ" + pCounter);
    else if (tail === 8) {
      push(prefix + "ハッ" + pCounter);
      push(prefix + "ハチ" + baseR);
    } else if (tail === 10) {
      push(prefix + "ジュッ" + pCounter);
      push(prefix + "ジッ" + pCounter);
    } else if (tail === 100) {
      push(prefix.slice(0, -1) + "ッ" + pCounter);
    } else if (tail === 1000) {
      push(prefix + pCounter);
      push(prefix + dCounter);
    }
    push(intToKana(n)[0] + baseR);
    return out;
  }

  if (cls === "h_wa") {
    if (tail === 3) {
      push(prefix + "サンワ");
      push(prefix + "サンバ");
    } else if (tail === 6) {
      push(prefix + "ロクワ");
      push(prefix + "ロッパ");
    } else if (tail === 10) {
      push(prefix + "ジュウワ");
      push(prefix + "ジュッパ");
    } else if (tail === 100) {
      push(prefix + "ワ");
      push(prefix.slice(0, -1) + "ッパ");
    } else if (tail === 1000) {
      push(prefix + "ワ");
      push(prefix + "バ");
    }
    push(intToKana(n)[0] + baseR);
    return out;
  }

  push(intToKana(n)[0] + baseR);
  if (n === 7) push("シチ" + baseR);
  return out;
}

const KANJI_DIGITS = {
  一: 1,
  二: 2,
  三: 3,
  四: 4,
  五: 5,
  六: 6,
  七: 7,
  八: 8,
  九: 9,
};
const KANJI_SMALL_MULT = { 十: 10, 百: 100, 千: 1000 };
const KANJI_NUM_CHARS = new Set("〇一二三四五六七八九十百千万億");
const KANJI_COUNTER_SKIP = new Set(["万", "億", "千", "百", "%", "％"]);

function parseKanjiNumeral(chars, start) {
  const nLen = chars.length;
  if (start >= nLen) return null;
  const ch0 = chars[start];
  if (KANJI_DIGITS[ch0] === undefined && KANJI_SMALL_MULT[ch0] === undefined) return null;
  if (start > 0 && KANJI_NUM_CHARS.has(chars[start - 1])) return null;

  let pos = start;
  let total = 0;
  let section = 0;
  let curDigit = 0;
  let hasDigit = false;
  let usedMan = false;
  let maxMult = 10000;

  while (pos < nLen) {
    const ch = chars[pos];
    if (KANJI_DIGITS[ch] !== undefined) {
      if (hasDigit) return null;
      curDigit = KANJI_DIGITS[ch];
      hasDigit = true;
      pos++;
    } else if (KANJI_SMALL_MULT[ch] !== undefined) {
      const mult = KANJI_SMALL_MULT[ch];
      if (mult >= maxMult) return null;
      section += (hasDigit ? curDigit : 1) * mult;
      curDigit = 0;
      hasDigit = false;
      maxMult = mult;
      pos++;
    } else if (ch === "万") {
      if (usedMan) return null;
      const secVal = section + (hasDigit ? curDigit : 0);
      if (secVal === 0) return null;
      total += secVal * 10000;
      section = 0;
      curDigit = 0;
      hasDigit = false;
      usedMan = true;
      maxMult = 10000;
      pos++;
    } else {
      break;
    }
  }

  const val = total + section + (hasDigit ? curDigit : 0);
  if (val <= 0 || pos === start) return null;
  if (pos < nLen && chars[pos] === "億") return null;
  return [pos, val];
}

export function generateNumeralCandidates(chars, start) {
  const nLen = chars.length;
  if (start >= nLen) return [];

  if (!isArabicDigit(chars[start])) {
    const parsed = parseKanjiNumeral(chars, start);
    if (parsed === null) return [];
    const [pos, intVal] = parsed;
    for (let cLen = Math.min(COUNTER_MAX_LEN, nLen - pos); cLen > 0; cLen--) {
      const cSurf = chars.slice(pos, pos + cLen).join("");
      if (KANJI_COUNTER_SKIP.has(cSurf)) continue;
      const spec = COUNTER_BASE.get(cSurf);
      if (spec) {
        const [baseR, cls] = spec;
        const cReads = counterReadings(intVal, cSurf, baseR, cls);
        if (cReads.length > 0) {
          return [[pos + cLen, chars.slice(start, pos + cLen).join(""), cReads]];
        }
        break;
      }
    }
    return [];
  }

  if (start > 0 && isArabicDigit(chars[start - 1])) return [];

  let pos = start;
  const asciiDigits = [];
  while (pos < nLen) {
    const ch = chars[pos];
    if (isArabicDigit(ch)) {
      asciiDigits.push(toAsciiDigit(ch));
      pos++;
    } else if (
      (ch === "," || ch === "，" || ch === "、") &&
      pos + 3 < nLen &&
      isArabicDigit(chars[pos + 1]) &&
      isArabicDigit(chars[pos + 2]) &&
      isArabicDigit(chars[pos + 3]) &&
      (pos + 4 >= nLen || !isArabicDigit(chars[pos + 4]))
    ) {
      pos++;
    } else {
      break;
    }
  }

  if (asciiDigits.length === 0 || asciiDigits.length > 12) return [];
  const out = [];

  if (pos + 1 < nLen && (chars[pos] === "." || chars[pos] === "．") && isArabicDigit(chars[pos + 1])) {
    let decPos = pos + 1;
    const decDigits = [];
    while (decPos < nLen && isArabicDigit(chars[decPos])) {
      decDigits.push(toAsciiDigit(chars[decPos]));
      decPos++;
    }
    if (decDigits.length <= 6) {
      const intVal = Number(asciiDigits.join(""));
      const intReads = intToKana(intVal);
      const fracRead = decDigits.map((d) => DIGIT_KANA[Number(d)][0]).join("");
      const decReads = intReads.map((ir) => `${ir}テン${fracRead}`);
      if (decReads.length > 0) {
        out.push([decPos, chars.slice(start, decPos).join(""), decReads]);
        for (let cLen = Math.min(COUNTER_MAX_LEN, nLen - decPos); cLen > 0; cLen--) {
          const cSurf = chars.slice(decPos, decPos + cLen).join("");
          const spec = COUNTER_BASE.get(cSurf);
          if (spec) {
            const [baseR] = spec;
            out.push([
              decPos + cLen,
              chars.slice(start, decPos + cLen).join(""),
              decReads.map((dr) => `${dr}${baseR}`),
            ]);
            break;
          }
        }
      }
    }
  }

  const intVal = Number(asciiDigits.join(""));
  const standalone = intToKana(intVal);
  if (standalone.length > 0) {
    out.push([pos, chars.slice(start, pos).join(""), standalone]);
  }

  for (let cLen = Math.min(COUNTER_MAX_LEN, nLen - pos); cLen > 0; cLen--) {
    const cSurf = chars.slice(pos, pos + cLen).join("");
    const spec = COUNTER_BASE.get(cSurf);
    if (spec) {
      const [baseR, cls] = spec;
      const cReads = counterReadings(intVal, cSurf, baseR, cls);
      if (cReads.length > 0) {
        out.push([pos + cLen, chars.slice(start, pos + cLen).join(""), cReads]);
      }
      break;
    }
  }

  return out;
}

export function stripSplittableCounterReading(surface, hiraReading) {
  const chars = Array.from(surface);
  let idx = 0;
  while (
    idx < chars.length &&
    (isArabicDigit(chars[idx]) ||
      chars[idx] === "," ||
      chars[idx] === "，" ||
      chars[idx] === "、" ||
      chars[idx] === "." ||
      chars[idx] === "．")
  ) {
    idx++;
  }
  if (idx === 0 || idx >= chars.length) return null;
  const counter = chars.slice(idx).join("");
  const spec = COUNTER_BASE.get(counter);
  if (!spec) return null;
  const [baseR] = spec;
  const baseH = kataToHira(baseR);
  const candidates = [baseH];
  if (HANDAKUTEN[baseR[0]]) {
    candidates.push(kataToHira(HANDAKUTEN[baseR[0]] + baseR.slice(1)));
  }
  if (DAKUTEN[baseR[0]]) {
    candidates.push(kataToHira(DAKUTEN[baseR[0]] + baseR.slice(1)));
  }
  for (const cand of candidates) {
    if (hiraReading.endsWith(cand) && hiraReading.length > cand.length) {
      return cand;
    }
  }
  return null;
}

// ---------------------------------------------------------------------------
// Lexicon & Word-Lattice DAG
// ---------------------------------------------------------------------------

const DEFAULT_ABSENT_COST = 15000;

/**
 * Compact surface -> readings[] lexicon loaded from decompressed `lexicon_*.tsv`
 * (supports both plain `r1,r2` and enriched `r1|flags|cost,r2|flags|cost`).
 */
export class Lexicon {
  constructor() {
    /** @type {Map<string, string[]>} */
    this.entries = new Map();
    /** @type {Map<string, [number, number]>} */
    this.priors = new Map();
    /** @type {Map<string, number>} */
    this.maxLenByFirst = new Map();
  }

  static fromTsvText(tsvText) {
    const lex = new Lexicon();
    const entries = lex.entries;
    const priors = lex.priors;
    const maxLenByFirst = lex.maxLenByFirst;
    const len = tsvText.length;
    let pos = 0;
    while (pos < len) {
      let nl = tsvText.indexOf("\n", pos);
      if (nl === -1) nl = len;
      if (nl > pos) {
        const tab = tsvText.indexOf("\t", pos);
        if (tab > pos && tab < nl) {
          const surface = tsvText.slice(pos, tab);
          const raw = tsvText.slice(tab + 1, nl);
          let readings;
          if (raw.includes("|")) {
            const toks = raw.split(",");
            readings = new Array(toks.length);
            for (let k = 0; k < toks.length; k++) {
              const tok = toks[k];
              const p1 = tok.indexOf("|");
              if (p1 !== -1) {
                const p2 = tok.indexOf("|", p1 + 1);
                const r = tok.slice(0, p1);
                readings[k] = r;
                if (p2 !== -1) {
                  priors.set(
                    `${surface}\t${r}`,
                    [Number(tok.slice(p1 + 1, p2)), Number(tok.slice(p2 + 1))]
                  );
                }
              } else {
                readings[k] = tok;
              }
            }
          } else {
            readings = raw.split(",");
          }
          entries.set(surface, readings);
          const first = String.fromCodePoint(surface.codePointAt(0));
          const surfLen = Array.from(surface).length;
          const prev = maxLenByFirst.get(first) || 0;
          if (surfLen > prev) maxLenByFirst.set(first, surfLen);
        }
      }
      pos = nl + 1;
    }
    return lex;
  }

  get(surface) {
    return this.entries.get(surface) || [];
  }

  getPrior(surface, reading) {
    return this.priors.get(`${surface}\t${reading}`) || [0, DEFAULT_ABSENT_COST];
  }

  matchesAt(chars, start) {
    const maxLen = this.maxLenByFirst.get(chars[start]) || 0;
    if (maxLen === 0) return [];
    const limit = Math.min(chars.length, start + maxLen);
    const out = [];
    let sub = "";
    for (let end = start + 1; end <= limit; end++) {
      sub += chars[end - 1];
      const readings = this.entries.get(sub);
      if (readings) out.push([end, sub, readings]);
    }
    return out;
  }
}

export const NUM_NODE_TYPES = 8;

export function classifyNodeType(surface, reading, flags, isNumeral) {
  if (!reading) return 0;
  const sChars = Array.from(surface);
  const sLen = sChars.length;
  if (isNumeral && (flags & 2) === 0) return 6;
  if (sLen >= 2) {
    if ((flags & 2) !== 0) return 2;
    if ((flags & 1) !== 0) return 3;
  }
  if (sChars.every((ch) => isKana(ch) || ch === "ー")) return 1;
  if (sLen === 1 && isKanji(sChars[0])) return (flags & 3) !== 0 ? 4 : 5;
  return 7;
}

/**
 * Build a connected word-lattice DAG matching Python `ja_furigana.lattice.build_lattice`.
 */
export function buildLattice(
  text,
  lexicon,
  { includeNumerals = true, includeIterationFallback = true } = {}
) {
  const chars = Array.from(text);
  const n = chars.length;
  const seen = new Set();
  const numeralKeys = new Set();
  const hasUnitSpan = new Uint8Array(n);
  const raw = [];

  const add = (start, end, surface, reading, isNumeral = false) => {
    const key = `${start}:${end}:${reading}`;
    if (isNumeral) numeralKeys.add(key);
    if (!seen.has(key)) {
      seen.add(key);
      if (end === start + 1) hasUnitSpan[start] = 1;
      raw.push({ start, end, surface, reading });
    }
  };

  for (let i = 0; i < n; i++) {
    const ch = chars[i];
    const midNumber = includeNumerals && i > 0 && isArabicDigit(chars[i - 1]) && isArabicDigit(ch);
    if (!midNumber) {
      for (const [end, surface, readings] of lexicon.matchesAt(chars, i)) {
        if (
          includeNumerals &&
          isArabicDigit(ch) &&
          end < n &&
          isArabicDigit(chars[end]) &&
          Array.from(surface).every((c) => isArabicDigit(c))
        ) {
          continue;
        }
        for (const r of readings) add(i, end, surface, r, false);
      }
    }
    if (includeNumerals) {
      const isAr = isArabicDigit(ch);
      for (const [end, surface, readings] of generateNumeralCandidates(chars, i)) {
        if (!isAr && lexicon.get(surface).length > 0) continue;
        for (const r of readings) add(i, end, surface, r, true);
      }
    }
    if (SEPARATOR_RE.test(ch)) {
      add(i, i + 1, ch, "", false);
    } else if (CHAR_EXTRA_READINGS[ch]) {
      for (const r of CHAR_EXTRA_READINGS[ch]) add(i, i + 1, ch, r, false);
    } else if (isKana(ch)) {
      add(i, i + 1, ch, hiraToKata(ch), false);
    } else if (includeIterationFallback && ch === "々" && i > 0 && isKanji(chars[i - 1])) {
      for (const baseR of lexicon.get(chars[i - 1])) {
        for (const variant of rendakuVariants(baseR)) add(i, i + 1, ch, variant, false);
      }
    }

    // Guarantee i -> i+1 connectivity matching Python lattice.py.
    if (!hasUnitSpan[i]) {
      add(i, i + 1, ch, hiraToKata(ch.normalize("NFKC")), false);
    }
  }

  raw.sort(
    (a, b) =>
      a.start - b.start ||
      a.end - b.end ||
      (a.reading < b.reading ? -1 : a.reading > b.reading ? 1 : 0)
  );

  const spanCounts = new Map();
  const dictSpanKeys = new Set();
  const dictSpans = [];
  const priorsCache = new Array(raw.length);
  for (let i = 0; i < raw.length; i++) {
    const item = raw[i];
    const k = `${item.start}:${item.end}`;
    spanCounts.set(k, (spanCounts.get(k) || 0) + 1);
    const [flags, cost] = lexicon.getPrior(item.surface, item.reading);
    const isNum = numeralKeys.has(`${item.start}:${item.end}:${item.reading}`);
    priorsCache[i] = [flags, cost, isNum];
    if (item.end - item.start >= 2 && ((flags & 3) !== 0 || isNum)) {
      if (!dictSpanKeys.has(k)) {
        dictSpanKeys.add(k);
        dictSpans.push([item.start, item.end]);
      }
    }
  }

  const byStart = Array.from({ length: n + 1 }, () => []);
  const byEnd = Array.from({ length: n + 1 }, () => []);
  const nodes = raw.map((item, id) => {
    const [flags, cost, isNum] = priorsCache[id];
    const sLen = item.end - item.start;
    const isWholeWord = sLen >= 2 && ((flags & 3) !== 0 || isNum) ? 1.0 : 0.0;
    const isJmdict = (flags & 1) !== 0 ? 1.0 : 0.0;
    const isUnidic = (flags & 2) !== 0 ? 1.0 : 0.0;
    let unidicPrior = -1.0;
    if ((flags & 2) !== 0 || ((flags & 1) !== 0 && cost < DEFAULT_ABSENT_COST)) {
      unidicPrior = Math.max(-1.0, Math.min(1.0, (10000.0 - cost) / 5000.0));
    } else if (isNum) {
      unidicPrior = 0.5;
    }
    const invCands = 1.0 / spanCounts.get(`${item.start}:${item.end}`);
    const spanLenNorm = Math.min(sLen, 6) / 6.0;
    let coveredByLonger = 0.0;
    for (let j = 0; j < dictSpans.length; j++) {
      const [ls, le] = dictSpans[j];
      if (ls <= item.start && le >= item.end && le - ls > sLen) {
        coveredByLonger = 1.0;
        break;
      }
    }
    let kanjiCnt = 0;
    for (const ch of item.surface) {
      if (isKanji(ch)) kanjiCnt++;
    }
    const kanjiRatio = kanjiCnt / sLen;
    const nodeType = classifyNodeType(item.surface, item.reading, flags, isNum);
    const feats = [
      isWholeWord,
      isJmdict,
      isUnidic,
      unidicPrior,
      invCands,
      spanLenNorm,
      coveredByLonger,
      kanjiRatio,
    ];
    const node = { id, ...item, feats, nodeType };
    byStart[node.start].push(node);
    byEnd[node.end].push(node);
    return node;
  });

  return { text, chars, length: n, nodes, byStart, byEnd };
}

/**
 * Prune redundant covered single-kanji fallback nodes while preserving exact lexical features.
 * Exact parity with Python `prune_lattice`.
 */
export function pruneLattice(lattice, lexicon, { maxCoveredUnidic = 2 } = {}) {
  const n = lattice.length;
  if (n === 0 || lattice.nodes.length === 0) return lattice;

  const covAnyMulti = new Uint8Array(n);
  const covUnidicMulti = new Uint8Array(n);
  const singleHasDict = new Uint8Array(n);
  const singleHasUnidic = new Uint8Array(n);
  const singleUnidicCosts = Array.from({ length: n }, () => []);

  for (let i = 0; i < lattice.nodes.length; i++) {
    const nd = lattice.nodes[i];
    const sl = nd.end - nd.start;
    const [flags, cost] = lexicon.getPrior(nd.surface, nd.reading);
    if (sl >= 2 && (flags & 3) !== 0) {
      for (let p = nd.start; p < nd.end; p++) {
        covAnyMulti[p] = 1;
        if ((flags & 2) !== 0) covUnidicMulti[p] = 1;
      }
    } else if (sl === 1 && isKanji(nd.surface)) {
      if ((flags & 3) !== 0) singleHasDict[nd.start] = 1;
      if ((flags & 2) !== 0) {
        singleHasUnidic[nd.start] = 1;
        singleUnidicCosts[nd.start].push([cost, nd.id]);
      }
    }
  }

  const keepUnidicIds = new Set();
  for (let p = 0; p < n; p++) {
    if (covUnidicMulti[p] && singleUnidicCosts[p].length > 0) {
      const list = singleUnidicCosts[p];
      list.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      const lim = Math.min(maxCoveredUnidic, list.length);
      for (let k = 0; k < lim; k++) keepUnidicIds.add(list[k][1]);
    }
  }

  const byStart = Array.from({ length: n + 1 }, () => []);
  const byEnd = Array.from({ length: n + 1 }, () => []);
  const newNodes = [];

  for (let i = 0; i < lattice.nodes.length; i++) {
    const nd = lattice.nodes[i];
    const sl = nd.end - nd.start;
    if (sl === 1 && isKanji(nd.surface)) {
      const p = nd.start;
      const [flags] = lexicon.getPrior(nd.surface, nd.reading);
      if (flags === 0 && covAnyMulti[p] && singleHasDict[p]) continue;
      if (covUnidicMulti[p] && singleHasUnidic[p] && !keepUnidicIds.has(nd.id)) continue;
    }
    const copy = { ...nd, id: newNodes.length };
    newNodes.push(copy);
    byStart[copy.start].push(copy);
    byEnd[copy.end].push(copy);
  }

  return {
    text: lattice.text,
    chars: lattice.chars,
    length: n,
    nodes: newNodes,
    byStart,
    byEnd,
  };
}

/**
 * Return node IDs that participate in branching choices (skipping forced `cover == 1` nodes).
 * Exact parity with Python `find_unforced_node_indices`.
 */
export function findUnforcedNodeIndices(lattice) {
  const n = lattice.length;
  const cover = new Int32Array(n);
  for (let i = 0; i < lattice.nodes.length; i++) {
    const nd = lattice.nodes[i];
    for (let p = nd.start; p < nd.end; p++) cover[p]++;
  }
  const out = [];
  for (let i = 0; i < lattice.nodes.length; i++) {
    const nd = lattice.nodes[i];
    let forced = true;
    for (let p = nd.start; p < nd.end; p++) {
      if (cover[p] !== 1) {
        forced = false;
        break;
      }
    }
    if (!forced) out.push(nd.id);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Tokenizer & ONNX Feed Packing
// ---------------------------------------------------------------------------

/**
 * 1-to-1 character tokenizer matching Python `encode_chars(text, tokenizer)`.
 */
export function encodeChars(text, charVocab) {
  const { cls_id, sep_id, unk_id, vocab } = charVocab;
  const ids = [cls_id];
  for (const ch of text) {
    let tid = vocab[ch];
    if (tid === undefined) {
      const norm = ch.normalize("NFKC");
      tid = vocab[norm];
      if (tid === undefined && norm.length > 0) {
        tid = vocab[Array.from(norm)[0]];
      }
    }
    ids.push(tid === undefined ? unk_id : tid);
  }
  ids.push(sep_id);
  return ids;
}

/**
 * Pack ONNX Runtime tensor feeds (plain typed arrays + dims, compatible with `new ort.Tensor`).
 */
function pickBucket(val, buckets, step) {
  for (let i = 0; i < buckets.length; i++) {
    if (val <= buckets[i]) return buckets[i];
  }
  return Math.ceil(val / step) * step;
}

export function prepareOnnxFeeds(
  text,
  lattice,
  charVocab,
  kanaVocab,
  { lexicalFeatDim = 8, padBuckets = false } = {}
) {
  const tokToId = new Map(kanaVocab.id_to_token.map((t, i) => [t, i]));
  const encodeReading = (reading) => {
    if (!reading) return [kanaVocab.empty_id];
    const out = [];
    for (const ch of reading) {
      const id = tokToId.get(ch);
      out.push(id === undefined ? kanaVocab.unk_id : id);
    }
    return out;
  };

  const charIds = encodeChars(text, charVocab);
  const seqLen = charIds.length;
  const nNodes = lattice.nodes.length;
  const encodedReadings = lattice.nodes.map((n) => encodeReading(n.reading));
  let maxT = 1;
  for (let i = 0; i < nNodes; i++) {
    const t = lattice.nodes[i].end - lattice.nodes[i].start + encodedReadings[i].length;
    if (t > maxT) maxT = t;
  }

  const outSeqLen = padBuckets ? Math.max(seqLen, pickBucket(seqLen, [128, 256, 384, 512], 128)) : seqLen;
  const outNodes = padBuckets ? pickBucket(nNodes, [512, 1024, 2048, 3072, 4096], 1024) : nNodes;
  const outT = padBuckets ? pickBucket(maxT, [16, 24, 32], 8) : maxT;

  const padId = BigInt(charVocab.pad_id ?? 0);
  const inputIds = new BigInt64Array(outSeqLen).fill(padId);
  const attentionMask = new BigInt64Array(outSeqLen);
  for (let i = 0; i < seqLen; i++) {
    inputIds[i] = BigInt(charIds[i]);
    attentionMask[i] = 1n;
  }

  const surfCharIdx = new BigInt64Array(outNodes * outT);
  const isSurf = new Float32Array(outNodes * outT);
  const readIds = new BigInt64Array(outNodes * outT);
  const isRead = new Float32Array(outNodes * outT);
  const nodeValid = new Float32Array(outNodes * outT);
  const fDim = lexicalFeatDim;
  const nodeFeats = new Float32Array(outNodes * fDim);

  for (let i = 0; i < nNodes; i++) {
    const node = lattice.nodes[i];
    const sLen = node.end - node.start;
    const rSeq = encodedReadings[i];
    const base = i * outT;
    for (let k = 0; k < sLen; k++) {
      surfCharIdx[base + k] = BigInt(node.start + k);
      isSurf[base + k] = 1.0;
      nodeValid[base + k] = 1.0;
    }
    for (let k = 0; k < rSeq.length; k++) {
      readIds[base + sLen + k] = BigInt(rSeq[k]);
      isRead[base + sLen + k] = 1.0;
      nodeValid[base + sLen + k] = 1.0;
    }
    const fBase = i * fDim;
    for (let f = 0; f < fDim; f++) {
      nodeFeats[fBase + f] = node.feats[f];
    }
  }

  return {
    input_ids: { type: "int64", data: inputIds, dims: [1, outSeqLen] },
    attention_mask: { type: "int64", data: attentionMask, dims: [1, outSeqLen] },
    surf_char_idx: { type: "int64", data: surfCharIdx, dims: [outNodes, outT] },
    is_surf: { type: "float32", data: isSurf, dims: [outNodes, outT] },
    read_ids: { type: "int64", data: readIds, dims: [outNodes, outT] },
    is_read: { type: "float32", data: isRead, dims: [outNodes, outT] },
    node_valid: { type: "float32", data: nodeValid, dims: [outNodes, outT] },
    node_feats: { type: "float32", data: nodeFeats, dims: [outNodes, fDim] },
  };
}

/**
 * Pack split encoder + length-bucketed scorer feeds for ~4.5x faster inference with exact parity.
 */
export function prepareSplitOnnxFeeds(
  text,
  lattice,
  charVocab,
  kanaVocab,
  { lexicalFeatDim = 8, padBuckets = false, skipForced = true } = {}
) {
  const tokToId = new Map(kanaVocab.id_to_token.map((t, i) => [t, i]));
  const encodeReading = (reading) => {
    if (!reading) return [kanaVocab.empty_id];
    const out = [];
    for (const ch of reading) {
      const id = tokToId.get(ch);
      out.push(id === undefined ? kanaVocab.unk_id : id);
    }
    return out;
  };

  const charIds = encodeChars(text, charVocab);
  const seqLen = charIds.length;
  const outSeqLen = padBuckets
    ? Math.max(seqLen, pickBucket(seqLen, [128, 256, 384, 512], 128))
    : seqLen;

  const padId = BigInt(charVocab.pad_id ?? 0);
  const inputIds = new BigInt64Array(outSeqLen).fill(padId);
  const attentionMask = new BigInt64Array(outSeqLen);
  for (let i = 0; i < seqLen; i++) {
    inputIds[i] = BigInt(charIds[i]);
    attentionMask[i] = 1n;
  }

  const encoderFeeds = {
    input_ids: { type: "int64", data: inputIds, dims: [1, outSeqLen] },
    attention_mask: { type: "int64", data: attentionMask, dims: [1, outSeqLen] },
  };

  const targetIds = skipForced
    ? findUnforcedNodeIndices(lattice)
    : lattice.nodes.map((nd) => nd.id);

  // Group unforced nodes by token length T = surfaceLen + readingLen.
  const tCaps = padBuckets ? [4, 8, 16, 24] : [3, 5, 8, 12];
  const groups = new Map();
  for (let i = 0; i < targetIds.length; i++) {
    const nid = targetIds[i];
    const node = lattice.nodes[nid];
    const sLen = node.end - node.start;
    const rSeq = encodeReading(node.reading);
    const t = sLen + rSeq.length;
    const key = padBuckets ? pickBucket(t, tCaps, 8) : pickBucket(t, tCaps, 64);
    let grp = groups.get(key);
    if (!grp) {
      grp = { cap: key, maxT: 0, items: [] };
      groups.set(key, grp);
    }
    if (t > grp.maxT) grp.maxT = t;
    grp.items.push([nid, node, sLen, rSeq]);
  }

  const fDim = lexicalFeatDim;
  const scorerBuckets = [];
  for (const grp of groups.values()) {
    const rawCount = grp.items.length;
    if (rawCount === 0) continue;
    const outNodes = padBuckets ? pickBucket(rawCount, [64, 128, 256, 512, 1024], 512) : rawCount;
    const outT = padBuckets ? grp.cap : grp.maxT;

    const surfCharIdx = new BigInt64Array(outNodes * outT);
    const isSurf = new Float32Array(outNodes * outT);
    const readIds = new BigInt64Array(outNodes * outT);
    const isRead = new Float32Array(outNodes * outT);
    const nodeValid = new Float32Array(outNodes * outT);
    const nodeFeats = new Float32Array(outNodes * fDim);
    const nodeIds = new Int32Array(rawCount);

    for (let i = 0; i < rawCount; i++) {
      const [nid, node, sLen, rSeq] = grp.items[i];
      nodeIds[i] = nid;
      const base = i * outT;
      for (let k = 0; k < sLen; k++) {
        surfCharIdx[base + k] = BigInt(node.start + k);
        isSurf[base + k] = 1.0;
        nodeValid[base + k] = 1.0;
      }
      for (let k = 0; k < rSeq.length; k++) {
        readIds[base + sLen + k] = BigInt(rSeq[k]);
        isRead[base + sLen + k] = 1.0;
        nodeValid[base + sLen + k] = 1.0;
      }
      const fBase = i * fDim;
      for (let f = 0; f < fDim; f++) {
        nodeFeats[fBase + f] = node.feats[f];
      }
    }

    scorerBuckets.push({
      nodeIds,
      rawCount,
      feeds: {
        surf_char_idx: { type: "int64", data: surfCharIdx, dims: [outNodes, outT] },
        is_surf: { type: "float32", data: isSurf, dims: [outNodes, outT] },
        read_ids: { type: "int64", data: readIds, dims: [outNodes, outT] },
        is_read: { type: "float32", data: isRead, dims: [outNodes, outT] },
        node_valid: { type: "float32", data: nodeValid, dims: [outNodes, outT] },
        node_feats: { type: "float32", data: nodeFeats, dims: [outNodes, fDim] },
      },
    });
  }

  return {
    numNodes: lattice.nodes.length,
    encoderFeeds,
    scorerBuckets,
  };
}

// ---------------------------------------------------------------------------
// Exact CRF Viterbi + Forward-Backward Marginals
// ---------------------------------------------------------------------------

const NEG_INF = -1e300;

function logSumExp(values) {
  let m = -Infinity;
  for (let i = 0; i < values.length; i++) {
    if (values[i] > m) m = values[i];
  }
  if (m <= NEG_INF * 0.5) return NEG_INF;
  let s = 0.0;
  for (let i = 0; i < values.length; i++) {
    if (values[i] > NEG_INF * 0.5) s += Math.exp(values[i] - m);
  }
  return m + Math.log(s);
}

export function unconstrainedAlphaBetaFO(scores, lattice, transitions) {
  const K = NUM_NODE_TYPES;
  const n = lattice.length;
  const tBos = transitions[K];
  const tEos = transitions[K + 1];

  const alpha = Array.from({ length: n + 1 }, () => new Float64Array(K).fill(NEG_INF));
  for (let pos = 1; pos <= n; pos++) {
    const incoming = lattice.byEnd[pos];
    const buckets = Array.from({ length: K }, () => []);
    for (let i = 0; i < incoming.length; i++) {
      const node = incoming[i];
      const c = node.nodeType;
      const ns = scores[node.id];
      if (node.start === 0) {
        buckets[c].push(tBos[c] + ns);
      } else {
        const aPrev = alpha[node.start];
        const terms = [];
        for (let p = 0; p < K; p++) {
          if (aPrev[p] > NEG_INF * 0.5) terms.push(aPrev[p] + transitions[p][c] + ns);
        }
        if (terms.length > 0) buckets[c].push(logSumExp(terms));
      }
    }
    for (let c = 0; c < K; c++) {
      if (buckets[c].length > 0) alpha[pos][c] = logSumExp(buckets[c]);
    }
  }
  const endTerms = [];
  for (let c = 0; c < K; c++) {
    if (alpha[n][c] > NEG_INF * 0.5) endTerms.push(alpha[n][c] + tEos[c]);
  }
  const logZ = logSumExp(endTerms);

  const beta = Array.from({ length: n + 1 }, () => new Float64Array(K).fill(NEG_INF));
  for (let c = 0; c < K; c++) beta[n][c] = tEos[c];
  for (let pos = n - 1; pos >= 1; pos--) {
    const outgoing = lattice.byStart[pos];
    const outInfo = [];
    for (let i = 0; i < outgoing.length; i++) {
      const node = outgoing[i];
      const nc = node.nodeType;
      if (beta[node.end][nc] > NEG_INF * 0.5) {
        outInfo.push([nc, scores[node.id] + beta[node.end][nc]]);
      }
    }
    if (outInfo.length > 0) {
      for (let prevC = 0; prevC < K; prevC++) {
        const tRow = transitions[prevC];
        const terms = new Array(outInfo.length);
        for (let j = 0; j < outInfo.length; j++) {
          terms[j] = tRow[outInfo[j][0]] + outInfo[j][1];
        }
        beta[pos][prevC] = logSumExp(terms);
      }
    }
  }
  return { logZ, alpha, beta };
}

/**
 * Exact float64 forward (alpha) and backward (beta) tables + logZ on *lattice*.
 */
export function unconstrainedAlphaBeta(scores, lattice) {
  const n = lattice.length;
  const alpha = new Float64Array(n + 1);
  for (let p = 1; p <= n; p++) {
    const incoming = lattice.byEnd[p];
    const terms = new Array(incoming.length);
    for (let i = 0; i < incoming.length; i++) {
      const node = incoming[i];
      terms[i] = alpha[node.start] + scores[node.id];
    }
    alpha[p] = logSumExp(terms);
  }
  const beta = new Float64Array(n + 1);
  for (let p = n - 1; p >= 0; p--) {
    const outgoing = lattice.byStart[p];
    const terms = new Array(outgoing.length);
    for (let i = 0; i < outgoing.length; i++) {
      const node = outgoing[i];
      terms[i] = scores[node.id] + beta[node.end];
    }
    beta[p] = logSumExp(terms);
  }
  return { logZ: alpha[n], alpha, beta };
}

/**
 * Exact Viterbi decoding + float64 forward-backward CRF posterior confidence.
 */
export function viterbiDecode(scores, lattice, transitions = null) {
  const n = lattice.length;
  const path = [];
  let totalScore;
  let logZ;

  if (!transitions) {
    const bestScore = new Float64Array(n + 1).fill(-1e30);
    const bestNode = new Array(n + 1).fill(null);
    bestScore[0] = 0.0;

    for (let pos = 1; pos <= n; pos++) {
      const incoming = lattice.byEnd[pos];
      for (let i = 0; i < incoming.length; i++) {
        const node = incoming[i];
        const cand = bestScore[node.start] + scores[node.id];
        if (cand > bestScore[pos]) {
          bestScore[pos] = cand;
          bestNode[pos] = node;
        }
      }
    }

    let pos = n;
    while (pos > 0) {
      const chosen = bestNode[pos];
      if (!chosen) throw new Error(`Disconnected lattice at position ${pos}`);
      path.push(chosen);
      pos = chosen.start;
    }
    path.reverse();

    ({ logZ } = unconstrainedAlphaBeta(scores, lattice));
    totalScore = bestScore[n];
  } else {
    const K = NUM_NODE_TYPES;
    const tBos = transitions[K];
    const tEos = transitions[K + 1];
    const bestSc = Array.from({ length: n + 1 }, () => new Float64Array(K).fill(NEG_INF));
    const bestNd = Array.from({ length: n + 1 }, () => new Array(K).fill(null));
    const bestPc = Array.from({ length: n + 1 }, () => new Int32Array(K).fill(-1));

    for (let pos = 1; pos <= n; pos++) {
      const incoming = lattice.byEnd[pos];
      for (let i = 0; i < incoming.length; i++) {
        const node = incoming[i];
        const c = node.nodeType;
        const ns = scores[node.id];
        if (node.start === 0) {
          const cand = tBos[c] + ns;
          if (cand > bestSc[pos][c]) {
            bestSc[pos][c] = cand;
            bestNd[pos][c] = node;
            bestPc[pos][c] = -1;
          }
        } else {
          const prevRow = bestSc[node.start];
          for (let prevC = 0; prevC < K; prevC++) {
            const ps = prevRow[prevC];
            if (ps <= NEG_INF * 0.5) continue;
            const cand = ps + transitions[prevC][c] + ns;
            if (cand > bestSc[pos][c]) {
              bestSc[pos][c] = cand;
              bestNd[pos][c] = node;
              bestPc[pos][c] = prevC;
            }
          }
        }
      }
    }

    totalScore = NEG_INF;
    let endC = -1;
    for (let c = 0; c < K; c++) {
      if (bestSc[n][c] > NEG_INF * 0.5) {
        const cand = bestSc[n][c] + tEos[c];
        if (cand > totalScore) {
          totalScore = cand;
          endC = c;
        }
      }
    }
    if (endC < 0) throw new Error("Disconnected lattice during first-order Viterbi backtrack");

    let pos = n;
    let curC = endC;
    while (pos > 0) {
      const chosen = bestNd[pos][curC];
      if (!chosen) throw new Error(`Disconnected lattice at position ${pos}`);
      const prevC = bestPc[pos][curC];
      path.push(chosen);
      pos = chosen.start;
      curC = prevC;
    }
    path.reverse();

    ({ logZ } = unconstrainedAlphaBetaFO(scores, lattice, transitions));
  }

  const confidence = Math.min(1.0, Math.max(0.0, Math.exp(Math.min(0.0, totalScore - logZ))));
  const reading = path.map((node) => node.reading).join("");

  return { nodes: path, reading, score: totalScore, logZ, confidence };
}

// ---------------------------------------------------------------------------
// Structured Per-Kanji Furigana Splitter & Span Confidence (parity with furigana.py)
// ---------------------------------------------------------------------------

const UNSPLITTABLE_DIGIT_JUKUJIKUN = new Set([
  "1日:ついたち",
  "2日:ふつか",
  "3日:みっか",
  "4日:よっか",
  "5日:いつか",
  "6日:むいか",
  "7日:なのか",
  "8日:ようか",
  "9日:ここのか",
  "10日:とおか",
  "14日:じゅうよっか",
  "20日:はつか",
  "24日:にじゅうよっか",
  "1人:ひとり",
  "2人:ふたり",
  "20歳:はたち",
  "20才:はたち",
]);

const ANCHOR_EQUIVALENTS = {
  は: ["は", "わ"],
  へ: ["へ", "え"],
  を: ["を", "お"],
  ヶ: ["か", "が", "け"],
  ヵ: ["か", "が"],
  ケ: ["け", "か", "が"],
};

function isUnsplittableDigitJukujikun(surface, hiraReading) {
  let asciiSurf = "";
  for (const ch of surface) {
    asciiSurf += isArabicDigit(ch) ? toAsciiDigit(ch) : ch;
  }
  return UNSPLITTABLE_DIGIT_JUKUJIKUN.has(`${asciiSurf}:${hiraReading}`);
}

function anchorCandidates(segment) {
  const choices = [];
  for (const ch of segment) {
    if (ANCHOR_EQUIVALENTS[ch]) {
      choices.push(ANCHOR_EQUIVALENTS[ch].map((opt, idx) => [opt, idx === 0 ? 0 : 1]));
    } else if (isKana(ch)) {
      choices.push([[kataToHira(ch), 0]]);
    } else if (ch === "ー") {
      choices.push([["ー", 0], ["あ", 1], ["い", 1], ["う", 1], ["え", 1], ["お", 1]]);
    } else {
      choices.push([["", 0]]);
    }
  }
  let results = [["", 0]];
  for (const opts of choices) {
    const nextRes = [];
    for (const [prefix, pCost] of results) {
      for (const [opt, oCost] of opts) {
        nextRes.push([prefix + opt, pCost + oCost]);
        if (nextRes.length >= 16) break;
      }
      if (nextRes.length >= 16) break;
    }
    results = nextRes;
  }
  return results;
}

const INVALID_KANJI_HEAD = new Set(["を", "っ", "ん", "ー"]);

function alignMixedSurface(surface, hiraReading) {
  const sChars = Array.from(surface);
  const rChars = Array.from(hiraReading);
  const pieces = [];
  let i = 0;
  while (i < sChars.length) {
    const flag = isKanji(sChars[i]);
    let j = i + 1;
    while (j < sChars.length && isKanji(sChars[j]) === flag) j++;
    pieces.push([flag, i, j, sChars.slice(i, j).join("")]);
    i = j;
  }

  const numP = pieces.length;
  const rLen = rChars.length;
  const memo = new Map();

  const solve = (pIdx, rIdx) => {
    const key = `${pIdx}:${rIdx}`;
    if (memo.has(key)) return memo.get(key);
    if (pIdx === numP) {
      const res = rIdx === rLen ? [0, []] : null;
      memo.set(key, res);
      return res;
    }
    const [isK, sStart, sEnd, sub] = pieces[pIdx];
    let best = null;

    if (!isK) {
      for (const [cand, aCost] of anchorCandidates(sub)) {
        const cChars = Array.from(cand);
        if (rIdx + cChars.length <= rLen) {
          let match = true;
          for (let k = 0; k < cChars.length; k++) {
            if (rChars[rIdx + k] !== cChars[k]) {
              match = false;
              break;
            }
          }
          if (match) {
            const rest = solve(pIdx + 1, rIdx + cChars.length);
            if (rest !== null) {
              const totalCost = aCost + rest[0];
              if (best === null || totalCost < best[0]) {
                best = [totalCost, [[sStart, sEnd, sub, null], ...rest[1]]];
              }
            }
          }
        }
      }
      memo.set(key, best);
      return best;
    }

    if (pIdx === numP - 1) {
      if (rIdx < rLen) {
        const subR = rChars.slice(rIdx).join("");
        const pen = INVALID_KANJI_HEAD.has(rChars[rIdx]) ? 2 : 0;
        const res = [pen, [[sStart, sEnd, sub, subR]]];
        memo.set(key, res);
        return res;
      }
      memo.set(key, null);
      return null;
    }

    for (let nextR = rIdx + 1; nextR <= rLen; nextR++) {
      const rest = solve(pIdx + 1, nextR);
      if (rest !== null) {
        const subR = rChars.slice(rIdx, nextR).join("");
        const pen = INVALID_KANJI_HEAD.has(rChars[rIdx]) ? 2 : 0;
        const totalCost = pen + rest[0];
        if (best === null || totalCost < best[0]) {
          best = [totalCost, [[sStart, sEnd, sub, subR], ...rest[1]]];
        }
      }
    }
    memo.set(key, best);
    return best;
  };

  const solved = solve(0, 0);
  return solved !== null ? solved[1] : null;
}

function parseUnitsEncoded(encoded) {
  const parts = encoded.split("|");
  const out = new Array(parts.length);
  for (let i = 0; i < parts.length; i++) {
    const tok = parts[i];
    const colon = tok.indexOf(":");
    out[i] = [tok.slice(0, colon), tok.slice(colon + 1)];
  }
  return out;
}

/**
 * Curated JmdictFurigana per-kanji splitter loaded from decompressed `furigana_splits.tsv`.
 */
export class FuriganaSplitter {
  constructor() {
    /** @type {Map<string, string | Array<[string, string]>>} */
    this.curated = new Map();
    /** @type {Map<string, string | Array<[string, string]>>} */
    this.curatedCanon = new Map();
    /** @type {Map<string, Set<string>>} */
    this.singleKanji = new Map();
    /** @type {Map<string, number>} */
    this.maxCuratedLen = new Map();
  }

  addCurated(surface, readingHira, units, overwrite = false) {
    if (!surface || !readingHira || !units || units.length === 0) return;
    const key = `${surface}\t${readingHira}`;
    if (overwrite || !this.curated.has(key)) this.curated.set(key, units);
    const canon = normalizeJkybKana(readingHira);
    if (canon) {
      const ckey = `${surface}\t${canon}`;
      if (overwrite || !this.curatedCanon.has(ckey)) this.curatedCanon.set(ckey, units);
    }
    const chars = Array.from(surface);
    const first = chars[0];
    const prev = this.maxCuratedLen.get(first) || 0;
    if (chars.length > prev) this.maxCuratedLen.set(first, chars.length);

    if (typeof units !== "string") {
      for (const [sub, rt] of units) {
        const subChars = Array.from(sub);
        if (subChars.length === 1 && isKanji(sub) && rt) {
          let bucket = this.singleKanji.get(sub);
          if (!bucket) {
            bucket = new Set();
            this.singleKanji.set(sub, bucket);
          }
          bucket.add(rt);
        }
      }
    }
  }

  static fromTsvText(tsvText) {
    const splitter = new FuriganaSplitter();
    const curated = splitter.curated;
    const maxLen = splitter.maxCuratedLen;
    const singleKanji = splitter.singleKanji;
    // Fast-path lazy load: store raw encoded split string; build `curatedCanon` lazily on miss.
    splitter._canonBuilt = false;

    const len = tsvText.length;
    let pos = 0;
    while (pos < len) {
      let nl = tsvText.indexOf("\n", pos);
      if (nl === -1) nl = len;
      if (nl > pos) {
        const t1 = tsvText.indexOf("\t", pos);
        if (t1 > pos && t1 < nl) {
          const t2 = tsvText.indexOf("\t", t1 + 1);
          if (t2 > t1 && t2 < nl) {
            if (tsvText.charCodeAt(pos) === 35 && tsvText.charCodeAt(pos + 1) === 83 && t1 === pos + 2) {
              // `#S\tkanji\tr1,r2,...`
              const kanji = tsvText.slice(t1 + 1, t2);
              const reads = tsvText.slice(t2 + 1, nl).split(",");
              let bucket = singleKanji.get(kanji);
              if (!bucket) {
                bucket = new Set(reads);
                singleKanji.set(kanji, bucket);
              } else {
                for (let k = 0; k < reads.length; k++) bucket.add(reads[k]);
              }
            } else {
              const key = tsvText.slice(pos, t2);
              if (!curated.has(key)) {
                curated.set(key, tsvText.slice(t2 + 1, nl));
                const surfLen = t1 - pos;
                const firstCp = tsvText.codePointAt(pos);
                const first = String.fromCodePoint(firstCp);
                const prev = maxLen.get(first) || 0;
                if (surfLen > prev) maxLen.set(first, surfLen);
              }
            }
          }
        }
      }
      pos = nl + 1;
    }
    return splitter;
  }

  _ensureCanonIndex() {
    if (this._canonBuilt) return;
    this._canonBuilt = true;
    const curatedCanon = this.curatedCanon;
    for (const [key, val] of this.curated.entries()) {
      const tab = key.indexOf("\t");
      const surf = key.slice(0, tab);
      const reading = key.slice(tab + 1);
      const canon = normalizeJkybKana(reading);
      if (canon) {
        const ckey = `${surf}\t${canon}`;
        if (!curatedCanon.has(ckey)) curatedCanon.set(ckey, val);
      }
    }
  }

  lookupCurated(surface, readingHira) {
    let hit = this.curated.get(`${surface}\t${readingHira}`);
    if (hit !== undefined) {
      return typeof hit === "string" ? parseUnitsEncoded(hit) : hit;
    }
    // Check if canonical lookup is needed (rare: only on long-vowel/rendaku spelling variant).
    if (
      readingHira.includes("ー") ||
      readingHira.includes("う") ||
      readingHira.includes("お") ||
      readingHira.includes("い") ||
      readingHira.includes("え") ||
      readingHira.includes("づ") ||
      readingHira.includes("ぢ") ||
      readingHira.includes("を")
    ) {
      this._ensureCanonIndex();
      const canon = normalizeJkybKana(readingHira);
      if (canon) {
        hit = this.curatedCanon.get(`${surface}\t${canon}`);
        if (hit !== undefined) {
          return typeof hit === "string" ? parseUnitsEncoded(hit) : hit;
        }
      }
    }
    return null;
  }

  _singleKanjiMatches(sChars, idx, candHira) {
    const ch = sChars[idx];
    const bucket = this.singleKanji.get(ch);
    if (bucket && bucket.has(candHira)) return true;
    if (ch === "々" && idx > 0 && isKanji(sChars[idx - 1])) {
      const prevBucket = this.singleKanji.get(sChars[idx - 1]);
      if (prevBucket) {
        const candKata = hiraToKata(candHira);
        for (const base of prevBucket) {
          if (rendakuVariants(hiraToKata(base)).includes(candKata)) return true;
        }
      }
    }
    return false;
  }

  splitKanjiRun(surface, readingHira) {
    const sChars = Array.from(surface);
    if (sChars.length === 0) return [];
    if (sChars.length === 1) return [[surface, readingHira]];

    const direct = this.lookupCurated(surface, readingHira);
    if (direct !== null) return direct.map(([u, r]) => [u, r]);

    const n = sChars.length;
    const rChars = Array.from(readingHira);
    const m = rChars.length;
    const dp = new Map();
    dp.set("0:0", [0.0, []]);

    for (let i = 0; i < n; i++) {
      const maxCLen = this.maxCuratedLen.get(sChars[i]) || 0;
      const reachableJs = [];
      for (const k of dp.keys()) {
        const sep = k.indexOf(":");
        if (Number(k.slice(0, sep)) === i) reachableJs.push(Number(k.slice(sep + 1)));
      }
      for (const j of reachableJs) {
        const [baseCost, baseUnits] = dp.get(`${i}:${j}`);
        if (maxCLen >= 2) {
          const hiI = Math.min(n, i + maxCLen);
          for (let i2 = i + 2; i2 <= hiI; i2++) {
            const sub = sChars.slice(i, i2).join("");
            const maxJ2 = Math.min(m, j + (i2 - i) * 6);
            for (let j2 = j + 1; j2 <= maxJ2; j2++) {
              const subR = rChars.slice(j, j2).join("");
              const hit = this.lookupCurated(sub, subR);
              if (hit !== null) {
                const newCost = baseCost + 0.5;
                const state = `${i2}:${j2}`;
                const prev = dp.get(state);
                if (!prev || newCost < prev[0]) {
                  dp.set(state, [newCost, [...baseUnits, ...hit]]);
                }
              }
            }
          }
        }
        const maxJ2 = Math.min(m, j + 6);
        for (let j2 = j + 1; j2 <= maxJ2; j2++) {
          const subR = rChars.slice(j, j2).join("");
          if (this._singleKanjiMatches(sChars, i, subR)) {
            const newCost = baseCost + 1.0;
            const state = `${i + 1}:${j2}`;
            const prev = dp.get(state);
            if (!prev || newCost < prev[0]) {
              dp.set(state, [newCost, [...baseUnits, [sChars[i], subR]]]);
            }
          }
        }
      }
    }

    const goal = dp.get(`${n}:${m}`);
    if (goal) return goal[1];
    return [[surface, readingHira]];
  }

  extractNodeKanjiUnits(node, { numeralMode = "all" } = {}) {
    const surface = node.surface;
    const sChars = Array.from(surface);
    const hasKanji = sChars.some((ch) => isKanji(ch));
    if (!hasKanji) {
      if (numeralMode === "all" && sChars.some((ch) => isArabicDigit(ch))) {
        const rawHira = kataToHira(node.reading);
        let kStart = sChars.length;
        while (kStart > 0 && (isKana(sChars[kStart - 1]) || sChars[kStart - 1] === "ー")) {
          kStart--;
        }
        if (kStart > 0 && kStart < sChars.length) {
          const suffixHira = kataToHira(sChars.slice(kStart).join(""));
          if (rawHira.endsWith(suffixHira) && rawHira.length > suffixHira.length) {
            const numHira = normalizeBaselineReading(
              rawHira.slice(0, rawHira.length - suffixHira.length)
            );
            if (numHira && Array.from(numHira).some((ch) => isKana(ch))) {
              return [
                [node.start, node.start + kStart, sChars.slice(0, kStart).join(""), numHira],
              ];
            }
          }
        }
        const hira = normalizeBaselineReading(node.reading);
        if (hira && Array.from(hira).some((ch) => isKana(ch))) {
          return [[node.start, node.end, surface, hira]];
        }
      }
      return [];
    }

    const hira = normalizeBaselineReading(node.reading);
    if (!hira) return [];

    if (isArabicDigit(sChars[0])) {
      if (
        numeralMode === "all" ||
        numeralMode === "counters" ||
        isUnsplittableDigitJukujikun(surface, hira)
      ) {
        return [[node.start, node.end, surface, hira]];
      }
      const counterR = stripSplittableCounterReading(surface, hira);
      if (counterR !== null) {
        let dEnd = 0;
        while (
          dEnd < sChars.length &&
          (isArabicDigit(sChars[dEnd]) ||
            sChars[dEnd] === "," ||
            sChars[dEnd] === "，" ||
            sChars[dEnd] === "、" ||
            sChars[dEnd] === "." ||
            sChars[dEnd] === "．")
        ) {
          dEnd++;
        }
        const counterChars = sChars.slice(dEnd);
        const counterSurf = counterChars.join("");
        if (counterChars.every((ch) => isKanji(ch))) {
          const units = this.splitKanjiRun(counterSurf, counterR);
          const outC = [];
          let curC = node.start + dEnd;
          for (const [sub, rt] of units) {
            const uLen = Array.from(sub).length;
            outC.push([curC, curC + uLen, sub, rt]);
            curC += uLen;
          }
          return outC;
        }
        const alignedC = alignMixedSurface(counterSurf, counterR);
        if (alignedC !== null) {
          const outC = [];
          for (const [relS, , sub, subR] of alignedC) {
            if (subR === null) continue;
            const subUnits = this.splitKanjiRun(sub, subR);
            let curC = node.start + dEnd + relS;
            for (const [uSurf, uRt] of subUnits) {
              const uLen = Array.from(uSurf).length;
              outC.push([curC, curC + uLen, uSurf, uRt]);
              curC += uLen;
            }
          }
          return outC;
        }
      }
    }

    if (sChars.every((ch) => isKanji(ch))) {
      const units = this.splitKanjiRun(surface, hira);
      const out = [];
      let cursor = node.start;
      for (const [sub, rt] of units) {
        const uLen = Array.from(sub).length;
        out.push([cursor, cursor + uLen, sub, rt]);
        cursor += uLen;
      }
      return out;
    }

    const aligned = alignMixedSurface(surface, hira);
    if (aligned !== null) {
      const out = [];
      for (const [relS, , sub, subR] of aligned) {
        if (subR === null) continue;
        const subUnits = this.splitKanjiRun(sub, subR);
        let cursor = node.start + relS;
        for (const [uSurf, uRt] of subUnits) {
          const uLen = Array.from(uSurf).length;
          out.push([cursor, cursor + uLen, uSurf, uRt]);
          cursor += uLen;
        }
      }
      return out;
    }

    const kRuns = extractKanjiRuns(sChars);
    if (kRuns.length === 1) {
      const kr = kRuns[0];
      return [[node.start + kr.start, node.start + kr.end, kr.surface, hira]];
    }
    const out = [];
    for (let idx = 0; idx < kRuns.length; idx++) {
      const kr = kRuns[idx];
      const rPart = idx === 0 ? hira : Array.from(hira).slice(-1).join("");
      out.push([node.start + kr.start, node.start + kr.end, kr.surface, rPart]);
    }
    return out;
  }
}

function localNbestPaths(lattice, scores, bStart, bEnd, beamK = 24, transitions = null) {
  const spanLen = bEnd - bStart;
  const beam = Array.from({ length: spanLen + 1 }, () => []);
  beam[0] = [[0.0, []]];

  for (let pos = bStart + 1; pos <= bEnd; pos++) {
    const cands = [];
    for (const node of lattice.byEnd[pos]) {
      if (node.start < bStart) continue;
      const prevList = beam[node.start - bStart];
      if (prevList.length === 0) continue;
      const ns = scores[node.id];
      const nc = node.nodeType;
      for (const [ps, pnodes] of prevList) {
        const tr =
          transitions && pnodes.length > 0
            ? transitions[pnodes[pnodes.length - 1].nodeType][nc]
            : 0.0;
        cands.push([ps + tr + ns, [...pnodes, node]]);
      }
    }
    cands.sort((a, b) => b[0] - a[0]);
    beam[pos - bStart] = cands.slice(0, beamK);
  }
  return beam[spanLen];
}

function foPrefixScore(startPos, firstType, alphaFO, transitions) {
  const K = NUM_NODE_TYPES;
  if (startPos === 0) return transitions[K][firstType];
  const aRow = alphaFO[startPos];
  const terms = [];
  for (let p = 0; p < K; p++) {
    if (aRow[p] > NEG_INF * 0.5) terms.push(aRow[p] + transitions[p][firstType]);
  }
  return terms.length > 0 ? logSumExp(terms) : NEG_INF;
}

function projectNodesReadingForSpan(nodes, spanStart, spanEnd, splitter, numeralMode = "all") {
  const parts = [];
  let coveredEnd = spanStart;
  for (const node of nodes) {
    if (node.end <= spanStart || node.start >= spanEnd) continue;
    for (const [uS, uE, , uRt] of splitter.extractNodeKanjiUnits(node, { numeralMode })) {
      if (uS >= spanStart && uE <= spanEnd) {
        parts.push(uRt);
        if (uE > coveredEnd) coveredEnd = uE;
      }
    }
  }
  if (parts.length === 0 || coveredEnd < spanEnd) return null;
  return parts.join("");
}

function computeSpanConfidenceAndAlts(
  runStart,
  runEnd,
  chosenReading,
  decodedNodes,
  lattice,
  scores,
  logZ,
  alpha,
  beta,
  splitter,
  topKAlternatives = 3,
  minAltProb = 1e-4,
  transitions = null,
  numeralMode = "all"
) {
  const covering = decodedNodes.filter((n) => n.end > runStart && n.start < runEnd);
  if (covering.length === 0) return [0.0, topKAlternatives > 0 ? [] : null];

  const bStart = covering[0].start;
  const bEnd = covering[covering.length - 1].end;
  const probByReading = new Map();

  for (const [localScore, pathNodes] of localNbestPaths(
    lattice,
    scores,
    bStart,
    bEnd,
    24,
    transitions
  )) {
    if (pathNodes.length === 0) continue;
    let logP;
    if (!transitions) {
      logP = alpha[bStart] + localScore + beta[bEnd] - logZ;
    } else {
      const left = foPrefixScore(bStart, pathNodes[0].nodeType, alpha, transitions);
      const right = beta[bEnd][pathNodes[pathNodes.length - 1].nodeType];
      logP = left + localScore + right - logZ;
    }
    if (logP < -20.0) continue;
    const prob = Math.exp(Math.min(0.0, logP));
    const proj = projectNodesReadingForSpan(pathNodes, runStart, runEnd, splitter, numeralMode);
    if (proj) probByReading.set(proj, (probByReading.get(proj) || 0.0) + prob);
  }

  for (const node of lattice.nodes) {
    if (node.start <= runStart && node.end >= runEnd) {
      if (node.start < bStart || node.end > bEnd) {
        let logP;
        if (!transitions) {
          logP = alpha[node.start] + scores[node.id] + beta[node.end] - logZ;
        } else {
          const left = foPrefixScore(node.start, node.nodeType, alpha, transitions);
          const right = beta[node.end][node.nodeType];
          logP = left + scores[node.id] + right - logZ;
        }
        if (logP < -12.0) continue;
        const prob = Math.exp(Math.min(0.0, logP));
        const proj = projectNodesReadingForSpan([node], runStart, runEnd, splitter, numeralMode);
        if (proj) probByReading.set(proj, (probByReading.get(proj) || 0.0) + prob);
      }
    }
  }

  const conf = Math.min(1.0, Math.max(0.0, probByReading.get(chosenReading) || 0.0));
  if (topKAlternatives <= 0) return [conf, null];

  const alts = Array.from(probByReading.entries())
    .filter(([r, p]) => r !== chosenReading && p >= minAltProb)
    .sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))
    .slice(0, topKAlternatives)
    .map(([r, p]) => [r, Math.min(1.0, p)]);

  return [conf, alts];
}

/**
 * Convert a Viterbi `decoded` path into structured furigana runs matching Python.
 */
export function decodedPathToFurigana(
  text,
  decoded,
  splitter,
  {
    scores = null,
    lattice = null,
    topKAlternatives = 3,
    transitions = null,
    numeralMode = "all",
  } = {}
) {
  const chars = Array.from(text);
  const kanjiRuns = extractKanjiRuns(chars);
  if (numeralMode === "jukujikun_only" && kanjiRuns.length === 0) return { text, runs: [] };

  const rawUnits = [];
  for (const node of decoded.nodes) {
    for (const u of splitter.extractNodeKanjiUnits(node, { numeralMode })) rawUnits.push(u);
  }
  rawUnits.sort((a, b) => a[0] - b[0] || a[1] - b[1]);

  if (rawUnits.length === 0 && kanjiRuns.length === 0) return { text, runs: [] };

  const fb =
    scores && lattice
      ? transitions
        ? unconstrainedAlphaBetaFO(scores, lattice, transitions)
        : unconstrainedAlphaBeta(scores, lattice)
      : null;

  const spanGroups = [];
  if (numeralMode === "jukujikun_only") {
    for (const kRun of kanjiRuns) {
      const matched = rawUnits
        .filter(
          (u) =>
            (u[0] < kRun.end && u[1] > kRun.start) ||
            (u[1] === kRun.end &&
              u[0] < kRun.start &&
              chars.slice(u[0], kRun.start).every((ch) => isArabicDigit(ch)))
        )
        .sort((a, b) => a[0] - b[0]);

      let spanStart = kRun.start;
      if (
        matched.length > 0 &&
        matched[0][0] < kRun.start &&
        chars.slice(matched[0][0], kRun.start).every((ch) => isArabicDigit(ch))
      ) {
        spanStart = matched[0][0];
      }
      spanGroups.push([spanStart, kRun.end, matched]);
    }
  } else {
    for (const u of rawUnits) {
      if (spanGroups.length > 0 && u[0] === spanGroups[spanGroups.length - 1][1]) {
        const last = spanGroups[spanGroups.length - 1];
        last[2].push(u);
        last[1] = u[1];
      } else if (spanGroups.length === 0 || u[0] >= spanGroups[spanGroups.length - 1][1]) {
        spanGroups.push([u[0], u[1], [u]]);
      }
    }
    for (const kRun of kanjiRuns) {
      const covered = spanGroups.some(([gS, gE]) => gS <= kRun.start && gE >= kRun.end);
      if (!covered) {
        const overlapped = rawUnits.filter((u) => u[0] < kRun.end && u[1] > kRun.start);
        spanGroups.push([kRun.start, kRun.end, overlapped]);
      }
    }
    spanGroups.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  }

  const predRuns = [];
  for (const [spanStart, spanEnd, matched] of spanGroups) {
    const spanChars = chars.slice(spanStart, spanEnd);
    const spanSurface = spanChars.join("");
    let units = matched.map((u) => [u[2], u[3]]);

    const joinedSurf = units.map(([sub]) => sub).join("");
    const pureKanji = spanChars.every((ch) => isKanji(ch));
    if (joinedSurf === spanSurface && units.length > 0) {
      if (pureKanji && spanChars.length >= 2) {
        const fullHira = units.map(([, rt]) => rt).join("");
        const curatedFull = splitter.lookupCurated(spanSurface, fullHira);
        if (curatedFull !== null) units = curatedFull.map(([u, r]) => [u, r]);
      }
    } else {
      const fallbackHira =
        decoded.nodes
          .filter((n) => n.end > spanStart && n.start < spanEnd && n.reading)
          .map((n) => normalizeBaselineReading(n.reading))
          .join("") || "・";
      units = pureKanji
        ? splitter.splitKanjiRun(spanSurface, fallbackHira)
        : [[spanSurface, fallbackHira]];
    }

    const chosenReading = units.map(([, rt]) => rt).join("");
    let confidence = decoded.confidence;
    let alternatives = null;
    if (fb !== null && scores && lattice) {
      [confidence, alternatives] = computeSpanConfidenceAndAlts(
        spanStart,
        spanEnd,
        chosenReading,
        decoded.nodes,
        lattice,
        scores,
        fb.logZ,
        fb.alpha,
        fb.beta,
        splitter,
        topKAlternatives,
        1e-4,
        transitions,
        numeralMode
      );
    }

    predRuns.push({
      start: spanStart,
      end: spanEnd,
      surface: spanSurface,
      reading: chosenReading,
      units,
      confidence,
      alternatives,
    });
  }

  return { text, runs: predRuns };
}

/**
 * Format structured furigana runs into canonical F-10/F-11 bracketed notation:
 * e.g. `今日=きょう 東京都庁=とう.きょう.と.ちょう` or `[梅雨]前線=つゆ.ぜん.せん`.
 */
export function formatBracketed(furiganaRecord) {
  return furiganaRecord.runs
    .map((run) => {
      if (run.units.length === 1) {
        return `${run.units[0][0]}=${run.units[0][1]}`;
      }
      const lhs = run.units
        .map(([sub]) => (Array.from(sub).length > 1 ? `[${sub}]` : sub))
        .join("");
      const rhs = run.units.map(([, rt]) => rt).join(".");
      return `${lhs}=${rhs}`;
    })
    .join(" ");
}

function escapeHtml(s) {
  return s
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

/**
 * Format structured furigana runs into interactive HTML `<ruby>` markup with confidence metadata.
 */
export function formatHtmlRuby(furiganaRecord) {
  const chars = Array.from(furiganaRecord.text);
  const parts = [];
  let cursor = 0;
  for (const run of furiganaRecord.runs) {
    if (run.start > cursor) parts.push(escapeHtml(chars.slice(cursor, run.start).join("")));
    const altStr =
      run.alternatives && run.alternatives.length > 0
        ? " | alt: " + run.alternatives.map(([r, p]) => `${r} (${(p * 100).toFixed(1)}%)`).join(", ")
        : "";
    const title = `p=${(run.confidence * 100).toFixed(1)}%${altStr}`;
    const lowClass = run.confidence < 0.7 ? " class=\"ja-furigana-low\"" : "";
    const inner = run.units
      .map(([sub, rt]) => `${escapeHtml(sub)}<rt>${escapeHtml(rt)}</rt>`)
      .join("");
    parts.push(`<ruby${lowClass} title="${escapeHtml(title)}">${inner}</ruby>`);
    cursor = run.end;
  }
  if (cursor < chars.length) parts.push(escapeHtml(chars.slice(cursor).join("")));
  return parts.join("");
}

/**
 * Run one window (<= 510 chars) through an ONNX Runtime session (browser `onnxruntime-web` or Node).
 */
export async function runFuriganaSession(
  ort,
  session,
  text,
  lexicon,
  charVocab,
  kanaVocab,
  splitter = null,
  {
    lexicalFeatDim = 6,
    transitions = null,
    numeralMode = "all",
    padBuckets = false,
    runFeedsFn = null,
    runSplitFeedsFn = null,
    prune = false,
    skipForced = true,
  } = {}
) {
  let lattice = buildLattice(text, lexicon);
  if (prune) {
    lattice = pruneLattice(lattice, lexicon);
  }
  const isSplitSession = Boolean(
    runSplitFeedsFn || (session && session.encoderSession && session.scorerSession)
  );
  let scores;
  let onnxMs = 0;

  if (isSplitSession) {
    const splitPack = prepareSplitOnnxFeeds(text, lattice, charVocab, kanaVocab, {
      lexicalFeatDim,
      padBuckets,
      skipForced,
    });
    const tOnnx0 = performance.now();
    if (splitPack.scorerBuckets.length === 0) {
      scores = new Float32Array(splitPack.numNodes);
    } else if (runSplitFeedsFn) {
      scores = await runSplitFeedsFn(splitPack);
    } else {
      const encFeeds = {};
      for (const [name, spec] of Object.entries(splitPack.encoderFeeds)) {
        encFeeds[name] = new ort.Tensor(spec.type, spec.data, spec.dims);
      }
      const encOut = await session.encoderSession.run(encFeeds);
      const memory = encOut.memory;
      const memBias = encOut.mem_bias;
      scores = new Float32Array(splitPack.numNodes);
      for (const bucket of splitPack.scorerBuckets) {
        const scrFeeds = { memory, mem_bias: memBias };
        for (const [name, spec] of Object.entries(bucket.feeds)) {
          scrFeeds[name] = new ort.Tensor(spec.type, spec.data, spec.dims);
        }
        const out = await session.scorerSession.run(scrFeeds);
        const raw = out.node_scores.data;
        const ids = bucket.nodeIds;
        for (let i = 0; i < bucket.rawCount; i++) {
          scores[ids[i]] = raw[i];
        }
      }
    }
    onnxMs = performance.now() - tOnnx0;
  } else {
    const rawFeeds = prepareOnnxFeeds(text, lattice, charVocab, kanaVocab, {
      lexicalFeatDim,
      padBuckets,
    });
    const tOnnx0 = performance.now();
    let rawScores;
    if (runFeedsFn) {
      rawScores = await runFeedsFn(rawFeeds);
    } else {
      const allowed = session.inputNames ? new Set(session.inputNames) : null;
      const feeds = {};
      for (const [name, spec] of Object.entries(rawFeeds)) {
        if (allowed && !allowed.has(name)) continue;
        feeds[name] = new ort.Tensor(spec.type, spec.data, spec.dims);
      }
      const outputs = await session.run(feeds);
      rawScores = outputs.node_scores.data;
    }
    onnxMs = performance.now() - tOnnx0;
    scores =
      rawScores.length > lattice.nodes.length
        ? rawScores.subarray(0, lattice.nodes.length)
        : rawScores;
  }

  const decoded = viterbiDecode(scores, lattice, transitions);
  if (!splitter) return { ...decoded, onnxMs };
  const furigana = decodedPathToFurigana(text, decoded, splitter, {
    scores,
    lattice,
    transitions,
    numeralMode,
  });
  return { ...decoded, furigana, onnxMs };
}

// ---------------------------------------------------------------------------
// Long-Document Sentence-Boundary Chunking (D-1 / D-2, parity with chunking.py)
// ---------------------------------------------------------------------------

const SENT_ENDS = new Set(["。", "！", "？", "!", "?", "\n"]);
const CLOSING_QUOTES = new Set(["」", "』", "）", ")", "】", "》", '"', "'"]);
const CLAUSE_BREAKS = new Set(["、", "，", ",", " ", "　", "・", "；", ";"]);

function splitSentenceSpans(chars) {
  const n = chars.length;
  if (n === 0) return [];
  const spans = [];
  let start = 0;
  let i = 0;
  while (i < n) {
    const ch = chars[i];
    if (SENT_ENDS.has(ch)) {
      let end = i + 1;
      if (ch === "\n") {
        while (end < n && chars[end] === "\n") end++;
      } else {
        while (end < n && CLOSING_QUOTES.has(chars[end])) end++;
      }
      spans.push([start, end]);
      start = end;
      i = end;
    } else {
      i++;
    }
  }
  if (start < n) spans.push([start, n]);
  return spans;
}

function subsplitLongSpan(chars, start, end, maxLen) {
  const out = [];
  let cur = start;
  while (end - cur > maxLen) {
    const limit = cur + maxLen;
    const minPos = cur + Math.max(1, Math.floor(maxLen / 2));
    let splitAt = -1;
    for (let pos = limit - 1; pos >= minPos; pos--) {
      if (CLAUSE_BREAKS.has(chars[pos])) {
        splitAt = pos + 1;
        break;
      }
    }
    if (splitAt === -1) {
      splitAt = limit;
      while (
        splitAt > minPos &&
        ((isKanji(chars[splitAt - 1]) && isKanji(chars[splitAt])) ||
          (isArabicDigit(chars[splitAt - 1]) && isArabicDigit(chars[splitAt])) ||
          (isArabicDigit(chars[splitAt - 1]) && isKanji(chars[splitAt])))
      ) {
        splitAt--;
      }
      if (splitAt <= cur) splitAt = limit;
    }
    out.push([cur, splitAt]);
    cur = splitAt;
  }
  if (cur < end) out.push([cur, end]);
  return out;
}

/**
 * Partition arbitrary-length text into <= `maxChars` windows with left discourse context (D-1/D-2).
 */
export function chunkTextForInference(text, { maxChars = 480, contextChars = 120 } = {}) {
  if (maxChars < 16) throw new Error("maxChars must be >= 16");
  const effectiveCtx = Math.min(Math.max(0, contextChars), Math.floor(maxChars / 2));
  const chars = Array.from(text);
  const n = chars.length;
  if (n === 0) return [];
  if (n <= maxChars) {
    return [{ windowStart: 0, windowEnd: n, keepStart: 0, keepEnd: n, text }];
  }

  const maxPayload = Math.max(16, maxChars - effectiveCtx);
  const rawSpans = splitSentenceSpans(chars);
  const spans = [];
  for (const [s, e] of rawSpans) {
    if (e - s > maxPayload) {
      for (const sub of subsplitLongSpan(chars, s, e, maxPayload)) spans.push(sub);
    } else {
      spans.push([s, e]);
    }
  }

  const chunks = [];
  let idx = 0;
  while (idx < spans.length) {
    const keepStart = spans[idx][0];
    let windowStart = keepStart;
    if (effectiveCtx > 0 && idx > 0) {
      let back = idx - 1;
      while (back >= 0 && keepStart - spans[back][0] <= effectiveCtx) {
        windowStart = spans[back][0];
        back--;
      }
    }
    let keepEnd = spans[idx][1];
    idx++;
    while (idx < spans.length && spans[idx][1] - windowStart <= maxChars) {
      keepEnd = spans[idx][1];
      idx++;
    }
    chunks.push({
      windowStart,
      windowEnd: keepEnd,
      keepStart,
      keepEnd,
      text: chars.slice(windowStart, keepEnd).join(""),
    });
  }
  return chunks;
}

function isHiraganaGloss(str) {
  if (!str) return false;
  for (const ch of str) {
    const cp = ch.codePointAt(0);
    if (!((cp >= 0x3041 && cp <= 0x3096) || ch === "ー")) return false;
  }
  return true;
}

export function extractParentheticalGlosses(fullText) {
  const chars = Array.from(fullText);
  const n = chars.length;
  const found = new Map();
  let i = 0;
  while (i < n) {
    const ch = chars[i];
    if ((ch === "（" || ch === "(") && i > 0 && isKanji(chars[i - 1])) {
      const closeCh = ch === "（" ? "）" : ")";
      let closeIdx = -1;
      const limit = Math.min(n, i + 26);
      for (let j = i + 1; j < limit; j++) {
        if (chars[j] === closeCh) {
          closeIdx = j;
          break;
        }
      }
      if (closeIdx !== -1) {
        const gloss = chars.slice(i + 1, closeIdx).join("");
        if (isHiraganaGloss(gloss)) {
          let kStart = i - 1;
          while (kStart > 0 && isKanji(chars[kStart - 1])) kStart--;
          const surfLen = i - kStart;
          const glossLen = closeIdx - (i + 1);
          if (surfLen >= 1 && surfLen <= 8 && glossLen >= surfLen && glossLen <= 4 * surfLen) {
            const surf = chars.slice(kStart, i).join("");
            if (!found.has(surf)) found.set(surf, new Set());
            found.get(surf).add(gloss);
          }
          i = closeIdx + 1;
          continue;
        }
      }
    }
    i++;
  }
  const out = new Map();
  for (const [surf, gs] of found.entries()) {
    if (gs.size === 1) out.set(surf, Array.from(gs)[0]);
  }
  return out;
}

export function applyDocumentConsistency(
  furigana,
  splitter = null,
  { anchorConfThreshold = 0.92, uncertainConfThreshold = 0.72, minAltProb = 0.2 } = {}
) {
  if (!furigana || !furigana.runs || furigana.runs.length === 0) return furigana;
  const fullText = furigana.text || "";
  const chars = Array.from(fullText);
  const explicitGloss = extractParentheticalGlosses(fullText);

  const seenAnchors = new Map();
  let changed = false;
  const updatedRuns = furigana.runs.map((run) => {
    const surf = run.surface;
    const sChars = Array.from(surf);
    const isMultiKanji = sChars.length >= 2 && sChars.every((c) => isKanji(c));
    const curReading = run.units.map((u) => u[1]).join("");
    const conf = typeof run.confidence === "number" ? run.confidence : 1.0;
    const alts = Array.isArray(run.alternatives) ? run.alternatives : [];
    const altMap = new Map(alts);

    let promotedR = null;
    let newConf = conf;

    const gloss = explicitGloss.get(surf);
    if (gloss !== undefined && gloss !== curReading) {
      const tail = chars.slice(run.end, run.end + Array.from(gloss).length + 2).join("");
      const directFollow = tail === `（${gloss}）` || tail === `(${gloss})`;
      if (directFollow) {
        promotedR = gloss;
        newConf = 0.99;
      } else {
        const maxOverrideConf = sChars.length >= 2 ? 0.995 : 0.85;
        const minGlossAlt = sChars.length >= 2 ? 0.005 : 0.05;
        if (conf < maxOverrideConf && (altMap.get(gloss) || 0) >= minGlossAlt) {
          promotedR = gloss;
          const pAlt = altMap.get(gloss);
          newConf = Math.min(0.95, (pAlt * 0.98) / (pAlt * 0.98 + conf * 0.02));
        }
      }
    }

    if (promotedR === null && isMultiKanji && conf < uncertainConfThreshold) {
      const priorSet = seenAnchors.get(surf);
      if (priorSet && priorSet.size === 1) {
        const bestR = Array.from(priorSet)[0];
        if (bestR !== curReading) {
          const pAlt = altMap.get(bestR) || 0;
          if (pAlt >= minAltProb) {
            promotedR = bestR;
            newConf = Math.min(0.9, (pAlt * 0.9) / (pAlt * 0.9 + conf * 0.1));
          }
        }
      }
    }

    let finalRun = run;
    let finalReading = curReading;
    let finalConf = conf;
    if (promotedR !== null) {
      changed = true;
      const newAlts = alts.filter(([r]) => r !== promotedR);
      newAlts.push([curReading, conf]);
      newAlts.sort((a, b) => b[1] - a[1]);
      const newUnits = splitter ? splitter.splitKanjiRun(surf, promotedR) : [[surf, promotedR]];
      finalRun = {
        ...run,
        reading: promotedR,
        units: newUnits,
        confidence: newConf,
        alternatives: newAlts.slice(0, alts.length > 0 ? alts.length : 3),
      };
      finalReading = promotedR;
      finalConf = newConf;
    }

    if (isMultiKanji && finalConf >= anchorConfThreshold) {
      if (!seenAnchors.has(surf)) seenAnchors.set(surf, new Set());
      seenAnchors.get(surf).add(finalReading);
    }

    return finalRun;
  });

  if (!changed) return furigana;
  return { ...furigana, runs: updatedRuns };
}

/**
 * Annotate an arbitrary-length Japanese document (>512 chars supported via D-1/D-2 chunking).
 */
export async function runFuriganaDocument(
  ort,
  session,
  text,
  lexicon,
  charVocab,
  kanaVocab,
  splitter,
  {
    maxChars = 480,
    contextChars = 120,
    documentConsistency = true,
    lexicalFeatDim = 6,
    transitions = null,
    numeralMode = "all",
    padBuckets = false,
    runFeedsFn = null,
    runSplitFeedsFn = null,
    prune = false,
    skipForced = true,
  } = {}
) {
  const chunks = chunkTextForInference(text, { maxChars, contextChars });
  if (chunks.length === 0) {
    return { chunks: 0, furigana: { text, runs: [] }, meanConfidence: 1.0, onnxMs: 0 };
  }
  if (chunks.length === 1) {
    const res = await runFuriganaSession(
      ort,
      session,
      text,
      lexicon,
      charVocab,
      kanaVocab,
      splitter,
      {
        lexicalFeatDim,
        transitions,
        numeralMode,
        padBuckets,
        runFeedsFn,
        runSplitFeedsFn,
        prune,
        skipForced,
      }
    );
    const furi = documentConsistency
      ? applyDocumentConsistency(res.furigana, splitter)
      : res.furigana;
    return {
      chunks: 1,
      furigana: furi,
      reading: res.reading,
      confidence: res.confidence,
      onnxMs: res.onnxMs || 0,
    };
  }

  const mergedRuns = [];
  let totalOnnxMs = 0;
  for (const chunk of chunks) {
    const res = await runFuriganaSession(
      ort,
      session,
      chunk.text,
      lexicon,
      charVocab,
      kanaVocab,
      splitter,
      {
        lexicalFeatDim,
        transitions,
        numeralMode,
        padBuckets,
        runFeedsFn,
        runSplitFeedsFn,
        prune,
        skipForced,
      }
    );
    totalOnnxMs += res.onnxMs || 0;
    const relKeepStart = chunk.keepStart - chunk.windowStart;
    const relKeepEnd = chunk.keepEnd - chunk.windowStart;
    for (const run of res.furigana.runs) {
      if (run.start >= relKeepStart && run.end <= relKeepEnd) {
        mergedRuns.push({
          ...run,
          start: chunk.windowStart + run.start,
          end: chunk.windowStart + run.end,
        });
      }
    }
  }
  const rawFuri = { text, runs: mergedRuns };
  const finalFuri = documentConsistency
    ? applyDocumentConsistency(rawFuri, splitter)
    : rawFuri;
  const confSum = finalFuri.runs.reduce((acc, r) => acc + (r.confidence ?? 1.0), 0);
  return {
    chunks: chunks.length,
    furigana: finalFuri,
    confidence: finalFuri.runs.length > 0 ? confSum / finalFuri.runs.length : 1.0,
    onnxMs: totalOnnxMs,
  };
}
