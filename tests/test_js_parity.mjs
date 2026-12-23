import assert from "node:assert/strict";
import {
  FuriganaSplitter,
  Lexicon,
  buildLattice,
  findUnforcedNodeIndices,
  formatBracketed,
  formatHtmlRuby,
  pruneLattice,
  viterbiDecode,
  decodedPathToFurigana,
} from "../web/ja_furigana_runtime.mjs";

// Minimal end-to-end JS runtime sanity check (no model weights required).
const lex = Lexicon.fromTsvText(
  [
    "今日\tキョウ|3|4000,コンニチ|3|6000",
    "東京\tトウキョウ|3|3000",
    "東\tヒガシ|3|5000,トウ|3|6000,アズマ|3|9000,トン|0|15000",
    "京\tキョウ|3|5000,ケイ|1|15000,ミヤコ|0|15000",
  ].join("\n")
);

const splitter = FuriganaSplitter.fromTsvText(
  ["今日\tきょう\t今日:きょう", "東京\tとうきょう\t東:とう|京:きょう"].join("\n")
);

const lat = buildLattice("今日は東京。", lex);
const pruned = pruneLattice(lat, lex, { maxCoveredUnidic: 2 });
assert.ok(pruned.nodes.length < lat.nodes.length, "Expected pruning to drop redundant covered single-kanji nodes");

const unforced = findUnforcedNodeIndices(pruned);
assert.ok(unforced.length < pruned.nodes.length, "Expected punctuation `。` to be forced");

const scores = new Float32Array(pruned.nodes.length);
for (const nd of pruned.nodes) {
  if (nd.surface === "今日" && nd.reading === "キョウ") scores[nd.id] = 4.0;
  if (nd.surface === "東京" && nd.reading === "トウキョウ") scores[nd.id] = 4.0;
  if (nd.surface === "は" && nd.reading === "ワ") scores[nd.id] = 2.0;
}

const decoded = viterbiDecode(scores, pruned);
assert.equal(decoded.reading, "キョウワトウキョウ");

const furi = decodedPathToFurigana("今日は東京。", decoded, splitter, {
  scores,
  lattice: pruned,
  numeralMode: "all",
});
assert.equal(formatBracketed(furi), "今日=きょう 東京=とう.きょう");
assert.ok(formatHtmlRuby(furi).includes("<rt>きょう</rt>"));
console.log("JS runtime unit tests passed!");
