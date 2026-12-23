/**
 * ja-furigana Firefox Extension — DOM Block Walker & In-Place <ruby> Injector
 *
 * - Groups inline Text nodes inside each block container so the model sees full
 *   sentence context across <a>, <b>, <span>, and pre-existing <ruby>.
 * - Supports viewport-lazy IntersectionObserver mode so visible paragraphs annotate
 *   immediately and off-screen paragraphs annotate automatically as you scroll.
 */

(() => {
  if (window.__JA_FURIGANA_CONTENT_LOADED__) return;
  window.__JA_FURIGANA_CONTENT_LOADED__ = true;

  const SKIP_TAGS = new Set([
    "SCRIPT",
    "STYLE",
    "NOSCRIPT",
    "TEMPLATE",
    "TEXTAREA",
    "INPUT",
    "SELECT",
    "OPTION",
    "BUTTON",
    "CODE",
    "PRE",
    "KBD",
    "SAMP",
    "SVG",
    "MATH",
    "CANVAS",
    "IFRAME",
    "OBJECT",
    "EMBED",
    "AUDIO",
    "VIDEO",
    "HEAD",
  ]);

  const BLOCK_TAGS = new Set([
    "ADDRESS",
    "ARTICLE",
    "ASIDE",
    "BLOCKQUOTE",
    "CAPTION",
    "DD",
    "DETAILS",
    "DIALOG",
    "DIV",
    "DL",
    "DT",
    "FIELDSET",
    "FIGCAPTION",
    "FIGURE",
    "FOOTER",
    "FORM",
    "H1",
    "H2",
    "H3",
    "H4",
    "H5",
    "H6",
    "HEADER",
    "HGROUP",
    "HR",
    "LI",
    "MAIN",
    "NAV",
    "OL",
    "P",
    "SECTION",
    "SUMMARY",
    "TABLE",
    "TBODY",
    "TD",
    "TFOOT",
    "TH",
    "THEAD",
    "TR",
    "UL",
  ]);

  const KANJI_RE = /[\u4e00-\u9fff\u3400-\u4dbf々〇〆]/;
  const JP_RE = /[\u3040-\u30ff\u4e00-\u9fff\u3400-\u4dbf々〇〆]/;
  const DIGIT_RE = /[0-9０-９]/;

  let activeJobId = 0;
  /** @type {Map<number, { segments: Array<{ node: Text | null, origText: string, chars: string[], start: number, end: number }>, totalChars: number }>} */
  const blockStore = new Map();

  let scrollObserver = null;
  /** @type {Map<Element, Array<{ id: number, text: string, charLen: number }>>} */
  const deferredByEl = new Map();
  let scrollFlushTimer = null;
  let scrollPendingOut = [];

  function stopScrollObserver() {
    if (scrollObserver) {
      scrollObserver.disconnect();
      scrollObserver = null;
    }
    deferredByEl.clear();
    scrollPendingOut = [];
    if (scrollFlushTimer) {
      clearTimeout(scrollFlushTimer);
      scrollFlushTimer = null;
    }
  }

  function flushScrollPending() {
    scrollFlushTimer = null;
    if (scrollPendingOut.length === 0 || activeJobId === 0) return;
    const toSend = scrollPendingOut;
    scrollPendingOut = [];
    browser.runtime
      .sendMessage({
        type: "SCROLL_BLOCKS",
        jobId: activeJobId,
        blocks: toSend,
      })
      .catch(() => {
        // Ignore if background reloaded.
      });
  }

  function isElementHidden(el) {
    if (el.hidden) return true;
    const aria = el.getAttribute("aria-hidden");
    if (aria === "true") return true;
    const style = window.getComputedStyle(el);
    return style.display === "none" || style.visibility === "hidden";
  }

  function isBlockLike(el) {
    if (BLOCK_TAGS.has(el.tagName)) return true;
    const disp = window.getComputedStyle(el).display;
    return (
      disp === "block" ||
      disp === "list-item" ||
      disp === "table-cell" ||
      disp === "table-row" ||
      disp === "flex" ||
      disp === "grid" ||
      disp === "flow-root"
    );
  }

  function extractRubyBaseText(rubyEl) {
    let out = "";
    for (const child of rubyEl.childNodes) {
      if (child.nodeType === Node.TEXT_NODE) {
        out += child.nodeValue || "";
      } else if (child.nodeType === Node.ELEMENT_NODE) {
        const tag = child.tagName;
        if (tag === "RT" || tag === "RP") continue;
        out += extractRubyBaseText(child);
      }
    }
    return out;
  }

  function blockNeedsAnnotation(text, numeralMode) {
    if (KANJI_RE.test(text)) return true;
    if (numeralMode !== "jukujikun_only" && DIGIT_RE.test(text) && JP_RE.test(text)) {
      return true;
    }
    return false;
  }

  function collectBlocks(rootNode, selectionRange, numeralMode) {
    const rawBlocks = [];
    let curSegments = [];
    let curChars = 0;
    let curAnchorEl = null;

    function flush() {
      if (curSegments.length === 0) return;
      const hasWritable = curSegments.some((s) => s.node !== null);
      if (hasWritable) {
        const fullText = curSegments.map((s) => s.origText).join("");
        if (blockNeedsAnnotation(fullText, numeralMode)) {
          let sortY = Number.POSITIVE_INFINITY;
          let nearViewport = false;
          if (curAnchorEl && curAnchorEl.getBoundingClientRect) {
            const rect = curAnchorEl.getBoundingClientRect();
            const vh = window.innerHeight || 800;
            nearViewport = rect.bottom >= -200 && rect.top <= vh + 450;
            if (rect.bottom >= 0 && rect.top <= vh) {
              sortY = Math.max(0, rect.top);
            } else if (rect.top > vh) {
              sortY = vh + rect.top;
            } else {
              sortY = vh * 100 + Math.abs(rect.top);
            }
          }
          rawBlocks.push({
            text: fullText,
            charLen: curChars,
            segments: curSegments,
            anchorEl: curAnchorEl,
            nearViewport,
            sortY,
          });
        }
      }
      curSegments = [];
      curChars = 0;
      curAnchorEl = null;
    }

    function pushSegment(node, text, anchorEl) {
      if (!text) return;
      const chars = Array.from(text);
      if (chars.length === 0) return;
      if (!curAnchorEl && anchorEl) curAnchorEl = anchorEl;
      curSegments.push({
        node,
        origText: text,
        chars,
        start: curChars,
        end: curChars + chars.length,
      });
      curChars += chars.length;
    }

    function walk(node) {
      if (node.nodeType === Node.TEXT_NODE) {
        const val = node.nodeValue || "";
        if (!val || !val.trim()) {
          if (curSegments.length > 0 && val.length > 0 && val.length <= 4) {
            pushSegment(null, val, node.parentElement);
          }
          return;
        }
        if (selectionRange && !selectionRange.intersectsNode(node)) {
          return;
        }
        pushSegment(node, val, node.parentElement);
        return;
      }

      if (node.nodeType !== Node.ELEMENT_NODE) return;
      const el = /** @type {Element} */ (node);
      const tag = el.tagName;

      if (SKIP_TAGS.has(tag)) return;
      if (el.isContentEditable) return;
      if (isElementHidden(el)) return;

      if (tag === "BR") {
        if (curSegments.length > 0) {
          pushSegment(null, "\n", el.parentElement);
        }
        return;
      }

      if (tag === "RUBY") {
        const base = extractRubyBaseText(el);
        if (base) pushSegment(null, base, el);
        return;
      }

      const block = isBlockLike(el);
      if (block) flush();

      for (let child = el.firstChild; child; child = child.nextSibling) {
        walk(child);
      }

      if (block) flush();
    }

    walk(rootNode);
    flush();

    rawBlocks.sort((a, b) => a.sortY - b.sortY);
    return rawBlocks;
  }

  function makeRubyElement(units, confidence, alternatives) {
    const ruby = document.createElement("ruby");
    ruby.dataset.jaFurigana = "1";

    const pct = (confidence * 100).toFixed(1);
    const altText =
      alternatives && alternatives.length > 0
        ? " | alt: " +
          alternatives.map(([r, p]) => `${r} (${(p * 100).toFixed(1)}%)`).join(", ")
        : "";
    ruby.title = `ja-furigana p=${pct}%${altText}`;
    if (confidence < 0.7) {
      ruby.classList.add("ja-furigana-low");
    }

    for (const [sub, rtText] of units) {
      ruby.appendChild(document.createTextNode(sub));
      const rt = document.createElement("rt");
      rt.textContent = rtText;
      ruby.appendChild(rt);
    }
    return ruby;
  }

  function applyBlockRuns(blockEntry, runs) {
    if (!runs || runs.length === 0) return 0;

    const bySeg = new Map();

    for (const run of runs) {
      const units =
        Array.isArray(run.units) && run.units.length > 0
          ? run.units
          : [[run.surface, run.reading]];

      let uCursor = run.start;
      let groupSeg = null;
      let groupStart = 0;
      let groupEnd = 0;
      let groupUnits = [];

      const flushGroup = () => {
        if (!groupSeg || groupUnits.length === 0) return;
        let list = bySeg.get(groupSeg);
        if (!list) {
          list = [];
          bySeg.set(groupSeg, list);
        }
        list.push({
          localStart: groupStart - groupSeg.start,
          localEnd: groupEnd - groupSeg.start,
          units: groupUnits,
          confidence: typeof run.confidence === "number" ? run.confidence : 1.0,
          alternatives: run.alternatives || null,
        });
        groupSeg = null;
        groupUnits = [];
      };

      for (const [sub, rtText] of units) {
        const uLen = Array.from(sub).length;
        const uStart = uCursor;
        const uEnd = uCursor + uLen;
        uCursor = uEnd;

        let targetSeg = null;
        for (const seg of blockEntry.segments) {
          if (seg.node === null) continue;
          if (uStart >= seg.start && uEnd <= seg.end) {
            targetSeg = seg;
            break;
          }
          if (seg.start > uStart) break;
        }

        if (!targetSeg) {
          flushGroup();
          continue;
        }

        if (targetSeg === groupSeg && uStart === groupEnd) {
          groupEnd = uEnd;
          groupUnits.push([sub, rtText]);
        } else {
          flushGroup();
          groupSeg = targetSeg;
          groupStart = uStart;
          groupEnd = uEnd;
          groupUnits = [[sub, rtText]];
        }
      }
      flushGroup();
    }

    let spansAdded = 0;

    for (const [seg, entries] of bySeg.entries()) {
      const textNode = seg.node;
      if (!textNode || !textNode.isConnected || textNode.nodeValue !== seg.origText) {
        continue;
      }
      entries.sort((a, b) => a.localStart - b.localStart);

      const frag = document.createDocumentFragment();
      const chars = seg.chars;
      let cursor = 0;

      for (const entry of entries) {
        if (entry.localStart < cursor || entry.localEnd > chars.length) continue;
        if (entry.localStart > cursor) {
          frag.appendChild(document.createTextNode(chars.slice(cursor, entry.localStart).join("")));
        }
        frag.appendChild(makeRubyElement(entry.units, entry.confidence, entry.alternatives));
        spansAdded++;
        cursor = entry.localEnd;
      }

      if (cursor < chars.length) {
        frag.appendChild(document.createTextNode(chars.slice(cursor).join("")));
      }

      textNode.parentNode.replaceChild(frag, textNode);
    }

    return spansAdded;
  }

  function clearAllFurigana() {
    activeJobId = 0;
    stopScrollObserver();
    blockStore.clear();
    document.documentElement.classList.remove("ja-furigana-highlight-low");

    const rubies = document.querySelectorAll('ruby[data-ja-furigana="1"]');
    const parents = new Set();
    for (const ruby of rubies) {
      const parent = ruby.parentNode;
      if (!parent) continue;
      const baseText = extractRubyBaseText(ruby);
      parent.replaceChild(document.createTextNode(baseText), ruby);
      parents.add(parent);
    }
    for (const p of parents) {
      p.normalize();
    }
    return rubies.length;
  }

  function detectJapanesePage() {
    const htmlLang = (document.documentElement?.lang || "").trim().toLowerCase();
    if (htmlLang.startsWith("zh")) {
      return { isJapanese: false, reason: "html-lang-zh" };
    }
    const root = document.body;
    if (!root) return { isJapanese: false, reason: "no-body" };

    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    let kana = 0;
    let kanji = 0;
    let total = 0;
    const MAX_SAMPLE = 3000;

    let node;
    while ((node = walker.nextNode()) && total < MAX_SAMPLE) {
      const parent = node.parentElement;
      if (!parent) continue;
      const tag = parent.tagName;
      if (SKIP_TAGS.has(tag) || tag === "RT" || tag === "RP") continue;
      const val = node.nodeValue;
      if (!val) continue;

      for (let i = 0; i < val.length && total < MAX_SAMPLE; i++) {
        const cp = val.charCodeAt(i);
        if (cp <= 0x20 || cp === 0x3000) continue; // skip whitespace
        total++;
        if ((cp >= 0x3040 && cp <= 0x309f) || (cp >= 0x30a0 && cp <= 0x30ff)) {
          kana++;
        } else if ((cp >= 0x4e00 && cp <= 0x9fff) || (cp >= 0x3400 && cp <= 0x4dbf)) {
          kanji++;
        }
      }
    }

    if (kanji === 0) {
      return { isJapanese: false, kana, kanji, total, reason: "no-kanji" };
    }
    const jpRatio = total > 0 ? (kana + kanji) / total : 0;
    const isJaLang = htmlLang === "ja" || htmlLang.startsWith("ja-");
    const isJapanese =
      (isJaLang && kana >= 5) ||
      (kana >= 15 && jpRatio >= 0.15) ||
      kana >= 40;

    return { isJapanese, kana, kanji, total, htmlLang };
  }

  browser.runtime.onMessage.addListener((msg) => {
    if (!msg || typeof msg !== "object") return undefined;

    if (msg.type === "PING") {
      return Promise.resolve({
        ok: true,
        hasSelection: Boolean(window.getSelection && window.getSelection().toString().trim()),
        annotatedCount: document.querySelectorAll('ruby[data-ja-furigana="1"]').length,
      });
    }

    if (msg.type === "DETECT_JAPANESE") {
      return Promise.resolve(detectJapanesePage());
    }

    if (msg.type === "SET_HIGHLIGHT") {
      document.documentElement.classList.toggle(
        "ja-furigana-highlight-low",
        Boolean(msg.highlightLowConf)
      );
      return Promise.resolve({ ok: true });
    }

    if (msg.type === "STOP_ANNOTATE") {
      activeJobId = 0;
      stopScrollObserver();
      blockStore.clear();
      return Promise.resolve({ ok: true });
    }

    if (msg.type === "CLEAR_FURIGANA") {
      const removed = clearAllFurigana();
      return Promise.resolve({ ok: true, removed });
    }

    if (msg.type === "EXTRACT_BLOCKS") {
      stopScrollObserver();
      activeJobId = msg.jobId;
      blockStore.clear();

      document.documentElement.classList.toggle(
        "ja-furigana-highlight-low",
        msg.highlightLowConf !== false
      );

      let root = document.body;
      let selRange = null;
      if (msg.scope === "selection") {
        const sel = window.getSelection();
        if (sel && sel.rangeCount > 0 && !sel.isCollapsed) {
          selRange = sel.getRangeAt(0);
          const anc = selRange.commonAncestorContainer;
          root = anc.nodeType === Node.ELEMENT_NODE ? anc : anc.parentElement || document.body;
        }
      }

      const rawBlocks = root ? collectBlocks(root, selRange, msg.numeralMode || "all") : [];
      const immediateBlocks = [];
      let deferredCount = 0;
      let nextId = 1;
      const useLazy = Boolean(msg.viewportOnly) && msg.scope !== "selection";

      for (const blk of rawBlocks) {
        const id = nextId++;
        blockStore.set(id, { segments: blk.segments, totalChars: blk.charLen });
        const payload = { id, text: blk.text, charLen: blk.charLen };

        if (!useLazy || blk.nearViewport || !blk.anchorEl) {
          immediateBlocks.push(payload);
        } else {
          deferredCount++;
          let list = deferredByEl.get(blk.anchorEl);
          if (!list) {
            list = [];
            deferredByEl.set(blk.anchorEl, list);
          }
          list.push(payload);
        }
      }

      if (useLazy && deferredByEl.size > 0 && typeof IntersectionObserver !== "undefined") {
        scrollObserver = new IntersectionObserver(
          (entries) => {
            let added = false;
            for (const entry of entries) {
              if (!entry.isIntersecting) continue;
              const list = deferredByEl.get(entry.target);
              if (list && list.length > 0) {
                scrollPendingOut.push(...list);
                deferredByEl.delete(entry.target);
                added = true;
              }
              scrollObserver.unobserve(entry.target);
            }
            if (added && !scrollFlushTimer) {
              scrollFlushTimer = setTimeout(flushScrollPending, 80);
            }
          },
          { rootMargin: "450px 0px" }
        );
        for (const el of deferredByEl.keys()) {
          scrollObserver.observe(el);
        }
      }

      return Promise.resolve({
        ok: true,
        blocks: immediateBlocks,
        deferredCount,
        alreadyAnnotated: document.querySelectorAll('ruby[data-ja-furigana="1"]').length > 0,
      });
    }

    if (msg.type === "APPLY_BATCH") {
      if (msg.jobId !== activeJobId) {
        return Promise.resolve({ ok: false, spansAdded: 0 });
      }
      document.documentElement.classList.toggle(
        "ja-furigana-highlight-low",
        msg.highlightLowConf !== false
      );
      let spansAdded = 0;
      for (const item of msg.results || []) {
        const entry = blockStore.get(item.id);
        if (entry) {
          spansAdded += applyBlockRuns(entry, item.runs);
          blockStore.delete(item.id);
        }
      }
      return Promise.resolve({ ok: true, spansAdded });
    }

    return undefined;
  });
})();
