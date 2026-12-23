const $ = (id) => document.getElementById(id);

let currentTabId = null;
let pollTimer = null;
let modelsInitialized = false;

async function getActiveTab() {
  const tabs = await browser.tabs.query({ active: true, currentWindow: true });
  return tabs[0] || null;
}

function renderState(state) {
  const { modelState, models, settings, tabState, cacheStats } = state;

  if (!modelsInitialized) {
    const sel = $("presetSelect");
    sel.textContent = "";
    for (const m of models || []) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = `${m.label} (${m.sizeMb} MB)`;
      sel.appendChild(opt);
    }
    if (settings.presetId) sel.value = settings.presetId;
    $("numeralSelect").value = settings.numeralMode || "all";
    $("workersSelect").value = settings.cpuWorkers || "auto";
    $("autoAnnotateCheck").checked = settings.autoAnnotate !== false;
    $("viewportCheck").checked = settings.viewportOnly !== false;
    $("highlightCheck").checked = settings.highlightLowConf !== false;
    modelsInitialized = true;
  }

  const pill = $("modelPill");
  pill.className = "pill";
  pill.title = modelState.gpuFallbackReason || modelState.detail || "";
  if (modelState.status === "ready") {
    pill.classList.add("ready");
    pill.textContent = modelState.backendUsed || "Ready";
  } else if (modelState.status === "loading") {
    pill.classList.add("loading");
    pill.textContent =
      modelState.downloadPct > 0 && modelState.downloadPct < 100
        ? `Downloading ${modelState.downloadPct}%`
        : "Loading…";
  } else if (modelState.status === "error") {
    pill.classList.add("error");
    pill.textContent = "Error";
  } else {
    pill.textContent = "Idle";
  }

  const progWrap = $("progressWrap");
  const progBar = $("progressBar");
  const statusLine = $("statusLine");
  const subLine = $("subLine");

  const hasModels = models && models.length > 0;
  const isRunning = Boolean(tabState && tabState.status === "running");

  $("annotateBtn").classList.toggle("hidden", isRunning);
  $("stopBtn").classList.toggle("hidden", !isRunning);
  $("annotateBtn").disabled = !hasModels || isRunning;
  $("selectionBtn").disabled = !hasModels || isRunning;

  const cacheBytes = cacheStats?.bytes || 0;
  const cacheMb = (cacheBytes / (1024 * 1024)).toFixed(cacheBytes >= 10 * 1024 * 1024 ? 0 : 1);
  $("cacheInfo").textContent =
    cacheBytes > 0 ? `Offline cache: ${cacheMb} MB` : "Offline cache: empty";
  $("clearCacheBtn").disabled =
    cacheBytes === 0 || isRunning || modelState.status === "loading";

  const timingNote =
    tabState && tabState.batchesRun > 0
      ? ` · avg ${tabState.avgOnnxMs}ms/batch`
      : "";

  if (tabState && tabState.status === "running") {
    if (modelState.status === "loading") {
      statusLine.textContent = modelState.detail;
      subLine.textContent = "Downloaded once and cached offline in your browser.";
      progWrap.classList.add("visible");
      const pct = modelState.downloadPct > 0 ? Math.max(5, modelState.downloadPct) : 15;
      progBar.style.width = `${pct}%`;
    } else if (tabState.totalBlocks > 0) {
      const pct = Math.min(100, Math.round((tabState.doneBlocks / tabState.totalBlocks) * 100));
      statusLine.textContent = `Annotating ${tabState.doneBlocks} / ${tabState.totalBlocks} blocks (${pct}%)`;
      subLine.textContent = `${tabState.spanCount.toLocaleString()} spans${timingNote}`;
      progWrap.classList.add("visible");
      progBar.style.width = `${Math.max(5, pct)}%`;
    } else {
      statusLine.textContent = "Scanning page for Japanese text…";
      subLine.textContent = modelState.detail;
      progWrap.classList.add("visible");
      progBar.style.width = "10%";
    }
  } else if (tabState && tabState.status === "stopped") {
    statusLine.textContent = `Stopped — kept ${tabState.spanCount.toLocaleString()} spans`;
    subLine.textContent = `${modelState.backendUsed || ""}${timingNote}`;
    progWrap.classList.remove("visible");
  } else if (tabState && tabState.status === "annotated") {
    const scrollInfo =
      tabState.deferredBlocks > 0
        ? ` · ${tabState.deferredBlocks} more on scroll`
        : "";
    statusLine.textContent = `Annotated ${tabState.spanCount.toLocaleString()} spans in ${(tabState.elapsedMs / 1000).toFixed(2)}s`;
    subLine.textContent = `${modelState.backendUsed || ""}${timingNote}${scrollInfo}`;
    progWrap.classList.remove("visible");
  } else if (tabState && tabState.status === "error") {
    statusLine.textContent = `Error: ${tabState.error}`;
    subLine.textContent = "Note: Firefox blocks extensions on about:* and addons.mozilla.org pages.";
    progWrap.classList.remove("visible");
  } else if (modelState.status === "loading") {
    statusLine.textContent = modelState.detail;
    subLine.textContent = "Preparing local runtime…";
    progWrap.classList.add("visible");
    const pct = modelState.downloadPct > 0 ? Math.max(5, modelState.downloadPct) : 25;
    progBar.style.width = `${pct}%`;
  } else if (modelState.status === "error") {
    statusLine.textContent = modelState.detail;
    subLine.textContent = "Check Browser Console (Ctrl+Shift+J) for details.";
    progWrap.classList.remove("visible");
  } else {
    statusLine.textContent =
      modelState.status === "ready" ? "Model loaded & ready" : "Click Annotate Page to begin";
    subLine.textContent = modelState.detail;
    progWrap.classList.remove("visible");
  }
}

async function refresh() {
  if (currentTabId == null) return;
  try {
    const state = await browser.runtime.sendMessage({
      type: "GET_STATE",
      tabId: currentTabId,
    });
    if (state) renderState(state);
  } catch (err) {
    $("statusLine").textContent = `Connection error: ${err.message}`;
  }
}

function getChosenSettings() {
  return {
    presetId: $("presetSelect").value,
    numeralMode: $("numeralSelect").value,
    cpuWorkers: $("workersSelect").value,
    autoAnnotate: $("autoAnnotateCheck").checked,
    viewportOnly: $("viewportCheck").checked,
    highlightLowConf: $("highlightCheck").checked,
  };
}

async function saveSettings() {
  const settings = getChosenSettings();
  await browser.runtime.sendMessage({ type: "SAVE_SETTINGS", settings });
  return settings;
}

$("annotateBtn").addEventListener("click", async () => {
  if (currentTabId == null) return;
  const settings = await saveSettings();
  await browser.runtime.sendMessage({
    type: "START_ANNOTATE",
    tabId: currentTabId,
    scope: "page",
    ...settings,
  });
  await refresh();
});

$("selectionBtn").addEventListener("click", async () => {
  if (currentTabId == null) return;
  const settings = await saveSettings();
  await browser.runtime.sendMessage({
    type: "START_ANNOTATE",
    tabId: currentTabId,
    scope: "selection",
    ...settings,
  });
  await refresh();
});

$("stopBtn").addEventListener("click", async () => {
  if (currentTabId == null) return;
  await browser.runtime.sendMessage({
    type: "STOP_TAB",
    tabId: currentTabId,
  });
  await refresh();
});

$("clearBtn").addEventListener("click", async () => {
  if (currentTabId == null) return;
  await browser.runtime.sendMessage({
    type: "CLEAR_TAB",
    tabId: currentTabId,
  });
  await refresh();
});

$("clearCacheBtn").addEventListener("click", async () => {
  $("clearCacheBtn").disabled = true;
  await browser.runtime.sendMessage({ type: "CLEAR_CACHE" });
  await refresh();
});

$("presetSelect").addEventListener("change", saveSettings);
$("workersSelect").addEventListener("change", saveSettings);
$("numeralSelect").addEventListener("change", saveSettings);
$("autoAnnotateCheck").addEventListener("change", async () => {
  const settings = await saveSettings();
  if (settings.autoAnnotate && currentTabId != null) {
    await browser.runtime.sendMessage({
      type: "AUTO_CHECK_TAB",
      tabId: currentTabId,
    });
    await refresh();
  }
});
$("viewportCheck").addEventListener("change", saveSettings);
$("highlightCheck").addEventListener("change", async () => {
  const settings = await saveSettings();
  if (currentTabId != null) {
    await browser.runtime.sendMessage({
      type: "SET_HIGHLIGHT",
      tabId: currentTabId,
      highlightLowConf: settings.highlightLowConf,
    });
  }
});

(async () => {
  const tab = await getActiveTab();
  currentTabId = tab?.id ?? null;
  await refresh();
  pollTimer = setInterval(refresh, 350);
})();

window.addEventListener("unload", () => {
  if (pollTimer) clearInterval(pollTimer);
});
