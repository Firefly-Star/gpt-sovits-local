import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
} from "@modelcontextprotocol/ext-apps";

const $ = (id) => document.getElementById(id);

let GATEWAY_BASE = "http://127.0.0.1:9885";
let items = [];
let currentItemId = null;
let playedIds = new Set();
let isPlaying = false;
let isPaused = false;
let showRawText = false;
let currentConfig = {};
let ws = null;
let wsReconnectTimer = null;

// Web Audio API streaming state
let audioCtx = null;
let gainNode = null;
let activeAbort = null;
let activeSources = new Set();
let nextPlayTime = 0;
let playSessionToken = 0;
let streamFinished = false;

// MCP App SDK instance
const app = new App({ name: "星辰实时 TTS 播放器", version: "1.0.0" }, {});
let mcpConnected = false;

// ---------- Toast ----------
let toastTimer = null;
function showToast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 2600);
}

function apiUrl(path) {
  return `${GATEWAY_BASE}${path}`;
}

function wsUrl() {
  const u = new URL(GATEWAY_BASE);
  const proto = u.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${u.host}/ws`;
}

// ---------- Audio Context ----------
function ensureAudioContext() {
  if (!audioCtx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    audioCtx = new AC();
    gainNode = audioCtx.createGain();
    gainNode.gain.value = parseFloat($("rngVolume").value || "1");
    gainNode.connect(audioCtx.destination);
  }
  if (audioCtx.state === "suspended" && !isPaused) {
    audioCtx.resume().catch(() => {});
  }
  if (audioCtx.state === "running") {
    $("unlockBar").classList.add("hidden");
  }
  return audioCtx;
}

// ---------- Stop / Abort ----------
function stopCurrentAudio(markStopped = true) {
  playSessionToken++;
  if (activeAbort) {
    try { activeAbort.abort(); } catch {}
    activeAbort = null;
  }
  for (const src of activeSources) {
    try { src.stop(); } catch {}
    try { src.disconnect(); } catch {}
  }
  activeSources.clear();
  if (audioCtx && audioCtx.state === "suspended") {
    audioCtx.resume().catch(() => {});
  }
  isPaused = false;
  streamFinished = false;
  if (markStopped) {
    isPlaying = false;
    updatePlayUI();
  }
}

// ---------- Stream & Play ----------
async function playItemById(itemId) {
  const item = items.find((x) => x.id === itemId);
  if (!item) return;

  stopCurrentAudio(false);
  const myToken = playSessionToken;
  currentItemId = item.id;
  isPlaying = true;
  isPaused = false;
  streamFinished = false;
  updatePlayUI();
  renderQueue();

  const ctx = ensureAudioContext();
  if (ctx.state === "suspended") {
    try { await ctx.resume(); } catch {}
  }
  if (ctx.state !== "running") {
    $("unlockBar").classList.remove("hidden");
  }

  const controller = new AbortController();
  activeAbort = controller;
  const t0 = performance.now();
  let gotFirstAudio = false;
  let totalAudioSec = 0;

  let headerBytes = new Uint8Array(0);
  let headerParsed = false;
  let sampleRate = 32000;
  let numChannels = 1;
  let leftoverByte = null;
  nextPlayTime = ctx.currentTime + 0.05;

  function concatU8(a, b) {
    const out = new Uint8Array(a.length + b.length);
    out.set(a, 0);
    out.set(b, a.length);
    return out;
  }

  function schedulePCM(pcmBytes) {
    if (!pcmBytes || pcmBytes.length === 0 || myToken !== playSessionToken) return;
    let bytes = pcmBytes;
    if (leftoverByte !== null) {
      const merged = new Uint8Array(bytes.length + 1);
      merged[0] = leftoverByte;
      merged.set(bytes, 1);
      bytes = merged;
      leftoverByte = null;
    }
    if (bytes.length % 2 !== 0) {
      leftoverByte = bytes[bytes.length - 1];
      bytes = bytes.subarray(0, bytes.length - 1);
    }
    if (bytes.length < 2) return;

    const sampleCount = bytes.length / 2;
    const frames = Math.floor(sampleCount / numChannels);
    if (frames <= 0) return;

    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const audioBuffer = ctx.createBuffer(numChannels, frames, sampleRate);
    for (let ch = 0; ch < numChannels; ch++) {
      const channelData = audioBuffer.getChannelData(ch);
      for (let i = 0; i < frames; i++) {
        const offset = (i * numChannels + ch) * 2;
        channelData[i] = view.getInt16(offset, true) / 32768.0;
      }
    }

    const src = ctx.createBufferSource();
    src.buffer = audioBuffer;
    src.connect(gainNode);
    const startAt = Math.max(ctx.currentTime + 0.02, nextPlayTime);
    src.start(startAt);
    nextPlayTime = startAt + audioBuffer.duration;
    totalAudioSec += audioBuffer.duration;

    activeSources.add(src);
    src.onended = () => {
      activeSources.delete(src);
      if (myToken === playSessionToken && streamFinished && activeSources.size === 0) {
        onItemFinished(item.id);
      }
    };

    if (!gotFirstAudio) {
      gotFirstAudio = true;
      const ttfb = ((performance.now() - t0) / 1000).toFixed(2);
      $("ttfbBadge").textContent = `TTFB ${ttfb}s`;
      $("nowStats").textContent = `首包 ${ttfb}s · 流式播报中`;
    } else {
      $("nowStats").textContent = `已缓冲 ${totalAudioSec.toFixed(1)}s`;
    }
  }

  try {
    $("nowStats").textContent = "请求 GPT-SoVITS 流式合成中...";
    const resp = await fetch(apiUrl("/api/tts/stream"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ item_id: item.id }),
      signal: controller.signal,
    });

    if (!resp.ok) {
      const errText = await resp.text();
      throw new Error(`HTTP ${resp.status}: ${errText}`);
    }

    const reader = resp.body.getReader();
    while (true) {
      const { value, done } = await reader.read();
      if (myToken !== playSessionToken) return;
      if (done) break;
      if (!value || value.length === 0) continue;

      let chunk = value;
      if (!headerParsed) {
        headerBytes = concatU8(headerBytes, chunk);
        if (headerBytes.length < 44) continue;
        const dv = new DataView(headerBytes.buffer, headerBytes.byteOffset, 44);
        if (
          headerBytes[0] === 0x52 && headerBytes[1] === 0x49 &&
          headerBytes[2] === 0x46 && headerBytes[3] === 0x46
        ) {
          numChannels = dv.getUint16(22, true) || 1;
          sampleRate = dv.getUint32(24, true) || 32000;
          chunk = headerBytes.subarray(44);
        } else {
          chunk = headerBytes;
        }
        headerParsed = true;
        headerBytes = new Uint8Array(0);
      }
      schedulePCM(chunk);
    }

    if (myToken !== playSessionToken) return;
    streamFinished = true;
    $("nowStats").textContent = `合成完成 · ${totalAudioSec.toFixed(1)}s`;

    if (activeSources.size === 0) {
      onItemFinished(item.id);
    }
  } catch (err) {
    if (err.name === "AbortError" || myToken !== playSessionToken) return;
    console.error("TTS stream error:", err);
    showToast(`合成失败: ${err.message}`);
    $("nowStats").textContent = `错误: ${err.message}`;
    isPlaying = false;
    updatePlayUI();
  }
}

function onItemFinished(finishedId) {
  playedIds.add(finishedId);
  isPlaying = false;
  activeAbort = null;
  updatePlayUI();
  renderQueue();
  if ($("chkAutoPlay").checked) {
    const idx = items.findIndex((x) => x.id === finishedId);
    if (idx >= 0 && idx + 1 < items.length) {
      playItemById(items[idx + 1].id);
    }
  }
}

function maybeStartNextUnplayed() {
  if (isPlaying || !$("chkAutoPlay").checked || items.length === 0) return;
  const nextItem = items.find((x) => !playedIds.has(x.id));
  if (nextItem) playItemById(nextItem.id);
}

function jumpToLatest() {
  if (items.length === 0) {
    showToast("队列里还没有内容喵～");
    return;
  }
  const latest = items[items.length - 1];
  for (let i = 0; i < items.length - 1; i++) {
    playedIds.add(items[i].id);
  }
  playedIds.delete(latest.id);
  showToast(`⚡ 已跳到最新 #${latest.id}`);
  playItemById(latest.id);
}

function playNextItem() {
  if (items.length === 0) return;
  const idx = items.findIndex((x) => x.id === currentItemId);
  if (idx >= 0 && idx + 1 < items.length) {
    playedIds.add(items[idx].id);
    playItemById(items[idx + 1].id);
  } else {
    showToast("已经是最后一条啦喵～");
  }
}

function togglePause() {
  if (!audioCtx || !isPlaying) return;
  if (isPaused) {
    audioCtx.resume();
    isPaused = false;
    showToast("继续播放");
  } else {
    audioCtx.suspend();
    isPaused = true;
    showToast("已暂停");
  }
  updatePlayUI();
}

// ---------- UI Rendering ----------
function updatePlayUI() {
  const cur = items.find((x) => x.id === currentItemId);
  const pendingCount = items.filter((x) => !playedIds.has(x.id) && x.id !== currentItemId).length;
  const hasNewer = cur && items.length > 0 && items[items.length - 1].id !== cur.id;

  $("btnLatest").classList.toggle("has-newer", Boolean(hasNewer));
  $("pendingBadge").textContent = pendingCount > 0 ? `${pendingCount} 条排队中（按 N 跳最新）` : "";

  if (isPlaying) {
    $("playStateText").textContent = isPaused ? "已暂停" : "流式朗读中";
    $("playStateText").style.color = isPaused ? "var(--gold)" : "var(--green)";
  } else {
    $("playStateText").textContent = "空闲";
    $("playStateText").style.color = "var(--muted)";
  }

  if (cur) {
    $("nowTitle").textContent = `#${cur.id} · ${cur.title} (${cur.created_at})`;
    $("nowText").style.color = "var(--text)";
    $("nowText").textContent = showRawText ? cur.raw_text : cur.spoken_text;
  }
}

function renderQueue() {
  $("queueCount").textContent = `(${items.length})`;
  const container = $("queueList");
  container.innerHTML = "";
  if (items.length === 0) {
    container.innerHTML = `<div class="empty-hint">暂无消息，等待 AGY 回复或下方手动输入喵～</div>`;
    return;
  }
  for (const it of items) {
    const div = document.createElement("div");
    const isActive = it.id === currentItemId && isPlaying;
    const isDone = playedIds.has(it.id) && !isActive;
    div.className = "queue-item" + (isActive ? " active" : "") + (isDone ? " done" : "");
    const tagClass = it.source === "agy" ? "q-tag agy" : "q-tag";
    const statusTxt = isActive ? "🔊 播报中" : (isDone ? "✓ 已读" : "⏳ 排队中");
    div.innerHTML = `
      <div class="q-head">
        <span><span class="${tagClass}">${it.source.toUpperCase()}</span> #${it.id} · ${it.created_at}</span>
        <span>${statusTxt}</span>
      </div>
      <div class="q-preview"></div>
    `;
    div.querySelector(".q-preview").textContent = showRawText ? it.raw_text : it.spoken_text;
    div.addEventListener("click", () => playItemById(it.id));
    container.appendChild(div);
  }
}

// ---------- Service Lifecycle via MCP App-only Tool ----------
async function callManageServices(action) {
  if (!mcpConnected) {
    showToast("当前未连接 MCP 宿主，请用 start_realtime_web.bat 启动");
    return null;
  }
  const res = await app.callServerTool({
    name: "app_manage_services",
    arguments: { action },
  });
  return res?.structuredContent || null;
}

// ---------- Config & Health ----------
function populateSelect(sel, options, currentVal) {
  sel.innerHTML = "";
  const all = Array.from(new Set([...(options || []), ...(currentVal ? [currentVal] : [])]));
  for (const opt of all) {
    const o = document.createElement("option");
    o.value = opt;
    o.textContent = opt;
    if (opt === currentVal) o.selected = true;
    sel.appendChild(o);
  }
}

function applyConfigToUI(cfg, assets) {
  currentConfig = cfg || {};
  $("chkAcceptAgy").checked = Boolean(cfg.accept_agy_hook);
  $("chkCodeHints").checked = Boolean(cfg.speak_code_hints);
  $("chkUseTn").checked = Boolean(cfg.use_tn);
  $("chkUseAcronyms").checked = Boolean(cfg.use_acronyms);
  $("inpPromptText").value = cfg.prompt_text || "";
  $("selStreamMode").value = String(cfg.streaming_mode ?? 2);
  $("selTextLang").value = cfg.text_lang || "auto";
  $("rngSpeed").value = String(cfg.speed_factor ?? 1.0);
  $("speedVal").textContent = `${parseFloat($("rngSpeed").value).toFixed(2)}x`;
  $("rngChunk").value = String(cfg.min_chunk_length ?? 16);
  $("chunkVal").textContent = $("rngChunk").value;

  if (assets) {
    populateSelect($("selGpt"), assets.gpt_weights, cfg.gpt_weights);
    populateSelect($("selSovits"), assets.sovits_weights, cfg.sovits_weights);
    populateSelect($("selRefAudio"), assets.ref_audios, cfg.ref_audio_path);
  }
}

async function loadConfigAndAssets() {
  try {
    const resp = await fetch(apiUrl("/api/config"));
    if (!resp.ok) return;
    const data = await resp.json();
    applyConfigToUI(data.config, data.assets);
    if (data.preprocessor) {
      $("tnBadge").textContent = `TN: ${data.preprocessor.tn_backend}`;
    }
  } catch {
    // gateway not up yet
  }
}

async function savePartialConfig(patch) {
  try {
    const resp = await fetch(apiUrl("/api/config"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    const data = await resp.json();
    currentConfig = data.config;
  } catch (e) {
    showToast(`保存失败: ${e.message}`);
  }
}

let lastGatewayOnline = false;
async function pollHealth() {
  try {
    const resp = await fetch(apiUrl("/api/health"));
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const h = await resp.json();
    const gwOk = true;
    const upOk = Boolean(h.upstream_ok);

    $("gwDot").className = "dot ok";
    $("gwStatus").textContent = "网关 9885";
    $("upDot").className = "dot " + (upOk ? "ok" : "err");
    $("upStatus").textContent = upOk ? "GPT-SoVITS 9880" : "9880 未启动";
    $("serviceBanner").classList.toggle("hidden", gwOk && upOk);

    if (h.preprocessor) {
      $("tnBadge").textContent = `TN: ${h.preprocessor.tn_backend}`;
    }
    if (!lastGatewayOnline) {
      lastGatewayOnline = true;
      loadConfigAndAssets();
      if (!ws || ws.readyState > 1) connectWS();
    }
  } catch {
    lastGatewayOnline = false;
    $("gwDot").className = "dot err";
    $("gwStatus").textContent = "网关未启动";
    $("upDot").className = "dot err";
    $("upStatus").textContent = "9880 未知";
    $("serviceBanner").classList.remove("hidden");
  }
}

// ---------- WebSocket ----------
function connectWS() {
  if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
    return;
  }
  clearTimeout(wsReconnectTimer);
  try {
    ws = new WebSocket(wsUrl());
  } catch {
    wsReconnectTimer = setTimeout(connectWS, 3000);
    return;
  }
  ws.onopen = () => {
    $("wsDot").className = "dot ok";
    $("wsStatus").textContent = "实时已连";
  };
  ws.onclose = () => {
    $("wsDot").className = "dot err";
    $("wsStatus").textContent = "等待重连";
    wsReconnectTimer = setTimeout(connectWS, 2500);
  };
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === "snapshot") {
      items = msg.items || [];
      for (const it of items) playedIds.add(it.id);
      renderQueue();
      updatePlayUI();
    } else if (msg.type === "item_added" && msg.item) {
      items.push(msg.item);
      renderQueue();
      updatePlayUI();
      const ql = $("queueList");
      ql.scrollTop = ql.scrollHeight;
      if (!isPlaying && $("chkAutoPlay").checked) {
        playItemById(msg.item.id);
      } else {
        showToast(`新回复 #${msg.item.id} 已排队（按 N 跳最新）`);
      }
    } else if (msg.type === "queue_cleared") {
      stopCurrentAudio(true);
      items = [];
      playedIds.clear();
      currentItemId = null;
      renderQueue();
      updatePlayUI();
    } else if (msg.type === "config_updated" && msg.config) {
      applyConfigToUI(msg.config, null);
    }
  };
}

// ---------- Wire DOM Events ----------
function bindEvents() {
  $("unlockBar").addEventListener("click", async () => {
    ensureAudioContext();
    if (audioCtx && audioCtx.state === "suspended") {
      await audioCtx.resume();
    }
    $("unlockBar").classList.add("hidden");
    showToast("声音已解锁喵～");
    maybeStartNextUnplayed();
  });

  $("btnStartServices").addEventListener("click", async () => {
    const btn = $("btnStartServices");
    btn.disabled = true;
    btn.textContent = "启动中...";
    try {
      const res = await callManageServices("start_all");
      if (res) {
        showToast(res.note || "本地 TTS 服务已拉起喵！");
        pollHealth();
        setTimeout(pollHealth, 4000);
        setTimeout(pollHealth, 9000);
      }
    } catch (e) {
      showToast(`启动失败: ${e.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = "🚀 一键启动后台 (9880 + 9885)";
    }
  });

  $("btnStopServices").addEventListener("click", async () => {
    try {
      await callManageServices("stop_all");
      showToast("已发送停止本地 TTS 服务指令");
      setTimeout(pollHealth, 1200);
    } catch (e) {
      showToast(`停止失败: ${e.message}`);
    }
  });

  $("btnLatest").addEventListener("click", jumpToLatest);
  $("btnPause").addEventListener("click", togglePause);
  $("btnNext").addEventListener("click", playNextItem);
  $("btnReplay").addEventListener("click", () => {
    if (currentItemId !== null) playItemById(currentItemId);
    else if (items.length > 0) playItemById(items[items.length - 1].id);
  });
  $("btnStop").addEventListener("click", () => {
    if (currentItemId !== null) playedIds.add(currentItemId);
    stopCurrentAudio(true);
    renderQueue();
    showToast("已停止朗读");
  });
  $("btnToggleTextMode").addEventListener("click", () => {
    showRawText = !showRawText;
    $("btnToggleTextMode").textContent = showRawText ? "📝 原文" : "📝 朗读稿";
    updatePlayUI();
    renderQueue();
  });
  $("btnClearQueue").addEventListener("click", async () => {
    await fetch(apiUrl("/api/queue"), { method: "DELETE" });
    showToast("队列已清空");
  });

  $("btnPreview").addEventListener("click", async () => {
    const text = $("manualInput").value.trim();
    if (!text) {
      showToast("先在输入框里写点内容再点预览喵～");
      $("manualInput").focus();
      return;
    }
    try {
      const resp = await fetch(apiUrl("/api/preprocess/preview"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      const box = $("previewBox");
      box.classList.remove("hidden");
      box.textContent = `【预处理后朗读稿 · ${data.backend.tn_backend}】\n${data.spoken_text}`;
    } catch (e) {
      showToast("本地网关 (9885) 未启动，请先点顶部 🚀 一键启动后台喵～");
    }
  });

  $("btnSpeakManual").addEventListener("click", async () => {
    const text = $("manualInput").value.trim();
    if (!text) {
      showToast("先在输入框里写点内容再点朗读喵～");
      $("manualInput").focus();
      return;
    }
    ensureAudioContext();
    try {
      const resp = await fetch(apiUrl("/api/speak"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, source: "web", title: "手动试听" }),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    } catch (e) {
      showToast("本地网关 (9885) 未启动，请先点顶部 🚀 一键启动后台喵～");
    }
  });

  $("chkAcceptAgy").addEventListener("change", (e) => savePartialConfig({ accept_agy_hook: e.target.checked }));
  $("chkCodeHints").addEventListener("change", (e) => savePartialConfig({ speak_code_hints: e.target.checked }));
  $("chkUseTn").addEventListener("change", (e) => savePartialConfig({ use_tn: e.target.checked }));
  $("chkUseAcronyms").addEventListener("change", (e) => savePartialConfig({ use_acronyms: e.target.checked }));

  $("rngVolume").addEventListener("input", (e) => {
    const v = parseFloat(e.target.value);
    $("volVal").textContent = `${Math.round(v * 100)}%`;
    if (gainNode) gainNode.gain.value = v;
  });
  $("rngSpeed").addEventListener("input", (e) => {
    $("speedVal").textContent = `${parseFloat(e.target.value).toFixed(2)}x`;
  });
  $("rngChunk").addEventListener("input", (e) => {
    $("chunkVal").textContent = e.target.value;
  });

  $("btnRefreshCfg").addEventListener("click", async () => {
    await loadConfigAndAssets();
    showToast("已刷新权重与参考音频");
  });

  $("btnSwitchWeights").addEventListener("click", async () => {
    const btn = $("btnSwitchWeights");
    btn.disabled = true;
    btn.textContent = "切换中...";
    try {
      const resp = await fetch(apiUrl("/api/weights/switch"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          gpt_weights: $("selGpt").value,
          sovits_weights: $("selSovits").value,
        }),
      });
      if (!resp.ok) throw new Error(await resp.text());
      showToast("模型权重切换成功喵！");
    } catch (e) {
      showToast(`切换失败: ${e.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = "切换模型权重";
    }
  });

  $("btnSaveParams").addEventListener("click", async () => {
    await savePartialConfig({
      ref_audio_path: $("selRefAudio").value,
      prompt_text: $("inpPromptText").value,
      streaming_mode: parseInt($("selStreamMode").value, 10),
      text_lang: $("selTextLang").value,
      speed_factor: parseFloat($("rngSpeed").value),
      min_chunk_length: parseInt($("rngChunk").value, 10),
    });
    showToast("推理参数已保存喵～");
  });

  window.addEventListener("keydown", (e) => {
    const tag = (document.activeElement?.tagName || "").toLowerCase();
    const inEditor = tag === "textarea" || tag === "input" || tag === "select";

    if (e.altKey && (e.key === "n" || e.key === "N")) {
      e.preventDefault();
      jumpToLatest();
      return;
    }
    if (inEditor) return;

    if (e.key === "n" || e.key === "N") {
      e.preventDefault();
      jumpToLatest();
    } else if (e.code === "Space") {
      e.preventDefault();
      togglePause();
    } else if (e.key === "Escape" || e.key === "s" || e.key === "S") {
      e.preventDefault();
      $("btnStop").click();
    } else if (e.key === "]" || e.key === "ArrowRight") {
      e.preventDefault();
      playNextItem();
    } else if (e.key === "r" || e.key === "R") {
      e.preventDefault();
      $("btnReplay").click();
    }
  });
}

// ---------- MCP App Lifecycle ----------
function applyHostContext(ctx) {
  if (!ctx) return;
  if (ctx.theme) applyDocumentTheme(ctx.theme);
  if (ctx.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
}

app.ontoolinput = () => {};
app.ontoolresult = (result) => {
  const sc = result?.structuredContent;
  if (sc?.gatewayUrl) {
    GATEWAY_BASE = String(sc.gatewayUrl).replace(/\/+$/, "");
  }
  pollHealth();
};
app.onhostcontextchanged = (ctx) => applyHostContext(ctx);

async function boot() {
  bindEvents();
  try {
    await app.connect();
    mcpConnected = true;
    applyHostContext(app.getHostContext());
  } catch (e) {
    console.warn("[realtime-tts] MCP connect fallback (standalone preview):", e);
  }
  pollHealth();
  setInterval(pollHealth, 5000);
  connectWS();
}

boot();
