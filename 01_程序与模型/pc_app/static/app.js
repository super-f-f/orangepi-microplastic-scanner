(() => {
  const $ = (selector) => document.querySelector(selector);
  const pathInput = $("#batch-path");
  const runButton = $("#run-button");
  const runLabel = $("#run-button-label");
  const preflight = $("#preflight-card");
  const logContent = $("#log-content");
  const toastStack = $("#toast-stack");
  const samplePath = document.body.dataset.samplePath || "";
  let latestProbe = null;
  let currentJobId = null;
  let lastLogCount = 0;
  let currentView = "total";
  let pollTimer = null;

  function toast(message, error = false) {
    const node = document.createElement("div");
    node.className = `toast${error ? " error" : ""}`;
    node.textContent = message;
    toastStack.append(node);
    window.setTimeout(() => node.remove(), 4300);
  }

  async function api(url, body) {
    const response = await fetch(url, {
      method: body === undefined ? "GET" : "POST",
      headers: body === undefined ? {} : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "请求未能完成");
    return payload;
  }

  function setPreflightMessage(title, hint, kind = "") {
    preflight.classList.remove("ready", "error");
    if (kind) preflight.classList.add(kind);
    $("#preflight-title").textContent = title;
    $("#preflight-hint").textContent = hint;
  }

  function clearProbe() {
    latestProbe = null;
    runButton.disabled = true;
    $("#metric-frames").innerHTML = "— <small>帧</small>";
    $("#metric-grid").textContent = "—";
    $("#metric-pitch").innerHTML = "— <small>mm</small>";
    $("#images-source").textContent = "尚未识别";
    $("#session-source").textContent = "尚未识别";
  }

  function renderProbe(probe) {
    latestProbe = probe;
    preflight.classList.remove("error");
    preflight.classList.add("ready");
    $("#preflight-title").textContent = "批次已就绪";
    $("#preflight-hint").textContent = "路径与帧数已核对";
    $("#metric-frames").innerHTML = `${probe.frame_count} <small>/ ${probe.expected_count} 帧</small>`;
    $("#metric-grid").textContent = `${probe.rows} × ${probe.cols}`;
    $("#metric-pitch").innerHTML = `${probe.pitch_mm ?? "未记录"} <small>mm</small>`;
    $("#images-source").textContent = probe.images_dir;
    $("#session-source").textContent = probe.session_path;
    $("#resolution-label").textContent = `${probe.frame_count} 帧 · ${probe.rows}×${probe.cols}`;
    runButton.disabled = false;
    toast("预检通过，可以开始拼接。" );
  }

  async function probeBatch() {
    clearProbe();
    setPreflightMessage("正在读取批次", "检查 session 与原图路径");
    runButton.disabled = true;
    try {
      const result = await api("/api/probe", { path: pathInput.value });
      renderProbe(result);
    } catch (error) {
      setPreflightMessage("批次预检未通过", error.message, "error");
      toast(error.message, true);
    }
  }

  function setStatus(kind, text) {
    const pill = $("#status-pill");
    pill.classList.remove("running", "done", "error");
    if (kind) pill.classList.add(kind);
    pill.querySelector("span").textContent = text;
  }

  function setRunBusy(busy) {
    runButton.disabled = busy || !latestProbe;
    runLabel.textContent = busy ? "拼接正在运行" : "再次运行拼接";
    $("#busy-overlay").classList.toggle("hidden", !busy);
    $("#run-progress").classList.toggle("hidden", !busy && $("#progress-value").textContent === "0%");
  }

  function renderLogs(lines) {
    if (!Array.isArray(lines)) return;
    $("#log-count").textContent = `${lines.length} 条记录`;
    if (lines.length === lastLogCount) return;
    lastLogCount = lines.length;
    const fragment = document.createDocumentFragment();
    lines.forEach((line) => {
      const row = document.createElement("div");
      row.className = "log-line";
      const time = document.createElement("span");
      time.className = "log-time";
      time.textContent = new Date().toLocaleTimeString("zh-CN", { hour12: false });
      const text = document.createElement("span");
      text.className = "log-text";
      text.textContent = line;
      row.append(time, text);
      fragment.append(row);
    });
    logContent.replaceChildren(fragment);
    if (logContent.classList.contains("expanded")) logContent.scrollTop = logContent.scrollHeight;
  }

  function showResult(result, jobId) {
    window.latestResult = result;
    const summary = result.summary;
    const canvas = summary.canvas || [];
    const edges = summary.edges || {};
    const overlap = summary.overlap || {};
    $("#summary-canvas").textContent = canvas.length ? `${canvas[0]} × ${canvas[1]} px` : "报告缺少画布尺寸";
    $("#summary-edges").textContent = `${edges.sift ?? "—"} / ${edges.prior ?? "—"}`;
    $("#summary-rms").textContent = summary.rms === undefined ? "—" : `${summary.rms.toFixed(2)} px`;
    $("#summary-overlap").textContent = overlap.x_pct === undefined ? "—" : `${overlap.x_pct.toFixed(1)}% / ${overlap.y_pct.toFixed(1)}%`;
    $("#result-title").textContent = "拼接已完成";
    $("#resolution-label").textContent = canvas.length ? `${canvas[0]} × ${canvas[1]} px` : "查看报告了解尺寸";
    $("#preview-empty").classList.add("hidden");
    $("#image-caption").classList.remove("hidden");
    $("#open-output").disabled = false;
    setImageView(currentView, result, jobId);
    setRunBusy(false);
    setStatus("done", "已完成");
  }

  function setImageView(view, result, jobId) {
    currentView = view;
    document.querySelectorAll(".result-tab").forEach((tab) => tab.classList.toggle("selected", tab.dataset.view === view));
    const filename = view === "coordinate" ? result.files.coordinate : result.files.total;
    const src = `/runs/${encodeURIComponent(jobId)}/${encodeURIComponent(filename)}`;
    const image = $("#panorama");
    image.src = src;
    image.classList.remove("hidden");
    const zoom = $("#zoom-link");
    zoom.href = src;
    zoom.classList.remove("disabled");
  }

  async function pollStatus() {
    if (!currentJobId) return;
    try {
      const state = await api("/api/status");
      if (state.id !== currentJobId) return;
      renderLogs(state.logs || []);
      $("#progress-bar").style.width = `${state.progress || 0}%`;
      $("#progress-value").textContent = `${state.progress || 0}%`;
      $("#progress-message").textContent = state.message || "处理中";
      $("#busy-copy").textContent = state.message || "正在处理扫描图像…";
      if (state.status === "queued" || state.status === "running") {
        setStatus("running", state.status === "queued" ? "排队中" : "拼接中");
        pollTimer = window.setTimeout(pollStatus, 650);
        return;
      }
      $("#busy-overlay").classList.add("hidden");
      $("#run-progress").classList.remove("hidden");
      setRunBusy(false);
      if (state.status === "done") {
        $("#progress-bar").style.width = "100%";
        $("#progress-value").textContent = "100%";
        showResult(state.result, currentJobId);
        toast("全景图和坐标核对图已生成。" );
      } else if (state.status === "error") {
        setStatus("error", "需要处理");
        $("#busy-title").textContent = "拼接未完成";
        $("#busy-copy").textContent = state.message;
        $("#busy-overlay").classList.remove("hidden");
        $("#run-button-label").textContent = "重试拼接";
        toast(state.message || "拼接失败", true);
      }
    } catch (error) {
      setStatus("error", "连接中断");
      toast(error.message, true);
    }
  }

  async function restoreJob() {
    try {
      const state = await api("/api/status");
      if (!state.id || state.status === "idle") return;
      currentJobId = state.id;
      renderLogs(state.logs || []);
      $("#progress-bar").style.width = `${state.progress || 0}%`;
      $("#progress-value").textContent = `${state.progress || 0}%`;
      $("#progress-message").textContent = state.message || "处理中";
      if (state.status === "queued" || state.status === "running") {
        $("#busy-title").textContent = "正在建立全景";
        $("#busy-copy").textContent = state.message || "正在处理扫描图像…";
        setRunBusy(true);
        setStatus("running", state.status === "queued" ? "排队中" : "拼接中");
        pollStatus();
      } else if (state.status === "done") {
        showResult(state.result, currentJobId);
        $("#progress-value").textContent = "100%";
        $("#progress-bar").style.width = "100%";
      } else if (state.status === "error") {
        $("#busy-title").textContent = "拼接未完成";
        $("#busy-copy").textContent = state.message || "请检查运行记录后重试。";
        $("#busy-overlay").classList.remove("hidden");
        setStatus("error", "需要处理");
        $("#run-button-label").textContent = "重试拼接";
      }
    } catch (error) {
      setStatus("error", "状态读取失败");
      toast(error.message, true);
    }
  }

  async function startRun() {
    if (!latestProbe) return probeBatch();
    runButton.disabled = true;
    $("#busy-title").textContent = "正在建立全景";
    $("#busy-copy").textContent = "读取原图并启动配准流程…";
    $("#busy-overlay").classList.remove("hidden");
    $("#run-progress").classList.remove("hidden");
    $("#progress-bar").style.width = "1%";
    $("#progress-value").textContent = "1%";
    $("#progress-message").textContent = "准备启动拼接核心";
    $("#preview-empty").classList.add("hidden");
    $("#panorama").classList.add("hidden");
    $("#image-caption").classList.add("hidden");
    $("#open-output").disabled = true;
    $("#log-count").textContent = "启动中";
    logContent.replaceChildren();
    lastLogCount = 0;
    setStatus("running", "启动中");
    try {
      const response = await api("/api/run", { path: pathInput.value });
      currentJobId = response.job_id;
      if (pollTimer) window.clearTimeout(pollTimer);
      pollStatus();
    } catch (error) {
      $("#busy-overlay").classList.add("hidden");
      setStatus("error", "无法启动");
      runButton.disabled = false;
      toast(error.message, true);
    }
  }

  $("#sample-button").addEventListener("click", () => {
    pathInput.value = samplePath;
    probeBatch();
  });
  $("#browse-button").addEventListener("click", async () => {
    try {
      const result = await api("/api/choose-directory", {});
      if (result.path) {
        pathInput.value = result.path;
        await probeBatch();
      }
    } catch (error) {
      toast(error.message, true);
    }
  });
  pathInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter") probeBatch();
  });
  pathInput.addEventListener("change", () => {
    clearProbe();
    setPreflightMessage("等待预检", "确认后开始读取");
  });
  runButton.addEventListener("click", startRun);
  document.querySelectorAll(".result-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      const state = window.latestResult;
      if (state && currentJobId) setImageView(tab.dataset.view, state, currentJobId);
    });
  });
  $("#open-output").addEventListener("click", async () => {
    try {
      await api("/api/open-output", { job_id: currentJobId });
    } catch (error) {
      toast(error.message, true);
    }
  });
  $("#toggle-log").addEventListener("click", (event) => {
    const expanded = logContent.classList.toggle("expanded");
    event.currentTarget.innerHTML = expanded ? "收起日志 <span>⌃</span>" : "展开日志 <span>⌄</span>";
  });

  window.latestResult = null;
  window.addEventListener("load", () => {
    if (pathInput.value) probeBatch();
    restoreJob();
  });
  // 保留当前结果，让用户在总图与坐标核对图间切换。
  $("#panorama").addEventListener("load", () => {
    if (!$("#panorama").classList.contains("hidden")) $("#resolution-label").dataset.loaded = "1";
  });
})();
