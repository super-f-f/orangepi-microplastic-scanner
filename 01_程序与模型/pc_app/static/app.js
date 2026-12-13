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
  let deviceTimer = null;
  let transferTimer = null;
  let deviceConnected = false;

  function devicePayload() {
    return {
      host: $("#device-host").value.trim(),
      http_port: Number($("#device-http-port").value || 8080),
      ssh_port: Number($("#device-ssh-port").value || 22),
      username: $("#device-user").value.trim(),
      password: $("#device-password").value,
    };
  }

  async function deviceApi(url, body) {
    const response = await fetch(url, {
      method: body === undefined ? "GET" : "POST",
      headers: body === undefined ? {} : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "设备请求失败");
    return payload;
  }

  function setDeviceBadge(online, text) {
    const badge = $("#device-badge");
    badge.classList.toggle("online", online);
    badge.classList.toggle("offline", !online);
    badge.textContent = text;
  }

  function rememberDevice() {
    localStorage.setItem("pc-app-device", JSON.stringify({
      host: $("#device-host").value.trim(),
      http_port: $("#device-http-port").value || "8080",
      ssh_port: $("#device-ssh-port").value || "22",
      username: $("#device-user").value.trim(),
    }));
  }

  async function connectDevice() {
    const credentials = devicePayload();
    if (!credentials.host || !credentials.username || !credentials.password) {
      toast("请填写设备地址、SSH 用户名和密码。", true);
      return;
    }
    rememberDevice();
    $("#device-connect").disabled = true;
    setDeviceBadge(false, "正在验证…");
    try {
      let result = await deviceApi("/api/device/connect", credentials);
      if (result.trust_required) {
        const confirmed = window.confirm(
          `首次连接这台香橙派。请确认这是你要连接的设备。\n\nSSH 指纹：${result.fingerprint}\n\n信任并继续连接？`
        );
        if (!confirmed) throw new Error("已取消首次设备信任。");
        await deviceApi("/api/device/trust", {
          host: credentials.host,
          ssh_port: credentials.ssh_port,
          fingerprint: result.fingerprint,
        });
        result = await deviceApi("/api/device/connect", credentials);
      }
      deviceConnected = true;
      $("#device-password").value = "";
      $("#scan-controls").hidden = false;
      $("#device-disconnect").hidden = false;
      setDeviceBadge(true, `已连接 · ${result.host}`);
      $("#device-compat").hidden = Boolean(result.capabilities?.batch_scan_isolation);
      toast("SSH 已验证，正在读取板端状态。");
      refreshDeviceStatus();
      if (deviceTimer) window.clearInterval(deviceTimer);
      deviceTimer = window.setInterval(refreshDeviceStatus, 1800);
    } catch (error) {
      deviceConnected = false;
      $("#scan-controls").hidden = true;
      setDeviceBadge(false, "连接失败");
      toast(error.message, true);
    } finally {
      $("#device-connect").disabled = false;
    }
  }

  async function refreshDeviceStatus() {
    if (!deviceConnected) return;
    try {
      const state = await deviceApi("/api/device/status");
      const board = state.board || {};
      const progress = board.progress || {};
      const done = Number(progress.done || 0);
      const total = Number(progress.total || 0);
      const ratio = total ? Math.min(100, Math.round(done * 100 / total)) : 0;
      const scanStateText = {
        scanning: `香橙派正在扫描：${done} / ${total} 帧`,
        done: `扫描完成：${done} / ${total} 帧，可以回传。`,
        stopped: `扫描已停止：已完成 ${done} / ${total} 帧，可以回传已完成图像。`,
        error: `扫描出现错误：${board.last_error || "请检查香橙派状态。"}`,
      };
      $("#processing-scan-state").textContent = scanStateText[board.scan_state] || "先在“香橙派控制”页连接设备并完成扫描。";
      $("#device-progress-label").textContent = ({
        scanning: "扫描进行中", done: "扫描完成", stopped: "扫描已停止", error: "扫描异常",
      })[board.scan_state] || (board.connected ? "设备待命" : "载物台未连接");
      $("#device-progress-value").textContent = `${done} / ${total}`;
      $("#device-progress-bar").style.width = `${ratio}%`;
      const position = board.position_mm || {};
      $("#device-position").textContent = `载物台位置：X ${position.x ?? "—"} mm · Y ${position.y ?? "—"} mm`;
      const safeBatchScan = Boolean(state.capabilities?.batch_scan_isolation);
      $("#scan-start").disabled = Boolean(board.scanning) || !safeBatchScan;
      $("#device-disconnect").disabled = Boolean(board.scanning);
      $("#device-compat").hidden = safeBatchScan;
      $("#scan-stop").disabled = !board.scanning;
      $("#scan-pull").disabled = !["done", "stopped"].includes(board.scan_state) || state.transfer?.status === "running";
      $("#scan-pull").textContent = state.transfer?.status === "done" ? "再次回传" : "回传到电脑";
      if (board.last_error) $("#transfer-status").textContent = `板端信息：${board.last_error}`;
      if (state.transfer?.message) $("#transfer-status").textContent = state.transfer.message;
      const preview = $("#device-preview");
      if (!preview.classList.contains("visible")) {
        preview.classList.add("visible");
        $("#device-preview-empty").hidden = true;
      }
      preview.src = `/api/device/frame?t=${Date.now()}`;
    } catch (error) {
      setDeviceBadge(false, "设备暂时离线");
      $("#transfer-status").textContent = error.message;
    }
  }

  async function startDeviceScan() {
    const rows = Number($("#scan-rows").value);
    const cols = Number($("#scan-cols").value);
    const pitch = Number($("#scan-pitch").value);
    const mode = $("#scan-mode").value;
    if (!window.confirm(`将开始一轮新的 ${rows} 行 × ${cols} 列扫描，步距 ${pitch} mm。载物台会自动移动，确认扫描区域已准备好后继续。`)) return;
    $("#scan-start").disabled = true;
    try {
      const result = await deviceApi("/api/device/scan", { rows, cols, pitch_mm: pitch, mode });
      $("#transfer-status").textContent = `批次 ${result.batch_id}：${result.message || "扫描已开始。"}`;
      refreshDeviceStatus();
    } catch (error) {
      $("#scan-start").disabled = false;
      toast(error.message, true);
    }
  }

  async function stopDeviceScan() {
    if (!window.confirm("停止当前扫描？已完成的照片会保留在本轮批次中。")) return;
    $("#scan-stop").disabled = true;
    try {
      const result = await deviceApi("/api/device/stop", {});
      $("#transfer-status").textContent = result.message || "停止指令已发送。";
      refreshDeviceStatus();
    } catch (error) {
      toast(error.message, true);
      $("#scan-stop").disabled = false;
    }
  }

  async function pullDeviceBatch() {
    $("#scan-pull").disabled = true;
    $("#transfer-status").textContent = "正在开始安全回传…";
    try {
      await deviceApi("/api/device/pull", {});
      if (transferTimer) window.clearInterval(transferTimer);
      transferTimer = window.setInterval(async () => {
        try {
          const state = await deviceApi("/api/device/transfer");
          $("#transfer-status").textContent = `${state.message} ${state.progress}%`;
          if (state.status === "done") {
            window.clearInterval(transferTimer);
            transferTimer = null;
            pathInput.value = state.output_dir;
            await probeBatch();
            toast("批次已回传并通过预检，可以开始拼接。");
          } else if (state.status === "error") {
            window.clearInterval(transferTimer);
            transferTimer = null;
            $("#scan-pull").disabled = false;
            toast(state.message, true);
          }
        } catch (error) {
          $("#transfer-status").textContent = error.message;
        }
      }, 700);
    } catch (error) {
      $("#scan-pull").disabled = false;
      toast(error.message, true);
    }
  }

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
    const reconstructionView = view !== "total";
    if (reconstructionView && !result.mask_views) view = "total";
    currentView = view;
    document.querySelectorAll(".result-tab").forEach((tab) => tab.classList.toggle("selected", tab.dataset.view === view));
    const reconstruction = view !== "total";
    const filename = reconstruction
      ? `reconstruction/${encodeURIComponent(view)}`
      : encodeURIComponent(result.files.total);
    const src = `/runs/${encodeURIComponent(jobId)}/${filename}`;
    const captions = {
      total: ["Voronoi 最近帧去重", "原始像素比例预览"],
      mask: ["本轮纯掩膜重建", "从本轮去重总图生成"],
      boxed: ["本轮原图红框编号", "从本轮去重总图生成"],
      labeled: ["本轮掩膜红框汉字编号", "从本轮掩膜和目标表生成"],
    };
    $("#image-caption-title").textContent = captions[view][0];
    $("#image-caption-note").textContent = captions[view][1];
    document.querySelectorAll(".result-tab").forEach((tab) => {
      const unavailable = tab.dataset.view !== "total" && !result.mask_views;
      tab.disabled = unavailable;
      tab.title = unavailable ? "完成本轮掩膜重建后即可查看" : "";
    });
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
        toast("拼接和掩膜重建完成，四种本轮结果视图已就绪。");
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

  function switchPage(page) {
    const devicePage = page === "device";
    $("#device-page").hidden = !devicePage;
    $("#processing-page").hidden = devicePage;
    $("#device-page").classList.toggle("hidden", !devicePage);
    $("#processing-page").classList.toggle("hidden", devicePage);
    document.querySelectorAll(".page-tab").forEach((tab) => {
      const selected = tab.dataset.page === page;
      tab.classList.toggle("active", selected);
      tab.setAttribute("aria-selected", selected ? "true" : "false");
    });
  }
  document.querySelectorAll(".page-tab").forEach((tab) => {
    tab.addEventListener("click", () => switchPage(tab.dataset.page));
  });

  $("#device-connect").addEventListener("click", connectDevice);
  $("#device-disconnect").addEventListener("click", async () => {
    if (deviceTimer) window.clearInterval(deviceTimer);
    deviceTimer = null;
    deviceConnected = false;
    await deviceApi("/api/device/disconnect", {});
    $("#scan-controls").hidden = true;
    $("#device-disconnect").hidden = true;
    $("#device-compat").hidden = true;
    $("#device-preview").classList.remove("visible");
    $("#device-preview-empty").hidden = false;
    setDeviceBadge(false, "未连接");
  });
  $("#scan-start").addEventListener("click", startDeviceScan);
  $("#scan-stop").addEventListener("click", stopDeviceScan);
  $("#scan-pull").addEventListener("click", pullDeviceBatch);

  window.latestResult = null;
  window.addEventListener("load", () => {
    try {
      const saved = JSON.parse(localStorage.getItem("pc-app-device") || "{}");
      $("#device-host").value = saved.host || "";
      $("#device-http-port").value = saved.http_port || "8080";
      $("#device-ssh-port").value = saved.ssh_port || "22";
      $("#device-user").value = saved.username || "";
    } catch (_error) { /* 浏览器禁用本地存储时仍可手动填写 */ }
    if (pathInput.value) probeBatch();
    restoreJob();
  });
  // 保留当前结果，让用户切换四种可用视图。
  $("#panorama").addEventListener("load", () => {
    if (!$("#panorama").classList.contains("hidden")) $("#resolution-label").dataset.loaded = "1";
  });
})();
