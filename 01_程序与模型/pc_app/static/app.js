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
  let currentResult = null;
  let busy = false;
  let probeVersion = 0;
  let connection = 0;
  let polling = false;
  let pageNumber = 1;
  const preset = $("#preset");
  const historySelect = $("#history");
  const preview = $("#device-preview");
  const previewEmpty = $("#device-preview-empty");
  let pollTimer = null;
  let deviceTimer = null;
  let transferTimer = null;
  let deviceConnected = false;
  let defaultDevice = {};

  function updateSavedPassword() {
    const available = Boolean(defaultDevice.has_saved_password) &&
      $("#device-user").value.trim() === defaultDevice.username;
    $("#saved-password-row").hidden = !defaultDevice.has_saved_password;
    $("#use-saved-password").disabled = !available;
    $("#use-saved-password").checked = available;
    $("#device-password").placeholder = available ? "已配置本机默认密码，可留空" : "请输入当前账号密码";
  }

  function devicePayload() {
    return {
      host: $("#device-host").value.trim(),
      http_port: Number($("#device-http-port").value || 8080),
      ssh_port: Number($("#device-ssh-port").value || 22),
      username: $("#device-user").value.trim(),
      password: $("#device-password").value,
      use_saved_password: !$("#use-saved-password").disabled && $("#use-saved-password").checked,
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
    if (!credentials.host || !credentials.username || (!credentials.password && !credentials.use_saved_password)) {
      toast("请填写设备地址、SSH 用户名和密码。", true);
      return;
    }
    try { rememberDevice(); } catch { /* 禁用浏览器存储时仍可连接 */ }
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
      connection++;
      $("#device-host").readOnly = true;
      $("#scan-start").disabled = true;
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
      $("#device-connect").disabled = deviceConnected;
    }
  }

  async function refreshDeviceStatus() {
    if (!deviceConnected || polling) return;
    polling = true;
    const version = connection;
    try {
      const state = await deviceApi("/api/device/status");
      if (version !== connection) return;
      if (!state.connected) throw new Error(state.error || "香橙派暂时离线");
      setDeviceBadge(true, "已连接 · " + $("#device-host").value);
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
      $("#scan-start").disabled = Boolean(board.scanning) || !safeBatchScan || state.transfer?.status === "running";
      $("#device-disconnect").disabled = Boolean(board.scanning);
      $("#device-compat").hidden = safeBatchScan;
      $("#scan-stop").disabled = !board.scanning;
      $("#scan-pull").disabled = !["done", "stopped"].includes(board.scan_state) || state.transfer?.status === "running";
      $("#scan-pull").textContent = state.transfer?.status === "done" ? "再次回传" : "回传到电脑";
      if (state.transfer?.message && !transferTimer) $("#transfer-status").textContent = state.transfer.message;
      if (progress.failed) $("#processing-scan-state").textContent += " 拍摄失败 " + progress.failed + " 帧，请核对原图。";
      if (board.last_error) $("#transfer-status").textContent = "板端信息：" + board.last_error;
      refreshFrame();
    } catch (error) {
      if (version !== connection) return;
      setDeviceBadge(false, "设备暂时离线");
      $("#scan-start").disabled = $("#scan-pull").disabled = true;
      $("#device-disconnect").disabled = false;
      $("#transfer-status").textContent = error.message;
      hideFrame("设备暂时离线", "连接恢复后自动刷新");
    } finally {
      if (version === connection) polling = false;
    }
  }

  function hideFrame(title, hint) {
    preview.classList.remove("visible");
    previewEmpty.hidden = false;
    previewEmpty.querySelector("strong").textContent = title;
    previewEmpty.querySelector("span").textContent = hint;
  }

  function refreshFrame() {
    if (deviceConnected && !document.hidden && !$("#device-page").hidden && preview.complete) {
      preview.src = "/api/device/frame?t=" + Date.now();
    }
  }
  preview.onload = () => {
    if (!deviceConnected) return;
    preview.classList.add("visible");
    previewEmpty.hidden = true;
  };
  preview.onerror = () => {
    if (deviceConnected) hideFrame("暂时没有画面", "请确认相机已开启，工作台会自动重试");
  };
  document.addEventListener("visibilitychange", refreshFrame);

  async function disconnectDevice() {
    connection++;
    deviceConnected = polling = false;
    window.clearInterval(deviceTimer);
    window.clearInterval(transferTimer);
    deviceTimer = transferTimer = null;
    preview.removeAttribute("src");
    hideFrame("等待连接设备", "连接同一局域网的香橙派后显示画面");
    $("#device-password").value = "";
    $("#device-host").readOnly = false;
    $("#scan-controls").hidden = $("#device-disconnect").hidden = $("#device-compat").hidden = true;
    $("#scan-pull").disabled = $("#scan-start").disabled = $("#scan-stop").disabled = true;
    $("#scan-pull").textContent = "回传最近扫描";
    $("#device-position").textContent = "载物台位置：—";
    $("#processing-scan-state").textContent = "请先连接香橙派并完成扫描。";
    $("#device-progress-label").textContent = "等待扫描";
    $("#device-progress-value").textContent = "0 / 0";
    $("#device-progress-bar").style.width = "0%";
    $("#transfer-status").textContent = "等待回传。";
    setDeviceBadge(false, "未连接");
    try {
      await deviceApi("/api/device/disconnect", {});
    } catch (error) {
      toast("本页已复位，服务端断开失败：" + error.message, true);
    } finally {
      $("#device-connect").disabled = false;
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
    const version = connection;
    $("#scan-pull").disabled = true;
    $("#transfer-status").textContent = "正在开始安全回传…";
    try {
      await deviceApi("/api/device/pull", {});
      if (version !== connection) return;
      if (transferTimer) window.clearInterval(transferTimer);
      let reading = false;
      transferTimer = window.setInterval(async () => {
        if (reading) return;
        reading = true;
        try {
          const state = await deviceApi("/api/device/transfer");
          if (version !== connection) return;
          $("#transfer-status").textContent = `${state.message} ${state.progress}%`;
          if (state.status === "done") {
            window.clearInterval(transferTimer);
            transferTimer = null;
            pathInput.value = state.output_dir;
            await probeBatch();

          } else if (state.status === "error") {
            window.clearInterval(transferTimer);
            transferTimer = null;
            $("#scan-pull").disabled = false;
            toast(state.message, true);
          }
        } catch (error) {
          if (version === connection) $("#transfer-status").textContent = error.message;
        } finally {
          reading = false;
        }
      }, 700);
    } catch (error) {
      if (version !== connection) return;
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
    $("#mode-label").textContent = ({ir:"荧光",vis:"可见光",unknown:"未记录采集模式"})[probe.mode];
    $("#options").reset();
    preset.value = probe.mode === "ir" ? "fluorescence" : "stitch";
    preset.disabled = probe.mode === "vis";
    updatePreset();
    runButton.disabled = busy;
  }

  async function probeBatch() {
    const version = ++probeVersion;
    clearProbe();
    setPreflightMessage("正在读取批次", "检查 session 与原图路径");
    runButton.disabled = true;
    try {
      const result = await api("/api/probe", { path: pathInput.value });
      if (version === probeVersion) renderProbe(result);
    } catch (error) {
      if (version !== probeVersion) return;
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

  function setRunBusy(running) {
    busy = running;
    historySelect.disabled = busy;
    $("#options").inert = busy;
    $("#batch-path").readOnly = busy;
    $("#probe-button").disabled = $("#sample-button").disabled = $("#browse-button").disabled = busy;
    runButton.disabled = busy || !latestProbe;
    runLabel.textContent = busy ? "正在处理…" : "开始拼接去重";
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

  function updatePreset() {
    const custom = preset.value === "custom";
    $("#fields").disabled = !custom;
    $("#settings").hidden = preset.value === "stitch";
    $("#settings").open = custom;
    if (preset.value === "fluorescence") $("#options").reset();
    $("#preset-help").textContent = ({
      stitch: latestProbe?.mode === "vis" ? "可见光仅拼接，不执行荧光识别。" : "跳过荧光分析，只生成全景与拼接报告。",
      fluorescence: "20 mm 板框 · 纤维和颗粒两类。更换倍率后请检查标定。",
      custom: "仅用于荧光样本。参数与本轮结果一起保存。",
    })[preset.value];
  }

  function fileUrl(key, download = false) {
    return "/runs/" + currentJobId + "/" + key + (download ? "?download=1" : "");
  }

  function setImageView(key) {
    if (!currentResult?.files[key]) return;
    document.querySelectorAll(".result-tab").forEach((tab) => {
      const selected = tab.dataset.view === key;
      tab.classList.toggle("selected", selected);
      tab.setAttribute("aria-selected", String(selected));
      tab.disabled = !currentResult.files[tab.dataset.view];
      tab.title = tab.disabled ? "本轮没有生成该图" : "";
      if (selected) $("#panorama").alt = tab.textContent;
    });
    $("#panorama").src = fileUrl(key);
    $("#panorama").classList.remove("hidden");
    $("#zoom-link").href = fileUrl(key);
    $("#save-image").href = fileUrl(key, true);
    $("#zoom-link").hidden = $("#save-image").hidden = false;
  }

  const number = value => Number(value).toFixed(2);
  function element(tag, text) {
    const node = document.createElement(tag);
    node.textContent = text;
    return node;
  }

  async function showTargets(page) {
    const job = currentJobId;
    pageNumber = page;
    $("#prev").disabled = $("#next").disabled = true;
    $("#targets").replaceChildren();
    $("#page-info").textContent = "正在读取…";
    try {
      const data = await api("/api/runs/" + job + "/targets?page=" + page);
      if (job !== currentJobId || page !== pageNumber) return;
      for (const row of data.rows) {
        const tr = document.createElement("tr");
        const values = [row.code, row.cat, row.area_px, number(row.eq_d_um), number(row.long_um),
          number(row.short_um), number(row.cx_px) + " / " + number(row.cy_px)];
        tr.append(...values.map(value => element("td", value)));
        $("#targets").append(tr);
      }
      const pages = Math.max(1, Math.ceil(data.total / data.size));
      $("#page-info").textContent = data.total ? page + " / " + pages + " 页 · " + data.total + " 条" : "无目标记录";
      $("#prev").disabled = page === 1;
      $("#next").disabled = page >= pages;
    } catch (error) {
      if (job === currentJobId) $("#page-info").textContent = "目标表读取失败";
    }
  }

  function showStats(result) {
    $("#analysis").hidden = false;
    document.querySelectorAll("[data-file]").forEach(link => {
      link.hidden = !result.files[link.dataset.file];
      link.href = fileUrl(link.dataset.file, true);
    });
    const stats = result.stats;
    $("#metrics").hidden = !stats;
    if (!stats) return;
    const [low, mid, high] = stats.diameters;
    const p = result.params.params;
    const categories = p?.classes === 4 || "球状" in stats.counts || "碎片" in stats.counts ?
      ["纤维", "颗粒", "碎片", "球状"] : ["纤维", "颗粒"];
    const entries = [["目标总数", stats.total], ...categories.map(name => [name, stats.counts[name] || 0]),
      ["中位当量直径 µm", stats.total ? number(mid) : "—"],
      ["当量直径范围 µm", stats.total ? number(low) + " – " + number(high) : "—"]];
    $("#stats").replaceChildren(...entries.map(([name, value]) => {
      const block = document.createElement("div");
      block.append(element("span", name), element("strong", value));
      return block;
    }));
    const labels = ["＜ 50", "50 – ＜100", "100 – ＜200", "200 – ＜500", "≥ 500"];
    $("#distribution").replaceChildren(...stats.bins.map((count, index) => {
      const row = document.createElement("div");
      const bar = document.createElement("div");
      const fill = document.createElement("i");
      fill.style.width = (100 * count / Math.max(1, ...stats.bins)) + "%";
      bar.append(fill);
      row.append(element("span", labels[index]), bar, element("b", count));
      return row;
    }));
    $("#calibration").textContent = result.calibration || "未找到标定来源，请核对原报告。";
    $("#method").textContent = p ? `荧光分割 · ${p.classes} 类 · 低阈值 ${p.th_low} · 亮种子 ${p.th_seed} · 最小面积 ${p.min_area} px² · 内缩 ${p.edge_inset} px` : "旧版运行未记录参数，请查阅重建报告。";
    showTargets(1);
  }

  function showResult(result, jobId) {
    currentJobId = jobId;
    currentResult = result;
    historySelect.value = jobId;
    const summary = result.summary;
    const canvas = summary.canvas || [];
    const edges = summary.edges || {};
    const overlap = summary.overlap || {};
    $("#summary-canvas").textContent = canvas.length ? `${canvas[0]} × ${canvas[1]} px` : "报告缺少画布尺寸";
    $("#summary-edges").textContent = `${edges.sift ?? "—"} / ${edges.prior ?? "—"}`;
    $("#summary-rms").textContent = summary.rms === undefined ? "—" : `${summary.rms.toFixed(2)} px`;
    $("#summary-overlap").textContent = overlap.x_pct === undefined ? "—" : `${overlap.x_pct.toFixed(1)}% / ${overlap.y_pct.toFixed(1)}%`;
    $("#result-title").textContent = "全景结果";
    $("#result-source").hidden = false;
    $("#result-source").textContent = (result.params.batch?.root || "旧版运行") + " · " + jobId;
    $("#resolution-label").textContent = canvas.length ? canvas.join(" × ") + " px" : "查看报告了解尺寸";
    $("#preview-empty").classList.add("hidden");
    $("#open-output").disabled = false;
    $("#coordinate").hidden = !result.files.coordinate;
    $("#coordinate").href = fileUrl("coordinate");
    const hint = result.warning || (result.stats?.total === 0 ? "本轮未检出符合阈值的目标，已保留纯掩膜和总图。" :
      !result.stats ? "仅展示拼接结果，本轮无目标统计。" : "");
    $("#result-note").textContent = hint;
    $("#result-note").hidden = !hint;
    setImageView("total");
    showStats(result);
    setRunBusy(false);
    setStatus(result.warning ? "error" : "done", result.warning ? "部分完成" : "已完成");
  }

  async function loadHistory() {
    try {
      const list = await api("/api/runs");
      historySelect.replaceChildren(new Option("选择运行记录", ""), ...list.map(item =>
        new Option(item.time + " · " + item.label + (item.state === "partial" ? "（部分完成）" : ""), item.id)));
      if (currentResult) historySelect.value = currentJobId;
    } catch (error) {
      toast("历史记录读取失败。", true);
    }
  }

  historySelect.addEventListener("change", async () => {
    const id = historySelect.value;
    if (!id || busy) return;
    try {
      const result = await api("/api/runs/" + id);
      if (busy || id !== historySelect.value) return;
      showResult(result, id);
      $("#run-progress").classList.add("hidden");
      lastLogCount = -1;
      renderLogs(["正在查看历史结果。当前输入与参数仅用于下次运行。", result.output_dir]);
    } catch (error) {
      toast(error.message, true);
    }
  });
  $("#prev").onclick = () => showTargets(pageNumber - 1);
  $("#next").onclick = () => showTargets(pageNumber + 1);
  $("#probe-button").onclick = probeBatch;
  preset.onchange = updatePreset;
  updatePreset();

  function resetResult() {
    currentResult = null;
    currentJobId = null;
    historySelect.value = "";
    for (const id of ["analysis","result-source","result-note","coordinate","save-image","zoom-link"]) {
      $("#" + id).hidden = true;
    }
    $("#result-title").textContent = "全景预览";
    $("#resolution-label").textContent = "等待结果";
    $("#panorama").classList.add("hidden");
    $("#panorama").removeAttribute("src");
    $("#open-output").disabled = true;
    document.querySelectorAll(".result-tab").forEach(tab => {
      tab.disabled = true;
      tab.classList.remove("selected");
    });
    document.querySelectorAll(".summary-cell strong").forEach(item => item.textContent = "—");
  }

  async function pollStatus() {
    if (!currentJobId) return;
    try {
      const state = await api("/api/status");
      if (state.id !== currentJobId) {
        setRunBusy(false);
        await restoreJob();
        return;
      }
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
        loadHistory();
        toast(state.message, Boolean(state.result.warning));
      } else if (state.status === "error") {
        setStatus("error", "需要处理");
        $("#busy-title").textContent = "拼接未完成";
        $("#busy-copy").textContent = state.message;
        $("#busy-overlay").classList.remove("hidden");
        $("#run-button-label").textContent = "重试拼接";
        toast(state.message || "拼接失败", true);
      }
    } catch (error) {
      setStatus("error", "连接中断，正在重试");
      pollTimer = window.setTimeout(pollStatus, 2500);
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
    if (busy) return;
    if (!$("#options").checkValidity()) {
      $("#settings").open = true;
      $("#options").reportValidity();
      return;
    }
    const params = Object.fromEntries(Array.from(new FormData($("#options")), ([key, value]) =>
      [key, value === "" ? null : Number(value)]));
    resetResult();
    setRunBusy(true);
    $("#busy-title").textContent = "正在建立全景";
    $("#busy-copy").textContent = "读取原图并启动配准流程…";
    $("#busy-overlay").classList.remove("hidden");
    $("#run-progress").classList.remove("hidden");
    $("#progress-bar").style.width = "1%";
    $("#progress-value").textContent = "1%";
    $("#progress-message").textContent = "准备启动拼接核心";
    $("#preview-empty").classList.add("hidden");
    $("#panorama").classList.add("hidden");

    $("#open-output").disabled = true;
    $("#log-count").textContent = "启动中";
    logContent.replaceChildren();
    lastLogCount = 0;
    setStatus("running", "启动中");
    try {
      const response = await api("/api/run", { path: pathInput.value, preset: preset.value, params });
      currentJobId = response.job_id;
      if (pollTimer) window.clearTimeout(pollTimer);
      pollStatus();
    } catch (error) {
      $("#busy-overlay").classList.add("hidden");
      setRunBusy(false);
      $("#run-progress").classList.add("hidden");
      $("#preview-empty").classList.remove("hidden");
      setStatus("error", "无法启动");
      runButton.disabled = false;
      toast(error.message, true);
      // 另一标签页可能已提交任务，以后端状态恢复忙碌界面。
      restoreJob();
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
  pathInput.addEventListener("input", () => {
    probeVersion++;
    clearProbe();
    setPreflightMessage("等待预检", "确认后开始读取");
  });
  runButton.addEventListener("click", startRun);
  document.querySelectorAll(".result-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      if (currentResult) setImageView(tab.dataset.view);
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
    if (devicePage) refreshFrame();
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
  $("#device-user").addEventListener("input", updateSavedPassword);
  $("#device-disconnect").addEventListener("click", disconnectDevice);
  $("#scan-start").addEventListener("click", startDeviceScan);
  $("#scan-stop").addEventListener("click", stopDeviceScan);
  $("#scan-pull").addEventListener("click", pullDeviceBatch);

  resetResult();
  window.addEventListener("load", async () => {
    $("#device-connect").disabled = true;
    try {
      defaultDevice = await deviceApi("/api/device/defaults");
    } catch (_error) { /* 默认配置不可用时仍可手动连接 */ }
    let saved = {};
    try {
      saved = JSON.parse(localStorage.getItem("pc-app-device") || "{}") || {};
    } catch (_error) { /* 浏览器禁用本地存储时仍可手动填写 */ }
    $("#device-host").value = saved.host || defaultDevice.host || "";
    $("#device-http-port").value = saved.http_port || defaultDevice.http_port || "8080";
    $("#device-ssh-port").value = saved.ssh_port || defaultDevice.ssh_port || "22";
    $("#device-user").value = saved.username || defaultDevice.username || "";
    updateSavedPassword();
    $("#device-connect").disabled = false;
    if (pathInput.value) probeBatch();
    loadHistory();
    restoreJob();
  });
})();
