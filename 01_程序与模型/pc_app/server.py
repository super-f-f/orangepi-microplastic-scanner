# -*- coding: utf-8 -*-
"""PC 端显微扫描拼接工作台。"""

from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import threading
import uuid
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any

APP_DIR = Path(__file__).resolve().parent
DEPS_DIR = APP_DIR / ".deps"
if DEPS_DIR.is_dir():
    sys.path.insert(0, str(DEPS_DIR))
sys.path.insert(0, str(APP_DIR))

from flask import Flask, abort, jsonify, render_template, request, send_file

from batch_service import inspect_batch
from device_service import device
from pipeline_runner import FIELDS, PRESET, PROJECT_ROOT, STITCH_SCRIPT, parameters, run_pipeline
from results import FILES, find_file, read_params, read_targets, result_for, saved_runs

SAMPLE_BATCH = PROJECT_ROOT / "02_实验数据" / "2026-11-29_荧光扫描" / "第二组"
RUNS_DIR = APP_DIR / "runs"

app = Flask(__name__)
app.register_blueprint(device)
_lock = threading.RLock()
_job: dict[str, Any] = {
    "id": None,
    "status": "idle",
    "progress": 0,
    "message": "选择一个扫描批次开始。",
    "logs": [],
    "result": None,
}


def _append_log(job_id: str, line: str) -> None:
    line = line.rstrip()
    if not line:
        return
    with _lock:
        if _job.get("id") != job_id:
            return
        logs = _job.setdefault("logs", [])
        logs.append(line)
        if len(logs) > 500:
            del logs[:-500]
        if _job["progress"] >= 75:
            return
        match = re.search(r"第\s*(\d+)\s*行", line)
        if match:
            _job["progress"] = max(_job["progress"], min(70, 8 + int(match.group(1)) * 12))
            _job["message"] = f"正在处理第 {match.group(1)} 行"
        elif "总拼接" in line:
            _job["progress"] = max(_job["progress"], 68)
            _job["message"] = "正在解算全局位置并合成总图"


def _run_stitch(job_id, params, output_dir):
    def progress(value, message):
        with _lock:
            if _job["id"] == job_id:
                _job.update(status="running", progress=max(_job["progress"], value), message=message)
                _job["logs"].append(message)

    try:
        result = run_pipeline(output_dir, params, progress, lambda line: _append_log(job_id, line))
        message = result["warning"] or "已完成，结果已保存。"
        if result["stats"] is not None and not result["stats"]["total"] and not result["warning"]:
            message = "本轮未检出符合阈值的目标。"
        with _lock:
            if _job["id"] == job_id:
                _job.update(status="done", progress=100, message=message, result=result)
                _job["logs"].append(message)
    except Exception as exc:
        with _lock:
            if _job["id"] == job_id:
                _job.update(status="error", progress=100, message=str(exc))
                _job["logs"].append(f"处理失败：{exc}")


@app.get("/")
def index():
    return render_template(
        "index.html",
        sample_path=str(SAMPLE_BATCH) if SAMPLE_BATCH.is_dir() else "",
        fields=FIELDS, defaults=PRESET,
        app_version="PC · 设备联控与拼接",
    )


@app.get("/api/sample")
def sample_path():
    return jsonify({"path": str(SAMPLE_BATCH), "exists": SAMPLE_BATCH.is_dir()})


@app.post("/api/choose-directory")
def choose_directory():
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(title="选择显微扫描批次文件夹", mustexist=True)
        root.destroy()
        return jsonify({"path": selected})
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"无法打开系统文件夹选择器：{exc}"}), 500


@app.post("/api/probe")
def probe():
    payload = request.get_json(silent=True) or {}
    try:
        return jsonify(inspect_batch(str(payload.get("path") or "")))
    except (ValueError, OSError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/run")
def start_run():
    payload = request.get_json(silent=True) or {}
    try:
        batch = inspect_batch(str(payload.get("path") or ""))
        params = parameters(batch, payload)
    except (ValueError, OSError) as exc:
        return jsonify({"error": str(exc)}), 400
    if not STITCH_SCRIPT.is_file():
        return jsonify({"error": f"找不到拼接核心：{STITCH_SCRIPT}"}), 500

    with _lock:
        if _job.get("status") in ("queued", "running"):
            return jsonify({"error": "当前已有拼接任务在运行，请等待完成。"}), 409
        job_id = uuid.uuid4().hex[:12]
        _job.update(
            id=job_id,
            status="queued",
            progress=1,
            message="已创建拼接任务，准备启动核心流程。",
            logs=[
                f"批次：{batch['root']}",
                f"原图目录：{batch['images_dir']}",
                f"会话文件：{batch['session_path']}",
                f"帧数：{batch['frame_count']} / {batch['expected_count']} · "
                f"{batch['rows']}×{batch['cols']} · 步距 {batch['pitch_mm']} mm",
            ],
            result=None,
        )
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = RUNS_DIR / f"{datetime.now():%Y-%m-%d}_{job_id}_{stamp}"
    thread = threading.Thread(
        target=_run_stitch,
        args=(job_id, params, output_dir),
        name=f"stitch-{job_id}",
        daemon=True,
    )
    thread.start()
    return jsonify({"job_id": job_id})


@app.get("/api/status")
def status():
    with _lock:
        visible = {key: value for key, value in _job.items() if key != "process"}
        return jsonify(visible)


def _saved_folder(job_id):
    with _lock:
        if _job["id"] == job_id and _job["status"] != "done":
            abort(404)
    record = next(saved_runs(RUNS_DIR, job_id), None)
    if not record:
        abort(404)
    return record[0]


@app.get("/api/runs")
def history():
    records = []
    with _lock:
        active = _job["id"] if _job["status"] != "done" else None
    for folder, record in saved_runs(RUNS_DIR):
        if record["id"] == active:
            continue
        try:
            params = read_params(folder)
        except (ValueError, OSError):
            continue
        if params.get("state") in ("running", "error"):
            continue
        batch = params.get("batch", {})
        label = batch.get("batch_id") or Path(batch.get("root", "")).name
        records.append({**record, "label": label or "旧版记录", "state": params.get("state")})
    return jsonify(records)


@app.get("/api/runs/<job_id>")
def saved_result(job_id):
    try:
        return jsonify(result_for(_saved_folder(job_id)))
    except (OSError, ValueError):
        return jsonify({"error": "本次记录不完整，无法打开。"}), 422


@app.get("/api/runs/<job_id>/targets")
def targets(job_id):
    path = find_file(_saved_folder(job_id), "csv")
    if not path:
        abort(404)
    page = max(1, request.args.get("page", 1, type=int))
    rows = read_targets(path)
    size = 25
    return jsonify(rows=rows[(page - 1) * size:page * size], total=len(rows), size=size, page=page)


@app.get("/runs/<job_id>/<filename>")
@app.get("/runs/<job_id>/reconstruction/<filename>")
def run_file(job_id, filename):
    key = next((k for k, p in FILES.items() if p.name == filename), filename)
    path = find_file(_saved_folder(job_id), key)
    if not path:
        abort(404)
    return send_file(path, conditional=True, as_attachment=request.args.get("download") == "1")


@app.post("/api/open-output")
def open_output():
    payload = request.get_json(silent=True) or {}
    path = _saved_folder(str(payload.get("job_id") or ""))
    if os.name == "nt":
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])
    return jsonify({"ok": True})


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def main() -> None:
    if not STITCH_SCRIPT.is_file():
        raise SystemExit(f"找不到拼接核心脚本：{STITCH_SCRIPT}")
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    threading.Timer(0.8, lambda: webbrowser.open_new_tab(url)).start()
    print(f"微塑料显微扫描工作台已启动：{url}")
    print("仅监听本机地址；关闭此窗口即可停止服务。")
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
