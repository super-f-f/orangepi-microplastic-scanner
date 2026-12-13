# -*- coding: utf-8 -*-
"""PC 端显微扫描拼接工作台。"""

from __future__ import annotations

import json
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

from flask import Flask, abort, jsonify, render_template, request, send_file


PROJECT_ROOT = APP_DIR.parents[1]
STITCH_SCRIPT = (
    PROJECT_ROOT
    / "01_程序与模型"
    / "2026-12-01_荧光分析"
    / "tools"
    / "stitch_rowwise.py"
)
SAMPLE_BATCH = PROJECT_ROOT / "02_实验数据" / "2026-11-29_荧光扫描" / "第二组"
RUNS_DIR = APP_DIR / "runs"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SAFE_OUTPUTS = {
    "panorama_v2.jpg",
    "panorama_v2_坐标.jpg",
    "panorama_v2_report.txt",
}

app = Flask(__name__)
_lock = threading.RLock()
_job: dict[str, Any] = {
    "id": None,
    "status": "idle",
    "progress": 0,
    "message": "选择一个扫描批次开始。",
    "logs": [],
    "result": None,
}


def _clean_path(raw: str) -> Path:
    if not raw or not raw.strip():
        raise ValueError("请先选择或填写批次目录。")
    path = Path(raw.strip().strip('"')).expanduser().resolve()
    if not path.exists() or not path.is_dir():
        raise ValueError("找不到这个文件夹，请检查路径后重试。")
    return path


def _session_candidates(root: Path) -> list[Path]:
    candidates = [
        root / "scan_session.json",
        root / "02_识别结果" / "scan_session.json",
        root / "_stitch_input" / "scan_session.json",
    ]
    for child in sorted(root.iterdir(), key=lambda item: item.name.casefold()):
        if child.is_dir() and child.name not in {"04_拼接", "runs", "输出", "outputs"}:
            candidates.append(child / "scan_session.json")
    return [path for path in candidates if path.is_file()]


def _image_dirs(root: Path) -> list[Path]:
    candidates = [
        root / "grids",
        root / "原图",
        root / "01_原图",
        root / "-01原图",
        root / "_stitch_input" / "grids",
        root,
    ]
    for child in sorted(root.iterdir(), key=lambda item: item.name.casefold()):
        if child.is_dir() and child.name not in {"04_拼接", "runs", "输出", "outputs"}:
            candidates.append(child)
    seen: set[str] = set()
    result = []
    for path in candidates:
        key = str(path.resolve()).casefold()
        if key not in seen and path.is_dir():
            seen.add(key)
            result.append(path)
    return result


def inspect_batch(raw_path: str) -> dict[str, Any]:
    root = _clean_path(raw_path)
    session_paths = _session_candidates(root)
    if not session_paths:
        raise ValueError("没有找到 scan_session.json。请选择包含扫描记录的批次文件夹。")
    session_path = session_paths[0]
    try:
        session = json.loads(session_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"扫描记录无法读取：{exc}") from exc

    rows = int(session.get("rows") or 0)
    cols = int(session.get("cols") or 0)
    pitch = session.get("pitch_mm")
    cells = session.get("cells") or {}
    if not rows or not cols or not isinstance(cells, dict):
        raise ValueError("扫描记录缺少有效的 rows、cols 或 cells 信息。")

    image_dir = None
    file_index: dict[str, Path] = {}
    for candidate in _image_dirs(root):
        files = [
            path
            for path in candidate.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
            and re.match(r"grid_r\d+_c\d+", path.stem, re.IGNORECASE)
        ]
        if files:
            image_dir = candidate
            file_index = {path.name.casefold(): path for path in files}
            break
    if image_dir is None:
        raise ValueError("扫描记录已找到，但没有找到 grid_rXX_cYY 格式的原图。")

    found = []
    missing = []
    for cell in cells.values():
        try:
            row, col = int(cell["row"]), int(cell["col"])
        except (KeyError, TypeError, ValueError):
            continue
        original = Path(str(cell.get("orig") or f"grid_r{row:02d}_c{col:02d}.jpg")).name
        image = file_index.get(original.casefold())
        if image is None:
            stem = Path(original).stem.casefold()
            image = next((p for p in file_index.values() if p.stem.casefold() == stem), None)
        if image is None:
            missing.append(f"r{row:02d}c{col:02d} · {original}")
        else:
            found.append({"row": row, "col": col, "name": image.name})

    found.sort(key=lambda cell: (cell["row"], cell["col"]))
    expected = rows * cols
    if missing:
        raise ValueError(
            f"扫描记录需要 {expected} 帧，目前找到 {len(found)} 帧；缺少："
            + "、".join(missing[:8])
            + ("…" if len(missing) > 8 else "")
        )

    return {
        "root": str(root),
        "session_path": str(session_path.resolve()),
        "images_dir": str(image_dir.resolve()),
        "rows": rows,
        "cols": cols,
        "pitch_mm": float(pitch) if pitch is not None else None,
        "frame_count": len(found),
        "expected_count": expected,
        "frame_size": session.get("frame_size") or session.get("size"),
        "cells": found,
        "ready": len(found) == expected,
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
        match = re.search(r"第\s*(\d+)\s*行", line)
        if match:
            _job["progress"] = max(_job["progress"], min(70, 8 + int(match.group(1)) * 12))
            _job["message"] = f"正在处理第 {match.group(1)} 行"
        elif "总拼接" in line:
            _job["progress"] = max(_job["progress"], 68)
            _job["message"] = "正在解算全局位置并合成总图"


def _parse_report(report_path: Path) -> dict[str, Any]:
    text = report_path.read_text(encoding="utf-8-sig")
    patterns = {
        "frames": r"帧数:\s*(\d+)",
        "frame_size": r"帧尺寸:\s*(\d+)\s*x\s*(\d+)",
        "grid": r"网格:\s*(\d+)\s*行\s*x\s*(\d+)\s*列",
        "pitch_mm": r"标称步距:\s*([\d.]+)\s*mm",
        "overlap": r"重叠区:\s*X\s*([\d.]+)px\s*\(([\d.]+)%\)\s*Y\s*([\d.]+)px\s*\(([\d.]+)%\)",
        "canvas": r"画布:\s*(\d+)\s*x\s*(\d+)",
        "rms": r"全局对齐残差\s*RMS:\s*([\d.]+)px",
        "edges": r"边统计:\s*共\s*(\d+)\s*条，SIFT\s*成功\s*(\d+)\s*条，退回机械先验\s*(\d+)\s*条",
    }
    values: dict[str, Any] = {"text": text}
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        if not match:
            continue
        if key in {"frame_size", "grid", "canvas"}:
            values[key] = [int(part) for part in match.groups()]
        elif key == "overlap":
            parts = [float(part) for part in match.groups()]
            values[key] = {
                "x_px": parts[0], "x_pct": parts[1], "y_px": parts[2], "y_pct": parts[3]
            }
        elif key == "edges":
            values[key] = {
                "total": int(match.group(1)),
                "sift": int(match.group(2)),
                "prior": int(match.group(3)),
            }
        elif key == "rms":
            values[key] = float(match.group(1))
        elif key == "pitch_mm":
            values[key] = float(match.group(1))
        else:
            values[key] = int(match.group(1))
    return values


def _run_stitch(job_id: str, batch: dict[str, Any], output_dir: Path) -> None:
    with _lock:
        if _job.get("id") == job_id:
            _job["status"] = "running"
            _job["progress"] = 5
            _job["message"] = "正在载入扫描帧"

    output_dir.mkdir(parents=True, exist_ok=False)
    command = [
        sys.executable,
        "-u",
        str(STITCH_SCRIPT),
        "--dir",
        batch["root"],
        "--session",
        batch["session_path"],
        "--images-dir",
        batch["images_dir"],
        "--out-dir",
        str(output_dir),
    ]
    startupinfo = None
    creationflags = 0
    if os.name == "nt":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    try:
        process = subprocess.Popen(
            command,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env={
                **os.environ,
                "PYTHONPATH": os.pathsep.join(
                    filter(None, [str(DEPS_DIR) if DEPS_DIR.is_dir() else "", os.environ.get("PYTHONPATH", "")])
                ),
            },
            startupinfo=startupinfo,
            creationflags=creationflags,
        )
        with _lock:
            if _job.get("id") == job_id:
                _job["process"] = process
        assert process.stdout is not None
        for line in process.stdout:
            _append_log(job_id, line)
        return_code = process.wait()
        if return_code != 0:
            raise RuntimeError(f"拼接程序退出，代码 {return_code}。请展开运行日志查看原因。")

        report_path = output_dir / "panorama_v2_report.txt"
        total_path = output_dir / "panorama_v2.jpg"
        coordinate_path = output_dir / "panorama_v2_坐标.jpg"
        if not report_path.is_file() or not total_path.is_file() or not coordinate_path.is_file():
            raise RuntimeError("拼接结束，但缺少总图、坐标图或报告文件。")

        result = {
            "output_dir": str(output_dir),
            "files": {"total": total_path.name, "coordinate": coordinate_path.name},
            "summary": _parse_report(report_path),
        }
        with _lock:
            if _job.get("id") == job_id:
                _job["status"] = "done"
                _job["progress"] = 100
                _job["message"] = "拼接完成，结果已保存到独立输出目录。"
                _job["result"] = result
                _job["logs"].append("完成：总图、坐标核对图与拼接报告均已生成。")
    except Exception as exc:  # noqa: BLE001 - show a useful message in the local UI
        with _lock:
            if _job.get("id") == job_id:
                _job["status"] = "error"
                _job["progress"] = 100
                _job["message"] = str(exc)
                _job["logs"].append(f"错误：{exc}")
    finally:
        with _lock:
            if _job.get("id") == job_id:
                _job.pop("process", None)


@app.get("/")
def index():
    return render_template(
        "index.html",
        sample_path=str(SAMPLE_BATCH),
        app_version="M1 · 拼接工作台",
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
    except (ValueError, OSError) as exc:
        return jsonify({"error": str(exc)}), 400
    if not STITCH_SCRIPT.is_file():
        return jsonify({"error": f"找不到拼接核心：{STITCH_SCRIPT}"}), 500

    with _lock:
        if _job.get("status") == "running":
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
        args=(job_id, batch, output_dir),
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


@app.get("/runs/<job_id>/<filename>")
def run_file(job_id: str, filename: str):
    if filename not in SAFE_OUTPUTS:
        abort(404)
    with _lock:
        result = _job.get("result") if _job.get("id") == job_id else None
    if not result:
        abort(404)
    return send_file(Path(result["output_dir"]) / filename, conditional=True)


@app.post("/api/open-output")
def open_output():
    payload = request.get_json(silent=True) or {}
    job_id = str(payload.get("job_id") or "")
    with _lock:
        result = _job.get("result") if _job.get("id") == job_id else None
    if not result:
        return jsonify({"error": "暂时没有可打开的结果文件夹。"}), 404
    path = Path(result["output_dir"]).resolve()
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
