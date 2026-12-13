# -*- coding: utf-8 -*-
"""PC 端显微扫描拼接工作台。"""

from __future__ import annotations

import json
import ipaddress
import os
import posixpath
import re
import socket
import subprocess
import sys
import threading
import uuid
import webbrowser
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

APP_DIR = Path(__file__).resolve().parent
DEPS_DIR = APP_DIR / ".deps"
if DEPS_DIR.is_dir():
    sys.path.insert(0, str(DEPS_DIR))

from flask import Flask, Response, abort, jsonify, render_template, request, send_file


PROJECT_ROOT = APP_DIR.parents[1]
STITCH_SCRIPT = (
    PROJECT_ROOT
    / "01_程序与模型"
    / "2026-12-01_荧光分析"
    / "tools"
    / "stitch_rowwise.py"
)
REBUILD_MASKS_SCRIPT = STITCH_SCRIPT.with_name("rebuild_masks.py")
ANNOTATE_MASK_SCRIPT = STITCH_SCRIPT.with_name("annotate_mask_red.py")
SAMPLE_BATCH = PROJECT_ROOT / "02_实验数据" / "2026-11-29_荧光扫描" / "第二组"
RUNS_DIR = APP_DIR / "runs"
LOCAL_DIR = APP_DIR / ".local"
KNOWN_HOSTS = LOCAL_DIR / "known_hosts"
TRANSFER_ROOT = PROJECT_ROOT / "02_实验数据" / "板端回传"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SAFE_OUTPUTS = {
    "panorama_v2.jpg",
    "panorama_v2_坐标.jpg",
    "panorama_v2_report.txt",
}
RECONSTRUCTION_VIEWS = {
    "mask": "重建_掩膜.png",
    "boxed": "重建_红框编号完整图.png",
    "labeled": "重建_掩膜_红框汉字编号.png",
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
_device_lock = threading.RLock()
_device: dict[str, Any] = {"connected": False}
_pending_host_keys: dict[str, Any] = {}
_transfer: dict[str, Any] = {"status": "idle", "progress": 0, "message": "等待回传。"}


def _clean_path(raw: str) -> Path:
    if not raw or not raw.strip():
        raise ValueError("请先选择或填写批次目录。")
    path = Path(raw.strip().strip('"')).expanduser().resolve()
    if not path.exists() or not path.is_dir():
        raise ValueError("找不到这个文件夹，请检查路径后重试。")
    return path


def _device_host(host: str) -> str:
    host = host.strip().strip("[]")
    if not host or len(host) > 253 or not re.fullmatch(r"[A-Za-z0-9.-]+", host):
        raise ValueError("请输入香橙派的局域网 IP 或主机名。")
    try:
        address = ipaddress.ip_address(host)
    except ValueError as exc:
        if not host.lower().endswith(".local"):
            raise ValueError("主机名请使用 orangepi.local 这类本地名称。") from exc
    else:
        if not (address.is_private or address.is_link_local):
            raise ValueError("设备地址必须是本地网络地址。")
    return host


def _host_alias(host: str, port: int) -> str:
    return host if port == 22 else f"[{host}]:{port}"


def _ssh_fingerprint(key: Any) -> str:
    import base64
    import hashlib

    digest = hashlib.sha256(key.asbytes()).digest()
    return "SHA256:" + base64.b64encode(digest).decode("ascii").rstrip("=")


def _probe_host_key(host: str, port: int) -> Any:
    import paramiko

    sock = socket.create_connection((host, port), timeout=6)
    transport = paramiko.Transport(sock)
    try:
        transport.start_client(timeout=6)
        return transport.get_remote_server_key()
    finally:
        transport.close()


def _known_host_key(host: str, port: int) -> Any | None:
    import paramiko

    if not KNOWN_HOSTS.is_file():
        return None
    alias = _host_alias(host, port)
    keys = paramiko.HostKeys(str(KNOWN_HOSTS))
    found = keys.lookup(alias)
    return next(iter(found.values())) if found else None


def _ssh_client(host: str, port: int, username: str, password: str):
    import paramiko

    client = paramiko.SSHClient()
    if KNOWN_HOSTS.is_file():
        client.load_host_keys(str(KNOWN_HOSTS))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    client.connect(
        hostname=host,
        port=port,
        username=username,
        password=password,
        timeout=8,
        banner_timeout=8,
        auth_timeout=8,
        look_for_keys=False,
        allow_agent=False,
    )
    return client


def _device_http(path: str, payload: dict[str, Any] | None = None, timeout: float = 5) -> dict[str, Any]:
    with _device_lock:
        if not _device.get("connected"):
            raise RuntimeError("请先连接香橙派。")
        host = _device["host"]
        port = _device["http_port"]
    url = f"http://{host}:{port}{path}"
    data = json.dumps(payload or {}).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"板端请求失败：{exc}") from exc


def _pull_scan_batch(batch_id: str) -> None:
    global _transfer
    with _device_lock:
        config = dict(_device)
    client = None
    sftp = None
    try:
        client = _ssh_client(
            config["host"], config["ssh_port"], config["username"], config["password"]
        )
        sftp = client.open_sftp()
        remote_session = config["session_file"]
        if not remote_session.startswith("/"):
            remote_session = posixpath.join(sftp.normalize("."), remote_session)
        remote_dir = posixpath.dirname(remote_session)
        with sftp.open(remote_session, "r") as stream:
            session = json.loads(stream.read().decode("utf-8-sig"))
        cells = session.get("cells") or {}
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        local_dir = TRANSFER_ROOT / f"{stamp}_{batch_id}"
        routes = (("orig", "01_原图"), ("json", "02_识别结果"), ("mark", "03_板端标记图"))
        tasks: list[tuple[str, Path]] = []
        for record in cells.values():
            if not isinstance(record, dict):
                continue
            for field, folder in routes:
                name = Path(str(record.get(field) or "")).name
                if not name or name in {".", ".."}:
                    continue
                tasks.append((name, local_dir / folder / name))
        total = len(tasks) + 1
        local_dir.mkdir(parents=True, exist_ok=False)
        (local_dir / "02_识别结果").mkdir()
        sftp.get(remote_session, str(local_dir / "02_识别结果" / "scan_session.json"))
        done = 1
        with _device_lock:
            _transfer.update(status="running", progress=100 * done // total, message="已回传扫描记录。")
        for name, destination in tasks:
            destination.parent.mkdir(parents=True, exist_ok=True)
            remote = posixpath.join(remote_dir, name)
            expected = sftp.stat(remote).st_size
            sftp.get(remote, str(destination))
            if destination.stat().st_size != expected:
                raise OSError(f"文件大小校验失败：{name}")
            done += 1
            with _device_lock:
                _transfer.update(
                    progress=100 * done // total,
                    message=f"正在回传 {done - 1}/{len(tasks)}：{name}",
                )
        with _device_lock:
            _transfer.update(
                status="done", progress=100, message=f"回传完成：{len(tasks)} 个文件。",
                output_dir=str(local_dir),
            )
    except Exception as exc:  # noqa: BLE001
        with _device_lock:
            _transfer.update(status="error", message=f"回传失败：{exc}")
    finally:
        if sftp is not None:
            sftp.close()
        if client is not None:
            client.close()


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
                "PYTHONIOENCODING": "utf-8",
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
        if not report_path.is_file() or not total_path.is_file():
            raise RuntimeError("拼接结束，但缺少总图或报告文件。")

        for script in (REBUILD_MASKS_SCRIPT, ANNOTATE_MASK_SCRIPT):
            if not script.is_file():
                raise RuntimeError(f"找不到掩膜处理脚本：{script}")

        reconstruction_dir = output_dir / "02_掩膜重建"
        rebuild_command = [
            sys.executable, "-u", str(REBUILD_MASKS_SCRIPT),
            "--dir", batch["root"],
            "--canvas", str(total_path),
            "--out-dir", str(reconstruction_dir),
            "--layout", "structured",
            "--board-mm", "20",
            "--th-low", "1.40",
            "--th-seed", "2.2",
            "--g-floor", "24",
            "--g-seed", "45",
            "--min-area", "200",
            "--min-area-b", "500",
            "--line-pad", "12",
            "--outside-margin", "40",
            "--edge-inset", "30",
            "--drop-blob-area", "400",
            "--drop-blob-aspect", "1.8",
            "--classes", "2",
            "--fiber-fill", "0.25",
            "--fiber-fill-min-um", "150",
        ]
        commands = [
            ("正在从本轮总图重建掩膜", rebuild_command),
            ("正在生成掩膜汉字编号图", [
                sys.executable, "-u", str(ANNOTATE_MASK_SCRIPT),
                "--dir", str(reconstruction_dir),
                "--mask", str(reconstruction_dir / "02_总图" / RECONSTRUCTION_VIEWS["mask"]),
                "--csv", str(reconstruction_dir / "04_表格" / "重建_目标表.csv"),
                "--out", str(reconstruction_dir / "02_总图" / RECONSTRUCTION_VIEWS["labeled"]),
            ]),
        ]
        for index, (message, command) in enumerate(commands, start=1):
            with _lock:
                if _job.get("id") == job_id:
                    _job["progress"] = 65 if index == 1 else 90
                    _job["message"] = message
            _append_log(job_id, f"开始：{message}")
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
                    "PYTHONIOENCODING": "utf-8",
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
            if process.wait() != 0:
                raise RuntimeError(f"{message}失败。请展开运行日志查看原因。")

        reconstruction_total = reconstruction_dir / "02_总图"
        if not all((reconstruction_total / filename).is_file() for filename in RECONSTRUCTION_VIEWS.values()):
            raise RuntimeError("掩膜流程结束，但四种结果图未全部生成。请展开运行日志查看原因。")

        result = {
            "output_dir": str(output_dir),
            "files": {"total": total_path.name},
            "mask_views": True,
            "summary": _parse_report(report_path),
        }
        with _lock:
            if _job.get("id") == job_id:
                _job["status"] = "done"
                _job["progress"] = 100
                _job["message"] = "拼接完成，结果已保存到独立输出目录。"
                _job["result"] = result
                _job["logs"].append("完成：去重总图、纯掩膜图和两张编号图均由本轮数据生成。")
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
        app_version="PC · 设备联控与拼接",
    )


@app.get("/api/sample")
def sample_path():
    return jsonify({"path": str(SAMPLE_BATCH), "exists": SAMPLE_BATCH.is_dir()})


@app.post("/api/device/connect")
def device_connect():
    payload = request.get_json(silent=True) or {}
    try:
        host = _device_host(str(payload.get("host") or ""))
        http_port = int(payload.get("http_port") or 8080)
        ssh_port = int(payload.get("ssh_port") or 22)
        username = str(payload.get("username") or "").strip()
        password = str(payload.get("password") or "")
        if not (1 <= http_port <= 65535 and 1 <= ssh_port <= 65535):
            raise ValueError("端口范围必须为 1 到 65535。")
        if not username or not password:
            raise ValueError("请输入 SSH 用户名和密码。")
        remote_key = _probe_host_key(host, ssh_port)
        known_key = _known_host_key(host, ssh_port)
        if known_key is None:
            _pending_host_keys[f"{host}:{ssh_port}"] = remote_key
            return jsonify({"trust_required": True, "fingerprint": _ssh_fingerprint(remote_key)})
        if known_key.asbytes() != remote_key.asbytes():
            return jsonify({"error": "设备 SSH 指纹已变化，请确认设备身份后再更新信任记录。"}), 409
        client = _ssh_client(host, ssh_port, username, password)
        client.close()
        with _device_lock:
            _device.update(
                connected=True, host=host, http_port=http_port, ssh_port=ssh_port,
                username=username, password=password,
            )
        try:
            board = _device_http("/api/stage/status")
        except Exception:
            with _device_lock:
                _device.clear()
                _device["connected"] = False
            raise
        try:
            capabilities = _device_http("/api/capabilities")
        except Exception:
            capabilities = {}
        with _device_lock:
            _device["batch_scan_isolation"] = bool(capabilities.get("batch_scan_isolation"))
        return jsonify({"connected": True, "host": host, "board": board, "capabilities": capabilities})
    except (ValueError, OSError, RuntimeError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"SSH 连接失败：{exc}"}), 502


@app.post("/api/device/trust")
def device_trust():
    payload = request.get_json(silent=True) or {}
    try:
        host = _device_host(str(payload.get("host") or ""))
        port = int(payload.get("ssh_port") or 22)
        key = _pending_host_keys.pop(f"{host}:{port}", None)
        if key is None or payload.get("fingerprint") != _ssh_fingerprint(key):
            return jsonify({"error": "待确认的设备指纹已失效，请重新连接。"}), 409
        import paramiko

        LOCAL_DIR.mkdir(parents=True, exist_ok=True)
        keys = paramiko.HostKeys(str(KNOWN_HOSTS)) if KNOWN_HOSTS.is_file() else paramiko.HostKeys()
        keys.add(_host_alias(host, port), key.get_name(), key)
        keys.save(str(KNOWN_HOSTS))
        return jsonify({"ok": True})
    except (ValueError, OSError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/device/disconnect")
def device_disconnect():
    with _device_lock:
        _device.clear()
        _device["connected"] = False
    return jsonify({"ok": True})


@app.get("/api/device/status")
def device_status():
    try:
        board = _device_http("/api/stage/status")
        scan = board.get("scan_info") or {}
        with _device_lock:
            if board.get("scan_state") in {"done", "stopped", "error"} and _device.get("batch_id"):
                _device["session_file"] = scan.get("session_file") or _device.get("session_file")
        with _device_lock:
            capabilities = {"batch_scan_isolation": bool(_device.get("batch_scan_isolation"))}
        return jsonify({"connected": True, "board": board, "capabilities": capabilities, "transfer": dict(_transfer)})
    except Exception as exc:  # noqa: BLE001
        return jsonify({"connected": False, "error": str(exc), "transfer": dict(_transfer)})


@app.get("/api/device/frame")
def device_frame():
    try:
        with _device_lock:
            if not _device.get("connected"):
                abort(404)
            host, port = _device["host"], _device["http_port"]
        req = urllib.request.Request(f"http://{host}:{port}/api/frame?w=960")
        with urllib.request.urlopen(req, timeout=3) as response:
            return Response(response.read(), mimetype=response.headers.get_content_type())
    except (OSError, urllib.error.URLError):
        abort(503)


@app.post("/api/device/scan")
def device_scan():
    global _transfer
    payload = request.get_json(silent=True) or {}
    try:
        rows, cols = int(payload.get("rows") or 6), int(payload.get("cols") or 5)
        pitch = float(payload.get("pitch_mm") or 2.3)
        mode = str(payload.get("mode") or "ir")
        if mode not in {"ir", "vis"} or not 1 <= rows <= 8 or not 1 <= cols <= 8 or not 0.1 <= pitch <= 20:
            raise ValueError("扫描参数超出允许范围。")
        with _device_lock:
            if not _device.get("connected"):
                raise ValueError("请先连接香橙派。")
            if not _device.get("batch_scan_isolation"):
                raise ValueError("板端程序尚未更新，暂不能从电脑发起扫描；请先部署配套更新以避免覆盖旧扫描文件。")
        current = _device_http("/api/stage/status")
        if current.get("scanning"):
            raise ValueError("香橙派当前已有扫描任务，请等它结束后再发起新扫描。")
        mode_result = _device_http("/api/mode", {"mode": mode})
        if not mode_result.get("ok"):
            raise RuntimeError(mode_result.get("message") or "切换采集模式失败。")
        batch_id = datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
        result = _device_http("/api/stage/scan", {
            "action": "start", "rows": rows, "cols": cols, "pitch_mm": pitch,
            "resume": False, "batch_id": batch_id,
        })
        if not result.get("ok"):
            raise RuntimeError(result.get("message") or "板端拒绝启动扫描。")
        with _device_lock:
            _device["batch_id"] = batch_id
            _device["session_file"] = None
            _transfer = {"status": "idle", "progress": 0, "message": "等待本轮扫描完成后回传。"}
        return jsonify({"ok": True, "batch_id": batch_id, "message": result.get("message")})
    except (ValueError, RuntimeError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/device/stop")
def device_stop():
    try:
        result = _device_http("/api/stage/stop", {})
        return jsonify(result)
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/device/pull")
def device_pull():
    global _transfer
    try:
        board = _device_http("/api/stage/status")
        if board.get("scan_state") not in {"done", "stopped"}:
            return jsonify({"error": "扫描尚未完成或已停止，暂不能回传。"}), 409
        info = board.get("scan_info") or {}
        with _device_lock:
            batch_id = _device.get("batch_id")
            session_file = info.get("session_file")
            if not session_file and batch_id:
                session_file = f"out/batches/{batch_id}/{info.get('mode', 'ir')}/scan_session.json"
            if not session_file:
                raise ValueError("没有找到本轮扫描记录。")
            if _transfer.get("status") == "running":
                return jsonify({"error": "已有回传任务在运行。"}), 409
            _device["session_file"] = session_file
            _transfer = {"status": "running", "progress": 0, "message": "正在连接并读取扫描记录。"}
        thread = threading.Thread(target=_pull_scan_batch, args=(str(batch_id or uuid.uuid4().hex[:8]),), daemon=True)
        thread.start()
        return jsonify({"ok": True})
    except (ValueError, RuntimeError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/api/device/transfer")
def device_transfer_status():
    with _device_lock:
        return jsonify(dict(_transfer))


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


@app.get("/runs/<job_id>/reconstruction/<view>")
def reconstruction_file(job_id: str, view: str):
    if view not in RECONSTRUCTION_VIEWS:
        abort(404)
    with _lock:
        result = _job.get("result") if _job.get("id") == job_id else None
    if not result or not result.get("mask_views"):
        abort(404)
    path = Path(result["output_dir"]) / "02_掩膜重建" / "02_总图" / RECONSTRUCTION_VIEWS[view]
    if not path.is_file():
        abort(404)
    return send_file(path, conditional=True)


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
