"""香橙派连接、批次控制与文件回传。"""

from __future__ import annotations

import ipaddress
import json
import posixpath
import re
import socket
import threading
import urllib.error
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from flask import Blueprint, Response, abort, jsonify, request
from device_defaults import public_defaults, saved_password

device = Blueprint("device", __name__)
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parents[1]
LOCAL_DIR = APP_DIR / ".local"
KNOWN_HOSTS = LOCAL_DIR / "known_hosts"
TRANSFER_ROOT = PROJECT_ROOT / "02_实验数据" / "板端回传"

_device_lock = threading.RLock()
_device: dict[str, Any] = {"connected": False}
_pending_host_keys: dict[str, Any] = {}
_transfer: dict[str, Any] = {"status": "idle", "progress": 0, "message": "等待回传。"}


def _device_host(host: str) -> str:
    host = host.strip().strip("[]")
    if not host or len(host) > 253 or not re.fullmatch(r"[A-Za-z0-9.-]+", host):
        raise ValueError("请输入香橙派的局域网 IP 或主机名。")
    try:
        address = ipaddress.ip_address(host)
    except ValueError as exc:
        if not re.fullmatch(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+local", host, re.I):
            raise ValueError("主机名请使用 orangepi.local 这类本地名称。") from exc
    else:
        if not any(address in ipaddress.ip_network(net) for net in
                   ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16")):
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


def _pull_scan_batch(batch_id: str, config: dict, transfer: dict) -> None:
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
        if session.get("batch_id") and session["batch_id"] != batch_id:
            raise ValueError("扫描记录的批次编号不匹配。")
        cells = session.get("cells") or {}
        if not cells:
            raise ValueError("本轮没有可回传的帧。")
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
                if not re.fullmatch(r"grid_r\d+_c\d+(?:_mark)?\.(?:jpg|jpeg|png|json)", name, re.I):
                    raise ValueError("扫描记录中的文件名无效。")
                tasks.append((name, local_dir / folder / name))
        total = len(tasks) + 1
        local_dir.mkdir(parents=True, exist_ok=False)
        (local_dir / "02_识别结果").mkdir()
        # 使用读取任务清单时的同一份记录，旧版板端可从状态补齐模式。
        if config.get("mode") and not session.get("mode"):
            session["mode"] = config["mode"]
        (local_dir / "02_识别结果" / "scan_session.json").write_text(
            json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        done = 1
        with _device_lock:
            transfer.update(status="running", progress=100 * done // total, message="已回传扫描记录。")
        for name, destination in tasks:
            with _device_lock:
                if transfer is not _transfer:
                    return
            destination.parent.mkdir(parents=True, exist_ok=True)
            remote = posixpath.join(remote_dir, name)
            expected = sftp.stat(remote).st_size
            sftp.get(remote, str(destination))
            if destination.stat().st_size != expected:
                raise OSError(f"文件大小校验失败：{name}")
            done += 1
            with _device_lock:
                transfer.update(
                    progress=100 * done // total,
                    message=f"正在回传 {done - 1}/{len(tasks)}：{name}",
                )
        with _device_lock:
            transfer.update(
                status="done", progress=100, message=f"回传完成：{len(tasks)} 个文件。",
                output_dir=str(local_dir),
            )
    except Exception as exc:  # noqa: BLE001
        with _device_lock:
            transfer.update(status="error", message=f"回传失败：{exc}")
    finally:
        if sftp is not None:
            sftp.close()
        if client is not None:
            client.close()


@device.get("/api/device/defaults")
def device_defaults():
    response = jsonify(public_defaults())
    response.headers["Cache-Control"] = "no-store"
    return response


@device.post("/api/device/connect")
def device_connect():
    payload = request.get_json(silent=True) or {}
    try:
        host = _device_host(str(payload.get("host") or ""))
        http_port = int(payload.get("http_port") or 8080)
        ssh_port = int(payload.get("ssh_port") or 22)
        username = str(payload.get("username") or "").strip()
        password = str(payload.get("password") or "")
        if not password and payload.get("use_saved_password") is True:
            password = saved_password(username)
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
            _device.clear()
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
            capabilities["batch_scan_isolation"] = bool(capabilities.get("batch_scan_isolation")
                                                         and capabilities.get("per_scan_output"))
            _device["batch_scan_isolation"] = capabilities["batch_scan_isolation"]
        return jsonify({"connected": True, "host": host, "board": board, "capabilities": capabilities})
    except (ValueError, OSError, RuntimeError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"SSH 连接失败：{exc}"}), 502


@device.post("/api/device/trust")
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


@device.post("/api/device/disconnect")
def device_disconnect():
    global _transfer
    with _device_lock:
        _transfer = {"status": "idle", "progress": 0, "message": "等待回传。"}
        _device.clear()
        _device["connected"] = False
    return jsonify({"ok": True})


@device.get("/api/device/status")
def device_status():
    try:
        board = _device_http("/api/stage/status")
        with _device_lock:
            capabilities = {"batch_scan_isolation": bool(_device.get("batch_scan_isolation"))}
        return jsonify({"connected": True, "board": board, "capabilities": capabilities, "transfer": dict(_transfer)})
    except Exception as exc:  # noqa: BLE001
        return jsonify({"connected": False, "error": str(exc), "transfer": dict(_transfer)})


@device.get("/api/device/frame")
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


@device.post("/api/device/scan")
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
            if _transfer.get("status") == "running":
                raise ValueError("请等待本轮回传完成。")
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
            _device["mode"] = mode
            _transfer = {"status": "idle", "progress": 0, "message": "等待本轮扫描完成后回传。"}
        return jsonify({"ok": True, "batch_id": batch_id, "message": result.get("message")})
    except (ValueError, RuntimeError) as exc:
        return jsonify({"error": str(exc)}), 400


@device.post("/api/device/stop")
def device_stop():
    try:
        result = _device_http("/api/stage/stop", {})
        return jsonify(result)
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 400


@device.post("/api/device/pull")
def device_pull():
    global _transfer
    try:
        board = _device_http("/api/stage/status")
        if board.get("scan_state") not in {"done", "stopped"}:
            return jsonify({"error": "扫描尚未完成或已停止，暂不能回传。"}), 409
        info = board.get("scan_info") or {}
        with _device_lock:
            batch_id = str(info.get("batch_id") or "")
            session_file = info.get("session_file") or ""
            if _device.get("batch_id") and batch_id != _device["batch_id"]:
                raise ValueError("板端已切换扫描批次，请重新连接后核对最近一轮。")
            if batch_id and not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", batch_id):
                raise ValueError("板端批次编号无效。")
            if not posixpath.isabs(session_file) or posixpath.basename(session_file) != "scan_session.json":
                raise ValueError("未取得本轮扫描记录的绝对路径。")
            if batch_id and not session_file.endswith(f"/batches/{batch_id}/{info.get('mode')}/scan_session.json"):
                raise ValueError("扫描记录路径与本轮批次不一致。")
            if _transfer.get("status") == "running":
                return jsonify({"error": "已有回传任务在运行。"}), 409
            config = dict(_device, session_file=session_file, mode=info.get("mode"))
            _transfer = {"status": "running", "progress": 0, "message": "正在连接并读取扫描记录。"}
            transfer = _transfer
        thread = threading.Thread(target=_pull_scan_batch,
                                  args=(batch_id or uuid.uuid4().hex[:8], config, transfer), daemon=True)
        thread.start()
        return jsonify({"ok": True})
    except (ValueError, RuntimeError) as exc:
        return jsonify({"error": str(exc)}), 400


@device.get("/api/device/transfer")
def device_transfer_status():
    with _device_lock:
        return jsonify(dict(_transfer))
