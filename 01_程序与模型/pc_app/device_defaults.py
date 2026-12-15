"""本机设备预设。密码由 Windows 当前用户的 DPAPI 保护。"""

import base64
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path

CONFIG_FILE = Path(__file__).resolve().parent / ".local" / "device_defaults.json"


class _Blob(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_ubyte))]


def _crypt(data: bytes, decrypt=False) -> bytes:
    if os.name != "nt":
        raise OSError("本机默认密码需要在保存它的 Windows 用户下使用。")
    source = ctypes.create_string_buffer(data)
    blob = _Blob(len(data), ctypes.cast(source, ctypes.POINTER(ctypes.c_ubyte)))
    output = _Blob()
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    operation = crypt32.CryptUnprotectData if decrypt else crypt32.CryptProtectData
    operation.argtypes = [ctypes.POINTER(_Blob),
                          ctypes.POINTER(wintypes.LPWSTR) if decrypt else wintypes.LPCWSTR,
                          ctypes.POINTER(_Blob), ctypes.c_void_p, ctypes.c_void_p,
                          wintypes.DWORD, ctypes.POINTER(_Blob)]
    operation.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    if not operation(ctypes.byref(blob), None, None, None, None, 1, ctypes.byref(output)):
        raise OSError("本机默认密码无法解锁，请手动输入密码。")
    try:
        return ctypes.string_at(output.data, output.size)
    finally:
        kernel32.LocalFree(output.data)


def save_defaults(host, username, password, http_port=8080, ssh_port=22):
    config = dict(host=host, username=username, http_port=http_port, ssh_port=ssh_port,
                  password_dpapi=base64.b64encode(_crypt(password.encode("utf-8"))).decode("ascii"))
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    temp = CONFIG_FILE.with_suffix(".tmp")
    temp.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(CONFIG_FILE)


def read_defaults():
    try:
        data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def public_defaults():
    data = read_defaults()
    # 仅返回表单信息与可用状态，密文和明文都不传到浏览器。
    return {**{k: data[k] for k in ("host", "username", "http_port", "ssh_port") if k in data},
            "has_saved_password": bool(data.get("password_dpapi")) and os.name == "nt"}


def saved_password(username):
    data = read_defaults()
    if not username or username != data.get("username") or not data.get("password_dpapi"):
        raise ValueError("当前 SSH 用户没有本机默认密码，请手动填写。")
    try:
        return _crypt(base64.b64decode(data["password_dpapi"], validate=True), decrypt=True).decode("utf-8")
    except (ValueError, OSError) as exc:
        raise ValueError("无法读取本机默认密码，请在密码框手动填写。") from exc
