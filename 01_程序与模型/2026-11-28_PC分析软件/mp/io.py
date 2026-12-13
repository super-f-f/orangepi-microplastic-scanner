# -*- coding: utf-8 -*-
"""图片读写与路径工具。

踩过的坑：cv2.imread / cv2.imwrite 遇到中文路径直接返回 None / 失败（不报错），
所以统一走 np.fromfile + imdecode、imencode + tofile。
"""

from __future__ import annotations

import os

import cv2
import numpy as np

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def imread(path: str) -> np.ndarray | None:
    """读彩色图（BGR）。读不了返回 None，绝不抛异常。"""
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def imwrite(path: str, img: np.ndarray, quality: int = 95) -> bool:
    """写图。jpg 用给定质量，png 无损。"""
    ext = os.path.splitext(path)[1].lower() or ".png"
    params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        return False
    try:
        buf.tofile(path)
        return True
    except OSError:
        return False


def ensure_dir(path: str) -> str:
    """建目录（已存在不算错）。失败抛 RuntimeError，调用方能看到原因。"""
    try:
        os.makedirs(path, exist_ok=True)
    except OSError as exc:
        raise RuntimeError("建目录失败：{}（{}）".format(path, exc)) from exc
    return path


def list_images(folder: str, recursive: bool = False) -> list[str]:
    """列出一个文件夹里的图片，按文件名排序（自然顺序，r02 在 r10 前）。"""
    if not os.path.isdir(folder):
        return []
    out: list[str] = []
    if recursive:
        try:
            for root, _dirs, files in os.walk(folder):
                for f in files:
                    if f.lower().endswith(IMG_EXTS):
                        out.append(os.path.join(root, f))
        except OSError:
            return out
    else:
        try:
            names = os.listdir(folder)
        except OSError:
            return []
        for f in names:
            p = os.path.join(folder, f)
            try:
                is_file = os.path.isfile(p)
            except OSError:
                continue
            if is_file and f.lower().endswith(IMG_EXTS):
                out.append(p)
    out.sort(key=_natural_key)
    return out


def _natural_key(path: str):
    """把 r01c01 这类名字按数字切分，避免 r10 排在 r2 前面。"""
    name = os.path.basename(path)
    parts = []
    num = ""
    for ch in name:
        if ch.isdigit():
            num += ch
        else:
            if num:
                parts.append((1, int(num)))
                num = ""
            parts.append((0, ch))
    if num:
        parts.append((1, int(num)))
    return parts


def channel_stats(img: np.ndarray) -> dict:
    """三通道均值 + 是否纯绿（荧光图判定）。

    实测依据：荧光扫描图 B/R 接近 0（<1），G 在 15~170；
    可见光图三通道同量级。
    """
    b = float(img[:, :, 0].mean())
    g = float(img[:, :, 1].mean())
    r = float(img[:, :, 2].mean())
    return {
        "b": round(b, 1),
        "g": round(g, 1),
        "r": round(r, 1),
        "is_fluorescence": g > 3.0 * max(b, r),
    }
