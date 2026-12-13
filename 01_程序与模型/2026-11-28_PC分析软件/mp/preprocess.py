# -*- coding: utf-8 -*-
"""预处理：切块、裁边、去框线。

为什么切块（核心事实，实测）：
    拼接图 3132 宽，模型输入被缩到 640，压缩 4.9 倍，
    100μm 颗粒从 12.3 像素压到 2.5 像素 -> 整图只检出 2 个。
    切 4×4 后每块 783 宽，几乎不缩放，颗粒保留 10.1 像素 -> 检出 52 个。

为什么默认不重叠：
    软件/流程逐块独立计数，重叠区会重复算一遍。需要重叠时配合跨块 NMS 使用。

去框线为什么默认关闭：
    实测收益为负（第二组 57->52、第三组 52->48），且减少的检出都落在
    真实亮绿颗粒上 —— 抹框线时把贴框线的真颗粒一起抹掉了。
    保留该功能仅用于排查，不建议常规开启。
"""

from __future__ import annotations

import math

import cv2
import numpy as np


def slice_blocks(img: np.ndarray, grid: int, overlap: float = 0.0):
    """切成 grid×grid 块。

    overlap>0 时每块向四周多取一点（按块宽高的比例），用于跨块 NMS 去重；
    默认 0，块之间严丝合缝，各自独立计数。

    返回 [(名字, 左上x, 左上y, 块图), ...]，名字形如 r01c01。
    """
    if grid < 1:
        raise ValueError("grid 必须 >= 1")
    h, w = img.shape[:2]
    bw = int(math.ceil(w / grid))
    bh = int(math.ceil(h / grid))
    pad_x = int(bw * max(0.0, overlap))
    pad_y = int(bh * max(0.0, overlap))

    out = []
    for r in range(grid):
        for c in range(grid):
            x0, y0 = c * bw, r * bh
            x1, y1 = min(w, x0 + bw), min(h, y0 + bh)
            gx0, gy0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
            gx1, gy1 = min(w, x1 + pad_x), min(h, y1 + pad_y)
            block = np.ascontiguousarray(img[gy0:gy1, gx0:gx1])
            if block.size == 0:
                continue
            out.append(("r{:02d}c{:02d}".format(r + 1, c + 1), gx0, gy0, block))
    return out


def trim_border(img: np.ndarray, px: int) -> np.ndarray:
    """裁掉最外圈 px 像素。px<=0 或裁完太小则原图返回。"""
    if px <= 0:
        return img
    h, w = img.shape[:2]
    if h - 2 * px < 32 or w - 2 * px < 32:
        return img
    return img[px : h - px, px : w - px]


def _median_bg(arr: np.ndarray, k: int = 101) -> np.ndarray:
    """1D 序列的中值背景（大核中值滤波压掉窄亮线）。"""
    a = arr.astype(np.float32)
    hi = float(a.max())
    if hi <= 0:
        return np.zeros_like(a)
    u8 = np.clip(a / hi * 255.0, 0, 255).astype(np.uint8).reshape(-1, 1)
    kk = int(k) | 1
    if kk >= u8.shape[0]:
        kk = max(3, (u8.shape[0] // 2) | 1)
    bg = cv2.medianBlur(u8, kk).ravel().astype(np.float32) / 255.0 * hi
    return bg


def find_light_lines(
    arr: np.ndarray, edge_frac: float = 0.18, ratio_thresh: float = 1.28, max_len: int = 40
):
    """在 1D 亮度均值两端区域内找异常亮的窄带（计数板框线）。

    用中值背景归一化，所以对亮场（G≈137）和暗场（G≈45）都适用。
    """
    n = len(arr)
    if n < 40:
        return []
    bg = _median_bg(arr, 101)
    ratio = arr.astype(np.float32) / np.maximum(bg, 1e-6)
    edge = max(30, int(n * edge_frac))
    hot = np.zeros(n, dtype=bool)
    hot[:edge] = ratio[:edge] >= ratio_thresh
    hot[n - edge :] = ratio[n - edge :] >= ratio_thresh

    bands = []
    i = 0
    while i < n:
        if not hot[i]:
            i += 1
            continue
        j = i
        while j < n and hot[j]:
            j += 1
        if 1 <= (j - i) <= max_len:
            bands.append((i, j - 1))
        i = j
    return bands


def detect_board_lines(img: np.ndarray):
    """自动找计数板亮框线。荧光图用 G 通道，其它用灰度。"""
    b = img[:, :, 0].astype(np.float32)
    g = img[:, :, 1].astype(np.float32)
    r = img[:, :, 2].astype(np.float32)
    if float(g.mean()) > 3.0 * max(float(b.mean()), float(r.mean())):
        plane, ch = g, "G"
    else:
        plane, ch = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), "gray"
    rows = plane.mean(axis=1)
    cols = plane.mean(axis=0)
    rb = find_light_lines(rows)
    cb = find_light_lines(cols)
    diag = {
        "channel": ch,
        "width": int(img.shape[1]),
        "height": int(img.shape[0]),
        "row_bands": [[int(a), int(b2)] for a, b2 in rb],
        "col_bands": [[int(a), int(b2)] for a, b2 in cb],
    }
    return rb, cb, diag


def mask_bands(img: np.ndarray, row_bands, col_bands, pad: int = 5, sample: int = 30):
    """把亮带整条抹成附近背景色（不裁图、不丢面积）。"""
    out = img.copy()
    h, w = out.shape[:2]
    for a, b in row_bands:
        y0, y1 = max(0, a - pad), min(h, b + pad + 1)
        s0, s1 = max(0, y0 - sample), y0
        if s1 <= s0:
            s0, s1 = y1, min(h, y1 + sample)
        if s1 <= s0:
            continue
        fill = np.median(out[s0:s1].reshape(-1, 3), axis=0).astype(np.uint8)
        out[y0:y1, :] = fill
    for a, b in col_bands:
        x0, x1 = max(0, a - pad), min(w, b + pad + 1)
        s0, s1 = max(0, x0 - sample), x0
        if s1 <= s0:
            s0, s1 = x1, min(w, x1 + sample)
        if s1 <= s0:
            continue
        fill = np.median(out[:, s0:s1].reshape(-1, 3), axis=0).astype(np.uint8)
        out[:, x0:x1] = fill
    return out
