# -*- coding: utf-8 -*-
"""像素分割：不依赖模型，直接用阈值 + 形态学 + 连通域找出颗粒。

为什么要有它（和模型识别互补）：
- 模型识别：给类别（Particle/Fiber、泡沫/碎片/纤维），但小颗粒容易漏
- 像素分割：只按亮度找连通区域，不看类别，对暗弱颗粒更敏感
  但会把划痕、框线、气泡也当颗粒 —— 所以面积过滤很关键

实测依据（荧光扫描图）：
- G 通道信噪比最高（B/R 几乎为 0），背景均值 45~70，颗粒峰值可到 200+
- 大津阈值在暗背景+亮颗粒上表现稳定，不用手工调参

输出 Region 可转成 Detection，与模型结果放进同一张表。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from mp.detect import Detection


@dataclass
class SegmentParams:
    """分割参数。默认值针对荧光扫描图调过。"""

    channel: str = "auto"  # auto / gray / g / r / b
    blur: int = 5  # 高斯模糊核（奇数，0=不模糊）
    thresh_mode: str = "otsu"  # otsu / fixed / adaptive
    thresh_value: int = 60  # fixed 模式用
    polarity: str = "auto"  # auto=按前景占比自判 / bright / dark
    min_area: int = 30  # 小于此面积判为噪点
    max_area: int = 200000  # 大于此面积判为背景/框线（0=不限）
    open_k: int = 3  # 开运算核（去小噪点），0=不做
    close_k: int = 5  # 闭运算核（连断裂），0=不做
    # 形状过滤：计数板框线、划痕在阈值分割里会被当成颗粒，必须剔掉
    line_filter: bool = True  # 开启细长线状剔除
    line_max_thick: int = 15  # 外接矩形短边 <= 此值视为“太细”
    line_min_len: int = 40  # 且长边 >= 此值，判为线状（框线/划痕）
    max_aspect: float = 8.0  # 长宽比上限，0=不限


@dataclass
class Region:
    """一个分割出来的连通区域。"""

    area: float
    x1: float
    y1: float
    x2: float
    y2: float
    cx: float
    cy: float

    @property
    def eq_d(self) -> float:
        return 2.0 * float(np.sqrt(max(self.area, 0.0) / np.pi))

    def to_detection(self, name: str = "分割", block: str = "seg", source: str = "") -> Detection:
        return Detection(
            block=block,
            x1=self.x1,
            y1=self.y1,
            x2=self.x2,
            y2=self.y2,
            conf=1.0,
            cls=-1,
            name=name,
            area_px=self.area,
            source=source,
        )


def pick_channel(img: np.ndarray, channel: str = "auto") -> np.ndarray:
    """挑一个用于分割的灰度平面。

    auto: 荧光图（纯绿）用 G；否则用灰度。
    """
    c = (channel or "auto").lower()
    if c == "g":
        return img[:, :, 1].copy()
    if c == "b":
        return img[:, :, 0].copy()
    if c == "r":
        return img[:, :, 2].copy()
    if c == "gray":
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    b = float(img[:, :, 0].mean())
    g = float(img[:, :, 1].mean())
    r = float(img[:, :, 2].mean())
    if g > 3.0 * max(b, r):
        return img[:, :, 1].copy()
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def build_mask(img: np.ndarray, p: SegmentParams) -> tuple[np.ndarray, dict]:
    """生成二值掩膜。返回 (mask, 诊断信息)。"""
    plane = pick_channel(img, p.channel)
    k = int(p.blur) | 1
    if k >= 3:
        plane = cv2.GaussianBlur(plane, (k, k), 0)

    if p.thresh_mode == "fixed":
        _, mask = cv2.threshold(plane, int(p.thresh_value), 255, cv2.THRESH_BINARY)
        used = "fixed({})".format(p.thresh_value)
    elif p.thresh_mode == "adaptive":
        mask = cv2.adaptiveThreshold(
            plane,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            max(3, (k * 6) | 1),
            -2,
        )
        used = "adaptive"
    else:
        t, mask = cv2.threshold(plane, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        used = "otsu(阈值={:.0f})".format(t)

    # 极性：auto 时看前景占比，超过 50% 说明搞反了（亮背景被当成了颗粒）
    polarity = p.polarity or "auto"
    if polarity == "auto":
        fg_ratio = float((mask > 0).mean())
        if fg_ratio > 0.5:
            mask = cv2.bitwise_not(mask)
            polarity = "dark(自动)"
        else:
            polarity = "bright(自动)"
    elif polarity == "dark":
        mask = cv2.bitwise_not(mask)
        polarity = "dark"
    else:
        polarity = "bright"

    ok = int(p.open_k) | 1
    if ok >= 3:
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ok, ok))
        )
    ck = int(p.close_k) | 1
    if ck >= 3:
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck))
        )

    diag = {
        "channel": p.channel,
        "threshold": used,
        "polarity": polarity,
        "blur": k,
        "open_k": ok,
        "close_k": ck,
    }
    return mask, diag


def regions_from_mask(mask: np.ndarray, p: SegmentParams) -> list[Region]:
    """连通域 -> Region 列表，按面积 + 形状过滤。

    形状过滤为什么必须有：
        计数板框线是一条亮线，大津阈值会把它切成很多小段，每段都是一个
        “颗粒”。实测不去掉的话，单张 783×643 的图会多出十几个假颗粒。
        判定：外接矩形短边 <= line_max_thick 且长边 >= line_min_len -> 线状，剔除。
    """
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out: list[Region] = []
    max_area = int(p.max_area) if p.max_area and p.max_area > 0 else 10**9
    dropped_area = 0
    dropped_line = 0
    for i in range(1, n):  # 0 是背景
        x, y, w, h, area = stats[i]
        if area < int(p.min_area) or area > max_area:
            dropped_area += 1
            continue
        thick = int(min(w, h))
        long_side = int(max(w, h))
        if p.line_filter and thick <= int(p.line_max_thick) and long_side >= int(p.line_min_len):
            dropped_line += 1
            continue
        if p.max_aspect and p.max_aspect > 0:
            if long_side / max(1, thick) > p.max_aspect:
                dropped_line += 1
                continue
        cx, cy = centroids[i]
        out.append(
            Region(
                area=float(area),
                x1=float(x),
                y1=float(y),
                x2=float(x + w - 1),
                y2=float(y + h - 1),
                cx=float(cx),
                cy=float(cy),
            )
        )
    out.sort(key=lambda r: -r.area)
    # 把剔除计数挂到函数属性上，供诊断取用
    regions_from_mask.__dict__["dropped_area"] = dropped_area
    regions_from_mask.__dict__["dropped_line"] = dropped_line
    return out


def segment(img: np.ndarray, p: SegmentParams | None = None):
    """一步到位：返回 (mask, regions, diag)。"""
    p = p or SegmentParams()
    mask, diag = build_mask(img, p)
    regions = regions_from_mask(mask, p)
    diag["raw_components"] = int(cv2.connectedComponents(mask)[0] - 1)
    diag["kept"] = len(regions)
    diag["dropped_area"] = regions_from_mask.__dict__.get("dropped_area", 0)
    diag["dropped_line"] = regions_from_mask.__dict__.get("dropped_line", 0)
    diag["min_area"] = p.min_area
    diag["max_area"] = p.max_area
    return mask, regions, diag


def draw_regions(img: np.ndarray, regions: list[Region], color=(0, 255, 255)) -> np.ndarray:
    """在图上画分割框（区别于模型的绿框）。"""
    out = img.copy()
    for r in regions:
        cv2.rectangle(out, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), color, 2)
    return out
