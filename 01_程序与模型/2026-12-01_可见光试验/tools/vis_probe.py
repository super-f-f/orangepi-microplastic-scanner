# -*- coding: utf-8 -*-
"""可见光路线的第一版实验：把荧光那套「相对亮度平场 + 连通域」翻过来用。

为什么能翻过来用：
    荧光图是**黑底亮目标**，判据 rel = G/blur(G) > 阈值；
    可见光图是**灰底彩色/暗目标**，同一个 rel 变成 < 阈值。
    背景纹理（布面/桌面）靠大核平场吃掉，剩下的就是物体。

这版只解决「能不能把物体干净地抠出来」，不含分类。
宏观样本图（1~50mm 的大块）只是拿来验证算法骨架，跟显微镜视野是两回事。

用法：
    python tools/vis_probe.py --src "<图片目录>" --out "<输出目录>" --n 4
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import cv2
import numpy as np


def imread_u(path):
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def imwrite_u(path, img) -> bool:
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    try:
        buf.tofile(path)
    except OSError:
        return False
    return True


def flat_field(gray, ds=8, sigma=30.0):
    """大核背景估计（降采样后再高斯，速度快两个数量级）。"""
    h, w = gray.shape
    small = cv2.resize(gray, (max(1, w // ds), max(1, h // ds)), interpolation=cv2.INTER_AREA)
    bg_s = cv2.GaussianBlur(small, (0, 0), sigma)
    bg = cv2.resize(bg_s, (w, h), interpolation=cv2.INTER_LINEAR)
    np.maximum(bg, 3.0, out=bg)
    return bg


def segment_dark(img, rel_th=0.88, min_area=3000, close_k=9):
    """暗目标分割：rel = gray / blur(gray)，rel 越小越像物体。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = flat_field(gray)
    rel = gray / bg
    mask = (rel < rel_th).astype(np.uint8) * 255
    if close_k >= 3:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros_like(mask)
    items = []
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a < min_area:
            continue
        keep[lab == i] = 255
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        items.append({"x": x, "y": y, "w": w, "h": h, "area": a,
                      "fill": a / float(max(1, w * h)),
                      "aspect": max(w, h) / float(max(1, min(w, h))),
                      "eq_d": 2.0 * (a / np.pi) ** 0.5})
    return keep, items, rel


def segment_color(img, sat_th=60, rel_lo=0.72, rel_hi=1.35, min_area=3000, close_k=9):
    """彩色 + 亮度双判据。

    为什么要改：2026-12-01 实测发现可见光下**目标不一定比背景暗**——
    彩色塑料/白泡沫比灰色桌面亮，只用「rel < 阈值」抓到的全是桌面暗纹理。
    桌面是中性灰（低饱和度），塑料是有色（高饱和度），所以用：
        mask = (S > sat_th)  或  (V/bg_V < rel_lo)  或  (V/bg_V > rel_hi)
    前一项抓彩色塑料，后两项抓黑白目标（黑炭块、白泡沫）。
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1].astype(np.float32)
    v = hsv[:, :, 2].astype(np.float32)
    bg = flat_field(v)
    rel = v / bg

    m_sat = (s > sat_th)
    m_dark = (rel < rel_lo)
    m_bright = (rel > rel_hi)
    mask = (m_sat | m_dark | m_bright).astype(np.uint8) * 255

    if close_k >= 3:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    n, lab, stats, _cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros_like(mask)
    items = []
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a < min_area:
            continue
        keep[lab == i] = 255
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        items.append({"x": x, "y": y, "w": w, "h": h, "area": a,
                      "fill": a / float(max(1, w * h)),
                      "aspect": max(w, h) / float(max(1, min(w, h))),
                      "eq_d": 2.0 * (a / np.pi) ** 0.5})
    return keep, items, rel


def draw_boxes(img, items, color=(0, 0, 255), thick=4):
    out = img.copy()
    for k, it in enumerate(items, 1):
        cv2.rectangle(out, (it["x"], it["y"]),
                      (it["x"] + it["w"], it["y"] + it["h"]), color, thick)
        cv2.putText(out, str(k), (it["x"], max(24, it["y"] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(out, str(k), (it["x"], max(24, it["y"] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    return out


def rel_visual(rel):
    """把 rel 拉伸成可视灰度：1.0 = 无差异，越暗越像物体。"""
    v = np.clip((rel - 0.5) / 0.6 * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(v, cv2.COLOR_GRAY2BGR)


def main() -> int:
    ap = argparse.ArgumentParser(description="可见光暗目标分割试验")
    ap.add_argument("--src", required=True, help="图片目录")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--n", type=int, default=4, help="抽几张")
    ap.add_argument("--rel-th", type=float, default=0.88)
    ap.add_argument("--min-area", type=int, default=3000)
    ap.add_argument("--mode", choices=["dark", "color"], default="color",
                    help="dark=只用暗目标；color=饱和度+亮度双判据（默认）")
    ap.add_argument("--sat-th", type=float, default=60, help="饱和度阈值")
    ap.add_argument("--rel-lo", type=float, default=0.72, help="暗目标上限")
    ap.add_argument("--rel-hi", type=float, default=1.35, help="亮目标下限")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.src, "*.jpg")))
    if not files:
        print("[x] 没找到 jpg: {}".format(args.src))
        return 2
    # 均匀抽：避免全是连号、画面雷同
    step = max(1, len(files) // args.n)
    picks = files[::step][:args.n]
    try:
        os.makedirs(args.out, exist_ok=True)
    except OSError as e:
        print("[x] 建不了输出目录: {}".format(e))
        return 2

    for f in picks:
        img = imread_u(f)
        if img is None:
            print("[!] 读不了 {}".format(f))
            continue
        h, w = img.shape[:2]
        if args.mode == "color":
            mask, items, rel = segment_color(img, args.sat_th, args.rel_lo, args.rel_hi,
                                             args.min_area)
        else:
            mask, items, rel = segment_dark(img, args.rel_th, args.min_area)
        areas = sorted(int(it["area"]) for it in items)
        print("{}  {}×{}  目标 {} 个  面积 p50={} 最大={}".format(
            os.path.basename(f), w, h, len(items),
            areas[len(areas) // 2] if areas else 0, areas[-1] if areas else 0))

        stem = os.path.splitext(os.path.basename(f))[0]
        mask_v = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        boxed = draw_boxes(img, items)
        # 四联图：原图 | 相对亮度 | 掩膜 | 框
        scale = 900.0 / w
        nw, nh = int(w * scale), int(h * scale)
        tiles = [cv2.resize(t, (nw, nh), interpolation=cv2.INTER_AREA)
                 for t in (img, rel_visual(rel), mask_v, boxed)]
        for t, txt in zip(tiles, ("raw", "sat+rel", "mask", "boxes")):
            cv2.putText(t, txt, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 255), 2, cv2.LINE_AA)
        gap = np.full((nh, 8, 3), 40, np.uint8)
        row = np.hstack([tiles[0], gap, tiles[1], gap, tiles[2], gap, tiles[3]])
        imwrite_u(os.path.join(args.out, "四联_{}.jpg".format(stem)), row)

    print("[i] 输出到 {}".format(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())