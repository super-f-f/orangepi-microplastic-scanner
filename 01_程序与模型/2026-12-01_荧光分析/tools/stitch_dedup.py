# -*- coding: utf-8 -*-
"""重叠感知拼接（去重版）—— 先配准量出真实格距像素，再羽化混合重叠区。

为什么需要它：
    stitch_grid.py 按「一帧一格」占位几何平铺，重叠区直接裁掉/硬贴，
    同一颗粒会在相邻格里各出现一次（重复计数），且 FOV 占位值会误报覆盖缺口。
    本工具用 SIFT 特征配准实测相邻帧位移（机械台纯平移），得到：
      step_x/step_y = 真实格距像素 → 重叠像素 = 帧尺寸 - step
    然后按实测位置贴图，重叠区用线性羽化权重混合 —— 每颗颗粒只出现一次。

用法：
    python tools/stitch_dedup.py --dir 1121-26/grids --pitch-mm 5 --out 1121-26/panorama_dedup.jpg

输出：
    <out>.jpg              去重拼接图
    <out>_report.txt       实测几何/重叠率/FOV 推算/配准质量
"""

import argparse
import os
import re
import sys

import cv2
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):
    pass

_NAME_RE = re.compile(r"^grid_r(\d+)_c(\d+)\.(jpg|jpeg|png)$", re.I)


def load_frames(directory):
    frames = {}
    try:
        names = sorted(os.listdir(directory))
    except OSError as exc:
        sys.exit("目录读不了（{}）".format(exc))
    for name in names:
        m = _NAME_RE.match(name)
        if not m:
            continue
        img = cv2.imread(os.path.join(directory, name), cv2.IMREAD_COLOR)
        if img is not None:
            frames[(int(m.group(1)), int(m.group(2)))] = img
    return frames


def sift_shift(a, b, min_inliers=8):
    """b 相对 a 的内容位移 (dx, dy, 内点数)。匹配不足返回 None。"""
    sift = cv2.SIFT_create(nfeatures=3000)
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    k1, d1 = sift.detectAndCompute(ga, None)
    k2, d2 = sift.detectAndCompute(gb, None)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return None
    ms = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    good = [m for m, n in ms if m.distance < 0.7 * n.distance]
    if len(good) < min_inliers:
        return None
    p1 = np.asarray([k1[m.queryIdx].pt for m in good], dtype=np.float32)
    p2 = np.asarray([k2[m.trainIdx].pt for m in good], dtype=np.float32)
    dv = p2 - p1
    med = np.median(dv, axis=0)
    mask = np.abs(dv - med).max(axis=1) < 3
    inl = int(mask.sum())
    if inl < min_inliers:
        return None
    # 用内点重算均值，抗离群
    dv_in = dv[mask]
    return float(dv_in[:, 0].mean()), float(dv_in[:, 1].mean()), inl


def measure_steps(frames, th, tw):
    """实测水平/垂直格距像素。返回 (step_x, step_y, 日志列表)。"""
    log = []
    hx, hy = [], []
    rows = max(r for r, c in frames)
    cols = max(c for r, c in frames)
    for r in range(1, rows + 1):
        for c in range(1, cols):
            if (r, c) in frames and (r, c + 1) in frames:
                res = sift_shift(frames[(r, c)], frames[(r, c + 1)])
                if res:
                    hx.append(abs(res[0]))
                    log.append(
                        "H r%dc%d->c%d: dx=%.1f dy=%.1f inl=%d"
                        % (r, c, c + 1, res[0], res[1], res[2])
                    )
                else:
                    log.append("H r%dc%d->c%d: 匹配不足" % (r, c, c + 1))
    for r in range(1, rows):
        for c in range(1, cols + 1):
            if (r, c) in frames and (r + 1, c) in frames:
                res = sift_shift(frames[(r, c)], frames[(r + 1, c)])
                if res:
                    hy.append(abs(res[1]))
                    log.append(
                        "V r%d->r%d c%d: dx=%.1f dy=%.1f inl=%d"
                        % (r, r + 1, c, res[0], res[1], res[2])
                    )
                else:
                    log.append("V r%d->r%d c%d: 匹配不足" % (r, r + 1, c))
    if not hx:
        sys.exit("水平配准全部失败，无法去重拼接")
    step_x = float(np.median(hx))
    # 垂直匹配可能部分失败（重叠窄+暗角）；用可靠对的中位数，
    # 若全失败则按方形像素假设 step_y = step_x * th / tw
    if hy:
        step_y = float(np.median(hy))
    else:
        step_y = step_x * th / tw
        log.append("V 全失败，按方形像素假设 step_y=%.1f" % step_y)
    return step_x, step_y, log


def feather_weights(th, tw, ox, oy, at_left, at_right, at_top, at_bottom):
    """单帧羽化权重：重叠区内线性渐变，非重叠区=1。画布边缘不渐变。"""
    wy = np.ones(th, np.float32)
    wx = np.ones(tw, np.float32)
    if ox > 0:
        if not at_left:
            wx[:ox] = np.linspace(0.0, 1.0, ox, dtype=np.float32)
        if not at_right:
            wx[-ox:] = np.linspace(1.0, 0.0, ox, dtype=np.float32)
    if oy > 0:
        if not at_top:
            wy[:oy] = np.linspace(0.0, 1.0, oy, dtype=np.float32)
        if not at_bottom:
            wy[-oy:] = np.linspace(1.0, 0.0, oy, dtype=np.float32)
    return wy[:, None] * wx[None, :]


def blend(frames, step_x, step_y):
    rows = max(r for r, c in frames)
    cols = max(c for r, c in frames)
    th, tw = next(iter(frames.values())).shape[:2]
    ox = int(round(tw - step_x))
    oy = int(round(th - step_y))
    ox = max(0, min(ox, tw - 1))
    oy = max(0, min(oy, th - 1))
    cw = int(round((cols - 1) * step_x)) + tw
    ch = int(round((rows - 1) * step_y)) + th
    acc = np.zeros((ch, cw, 3), np.float64)
    wsum = np.zeros((ch, cw), np.float64)
    for (r, c), img in frames.items():
        x0 = int(round((c - 1) * step_x))
        y0 = int(round((r - 1) * step_y))
        w = feather_weights(th, tw, ox, oy, c == 1, c == cols, r == 1, r == rows)
        acc[y0 : y0 + th, x0 : x0 + tw] += img.astype(np.float64) * w[:, :, None]
        wsum[y0 : y0 + th, x0 : x0 + tw] += w
    wsum = np.maximum(wsum, 1e-6)
    out = (acc / wsum[:, :, None]).clip(0, 255).astype(np.uint8)
    return out, ox, oy


def main():
    ap = argparse.ArgumentParser(description="重叠感知去重拼接")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--pitch-mm", type=float, default=5.0)
    ap.add_argument("--out", default="panorama_dedup.jpg")
    ap.add_argument("--quality", type=int, default=92)
    args = ap.parse_args()

    frames = load_frames(args.dir)
    if not frames:
        sys.exit("目录里没有 grid_rXX_cYY.jpg")
    th, tw = next(iter(frames.values())).shape[:2]
    print("载入 {} 帧 {}x{}".format(len(frames), tw, th))

    step_x, step_y, log = measure_steps(frames, th, tw)
    ox, oy = tw - step_x, th - step_y
    mm_px_x = args.pitch_mm / step_x
    mm_px_y = args.pitch_mm / step_y
    fov_w = tw * mm_px_x
    fov_h = th * mm_px_y
    print("实测格距: step_x=%.1fpx step_y=%.1fpx" % (step_x, step_y))
    print("重叠: X %.0fpx (%.1f%%) / Y %.0fpx (%.1f%%)" % (ox, 100 * ox / tw, oy, 100 * oy / th))
    print("推算 FOV: %.2f x %.2f mm (格距 %.2fmm 锚定)" % (fov_w, fov_h, args.pitch_mm))

    canvas, ox_i, oy_i = blend(frames, step_x, step_y)
    cv2.imwrite(args.out, canvas, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
    print("已写 {} ({}x{})".format(args.out, canvas.shape[1], canvas.shape[0]))

    base = os.path.splitext(args.out)[0]
    report = [
        "去重拼接报告（SIFT 配准 + 羽化混合）",
        "帧数: {}  帧尺寸: {}x{}".format(len(frames), tw, th),
        "实测格距: step_x=%.1fpx  step_y=%.1fpx" % (step_x, step_y),
        "重叠区: X %dpx (%.1f%%)  Y %dpx (%.1f%%)" % (ox_i, 100 * ox_i / tw, oy_i, 100 * oy_i / th),
        "重叠区已羽化混合 —— 同一颗粒只出现一次，无重复计数",
        "推算 FOV: %.2f x %.2f mm（按格距 %.2fmm 锚定，mm/px=%.4f/%.4f）"
        % (fov_w, fov_h, args.pitch_mm, mm_px_x, mm_px_y),
        "画布: {}x{}".format(canvas.shape[1], canvas.shape[0]),
        "",
        "配准明细:",
    ] + log
    try:
        with open(base + "_report.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(report) + "\n")
        print("报告: " + base + "_report.txt")
    except OSError as exc:
        print("报告写不进去（{}），拼接图已生成".format(exc))


if __name__ == "__main__":
    main()
