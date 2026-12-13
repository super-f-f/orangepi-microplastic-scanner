# -*- coding: utf-8 -*-
"""配准探针：对同一条边同时跑 SIFT 与相位相关，看两者是否互相印证。

目的：1121第二组有 11 条边 SIFT 找不到足够特征（画面过空），
载物台扫描是纯平移，相位相关在低纹理下通常比 SIFT 稳。
本脚本只做诊断，不产出图。

用法：
    python tools/probe_reg.py --dir "1121第二组"
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):
    pass

PRIOR_PX_PER_MM = 129.7413          # 第二组实测标定
TOL_PX = 25.0
MIN_INLIERS = 10


def imread_u(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def load_frames(root):
    path = os.path.join(root, "scan_session.json")
    try:
        with open(path, encoding="utf-8") as f:
            sess = json.load(f)
    except (OSError, ValueError) as exc:
        print("读不了扫描记录 {}：{}".format(path, exc))
        return {}, {}
    frames = {}
    for cell in sess["cells"].values():
        name = cell.get("orig") or "grid_r{:02d}_c{:02d}.jpg".format(cell["row"], cell["col"])
        img = imread_u(os.path.join(root, "grids", name))
        if img is not None:
            frames[(int(cell["row"]), int(cell["col"]))] = img
    return frames, sess


def sift_match(a, b, sift):
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    k1, d1 = sift.detectAndCompute(ga, None)
    k2, d2 = sift.detectAndCompute(gb, None)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return None
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < 0.78 * n.distance]
    if len(good) < MIN_INLIERS:
        return None
    p1 = np.array([k1[m.queryIdx].pt for m in good], np.float32).reshape(-1, 1, 2)
    p2 = np.array([k2[m.trainIdx].pt for m in good], np.float32).reshape(-1, 1, 2)
    M, inl = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC,
                                         ransacReprojThreshold=2.0, maxIters=8000,
                                         confidence=0.9995)
    if M is None or inl is None or int(inl.sum()) < MIN_INLIERS:
        return None
    return float(M[0, 2]), float(M[1, 2]), int(inl.sum())


def ncc_refine(a, b, ex, ey, rad=26, win=200, grid=3):
    """已知先验位移 (ex,ey)，用局部 NCC 模板匹配求亚像素修正。

    关键是在 **先验附近 ±rad** 的小窗里搜索：搜索范围远小于步距，
    因此不会被干线的周期性（~427px）或整帧位移混淆 ——
    这正是 SIFT 在这批低纹理图上挂掉的原因。

    取 grid×grid 个子块分别匹配，各自算出 (dx,dy) 后取中位数，
    单个子块落在空白区也不会拖跨整条边。
    返回 (dx, dy, score) 或 None。
    """
    h, w = a.shape[:2]
    # b 相对 a 平移 (ex,ey) 时，两帧共有的区域在画布坐标下是这个矩形
    x_lo, x_hi = max(0, ex), min(w, w + ex)
    y_lo, y_hi = max(0, ey), min(h, h + ey)
    if x_hi - x_lo < win + 2 * rad or y_hi - y_lo < win + 2 * rad:
        return None

    xs = np.linspace(x_lo + rad, x_hi - rad - win, grid)
    ys = np.linspace(y_lo + rad, y_hi - rad - win, grid)
    sx, sy = [], []
    scores = []
    for ty in ys:
        for tx in xs:
            tx, ty = int(round(tx)), int(round(ty))
            tpl = a[ty:ty + win, tx:tx + win]
            if tpl.size == 0:
                continue
            bx, by = tx - int(round(ex)), ty - int(round(ey))
            x0, y0 = bx - rad, by - rad
            x1, y1 = x0 + win + 2 * rad, y0 + win + 2 * rad
            if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
                continue
            search = b[y0:y1, x0:x1]
            res = cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED)
            _, maxv, _, maxloc = cv2.minMaxLoc(res)
            if maxv < 0.35:                     # 空白子块，丢掉
                continue
            sx.append(ex + (x0 + maxloc[0]) - tx)
            sy.append(ey + (y0 + maxloc[1]) - ty)
            scores.append(maxv)
    if len(sx) < 2:
        return None
    return float(np.median(sx)), float(np.median(sy)), float(np.median(scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--pitch", type=float, default=None)
    args = ap.parse_args()

    frames, sess = load_frames(args.dir)
    pitch = args.pitch if args.pitch is not None else float(sess.get("pitch_mm", 3.0))
    rows, cols = int(sess["rows"]), int(sess["cols"])
    step = PRIOR_PX_PER_MM * pitch
    sift = cv2.SIFT_create(nfeatures=6000, contrastThreshold=0.008, edgeThreshold=12)

    edges = []
    for r in range(1, rows + 1):
        for c in range(1, cols):
            edges.append(("H", (r, c), (r, c + 1), step, 0.0))
    for r in range(1, rows):
        for c in range(1, cols + 1):
            edges.append(("V", (r, c), (r + 1, c), 0.0, step))

    print("{:<3} {:<14} {:>18} {:>18} {:>6} {:>7}".format(
        "边", "从->到", "SIFT(dx,dy,inl)", "NCC(dx,dy,score)", "差值", "判定"))
    agree = 0
    for kind, ka, kb, ex, ey in edges:
        s = sift_match(frames[ka], frames[kb], sift)
        p = ncc_refine(frames[ka], frames[kb], ex, ey)
        s_txt = "{:.2f},{:.2f},{}".format(s[0], s[1], s[2]) if s else "—"
        p_txt = "{:.2f},{:.2f},{:.3f}".format(p[0], p[1], p[2]) if p else "—"
        if s and p:
            d = float(np.hypot(s[0] - p[0], s[1] - p[1]))
            verdict = "一致" if d < 2.0 else "分歧"
            if d < 2.0:
                agree += 1
            d_txt = "{:.2f}".format(d)
        elif p:
            d_txt, verdict = "—", "仅NCC"
        else:
            d_txt, verdict = "—", "都失败"
        print("{:<3} {:<14} {:>18} {:>18} {:>6} {:>7}".format(
            kind, "{}->{}".format(ka, kb), s_txt, p_txt, d_txt, verdict))

    print("\nSIFT 与 NCC 在 {} 条边上一致(<2px)".format(agree))
    return 0


if __name__ == "__main__":
    sys.exit(main())
