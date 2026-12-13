# -*- coding: utf-8 -*-
"""点集配准拼接（2026-11-29）：荧光帧太暗，SIFT 提不到点，改用颗粒中心做配准。

为什么必须换方法：
    2592x1944 荧光帧前景极稀疏（每帧 20~35 个亮点，背景全黑），实测：
      · SIFT：逐行拼接 18 条边只有 1 条成功，其余退回先验
      · 相位相关：response 0.01~0.1，位移完全不一致
    但每帧都已识别出颗粒，**颗粒中心就是天然特征点**；相邻帧重叠区里的同一颗粒
    会同时出现在两帧，用「点对差值 2D 直方图投票」就能求出真实平移，
    对错配（不同颗粒配对）天生免疫 —— 票数峰值即正确位移。

2026-11-29 实测结论（1129 第一组）：
    水平边（列间）dx 多数集中在 1602~1646 px，dy≈0
    垂直边（行间）dy 多数集中在 1653~1657 px，dx≈0
    两轴步距几乎相等（1640 vs 1655，差 0.9%）→ 计数板是正方形，拼图也该是正方形。
    之前 stitches 用 655px 当 Y 步距，把纵向压扁 2.5 倍，所以拼成了长方形。

用法：
    python tools/stitch_points.py --dir "1129实验/第一组" --out-dir "1129实验/第一组/拼接"
    python tools/stitch_points.py --dir <批次> --step-x 1640 --step-y 1655   # 手工指定

输出（--out-dir 下）：
    总图/总拼接_去重.png          无标注总图
    总图/总拼接_坐标.png          每帧矩形 + 格号，核对行列方向
    总图/拼接报告.txt             每条边位移、步距、正方形检查
    逐行/rNN_逐行.png             每行单独拼一条（先一行行拼，再合总图）
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_HERE, os.path.join(_ROOT, 'C:/Desktop/gongke/orangepi_2026_0803/01_程序与模型/webapp')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from stitch_v2 import GridStitcher  # noqa: E402


# ---------------- 读入 ----------------
def parse_key(path):
    """从 grid_r03_c02.jpg / .json 取 (row, col)。"""
    body = os.path.basename(path).split(".")[0]
    try:
        return int(body.split("_r")[1].split("_")[0]), int(body.split("_c")[1].split("_")[0])
    except (IndexError, ValueError):
        return None


def imread_u(path):
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def imwrite_u(path, img) -> bool:
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    try:
        buf.tofile(path)
        return True
    except OSError:
        return False


def load_batch(root):
    """返回 (frames, centers, session)：frames{(r,c):BGR}，centers{(r,c):Nx2}。

    json 与原图可以分开放（如 识别结果/ 和 原图/）：先按 json 同目录找，
    找不到再到整个批次目录下按同名 stem 找（排除 _mark 图）。
    """
    frames, centers = {}, {}
    img_index = {}
    for ip in glob.glob(os.path.join(root, "**", "grid_r*.jpg"), recursive=True):
        if "_mark" in os.path.basename(ip):
            continue
        img_index[os.path.basename(ip)[:-4]] = ip
    for jp in sorted(glob.glob(os.path.join(root, "**", "grid_r*.json"), recursive=True)):
        key = parse_key(jp)
        if key is None:
            continue
        try:
            with open(jp, encoding="utf-8") as f:
                rec = json.load(f)
        except (OSError, ValueError):
            continue
        stem = os.path.basename(jp)[:-5]
        img_path = os.path.join(os.path.dirname(jp), rec.get("image") or stem + ".jpg")
        if not os.path.isfile(img_path):
            img_path = img_index.get(stem, img_path)
        img = imread_u(img_path)
        if img is None:
            continue
        pts = [((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0) for b in (rec.get("boxes") or [])]
        k = (int(rec.get("row") or key[0]), int(rec.get("col") or key[1]))
        frames[k] = img
        centers[k] = np.array(pts, dtype=np.float32) if pts else np.zeros((0, 2), np.float32)

    session = {}
    for sp in (
        os.path.join(root, "scan_session.json"),
        os.path.join(root, "识别结果", "scan_session.json"),
    ):
        if os.path.isfile(sp):
            try:
                with open(sp, encoding="utf-8") as f:
                    session = json.load(f)
            except (OSError, ValueError):
                session = {}
            break
    return frames, centers, session


# ---------------- 点集平移投票 ----------------
def vote_shift(a, b, max_shift=2600.0, bin_px=3.0):
    """点集差值 2D 直方图投票，返回 (dx, dy, 票数) 或 None。

    a/b 是两帧的颗粒中心（Nx2）。b 相对 a 的平移 = 同一颗粒在两帧的坐标差；
    把所有点对差值画成直方图，峰值即真位移。错配的点对随机分布，只会摊平背景。
    """
    if len(a) == 0 or len(b) == 0:
        return None
    d = (b[:, None, :] - a[None, :, :]).reshape(-1, 2)
    d = d[(np.abs(d[:, 0]) <= max_shift) & (np.abs(d[:, 1]) <= max_shift)]
    if len(d) == 0:
        return None
    nb = int(2 * max_shift / bin_px) + 1
    ix = np.clip(((d[:, 0] + max_shift) / bin_px).astype(np.int32), 0, nb - 1)
    iy = np.clip(((d[:, 1] + max_shift) / bin_px).astype(np.int32), 0, nb - 1)
    hist = np.zeros((nb, nb), np.int32)
    np.add.at(hist, (iy, ix), 1)
    # 3x3 平滑（容忍 bin 边界一半的偏差）
    sm = np.zeros_like(hist)
    for ddy in (-1, 0, 1):
        for ddx in (-1, 0, 1):
            sm[max(0, ddy) : nb + min(0, ddy), max(0, ddx) : nb + min(0, ddx)] += hist[
                max(0, -ddy) : nb - max(0, ddy), max(0, -ddx) : nb - max(0, ddx)
            ]
    py, px = np.unravel_index(int(np.argmax(sm)), sm.shape)
    peak = int(sm[py, px])
    near = (np.abs(ix - px) <= 2) & (np.abs(iy - py) <= 2)
    if not near.any():
        return None
    dd = d[near]
    return float(dd[:, 0].mean()), float(dd[:, 1].mean()), peak


def estimate_steps(centers, rows, cols, min_votes=4):
    """逐条边投票 → 取中位数作为步距。返回 (step_x, step_y, edges)。

    只信「票数够且方向对」的边：水平边要求 |dx| 大 |dy| 小，垂直边反过来。
    实测里 r01→r02 四条边全失败（第一行与第二行几乎无共享颗粒），
    所以用中位数而不是平均，避免被少数异常边带偏。
    """
    edges = []
    hx, vy = [], []
    for r in range(1, rows + 1):
        for c in range(1, cols):
            got = vote_shift(
                centers.get((r, c), np.zeros((0, 2))),
                centers.get((r, c + 1), np.zeros((0, 2))),
            )
            ok = False
            if got is not None and got[2] >= min_votes:
                if abs(got[0]) > 100 and abs(got[1]) < 60:
                    ok = True
                    hx.append(abs(got[0]))
            edges.append(("H", (r, c), (r, c + 1), got, ok))
    for c in range(1, cols + 1):
        for r in range(1, rows):
            got = vote_shift(
                centers.get((r, c), np.zeros((0, 2))),
                centers.get((r + 1, c), np.zeros((0, 2))),
            )
            ok = False
            if got is not None and got[2] >= min_votes:
                if abs(got[1]) > 100 and abs(got[0]) < 60:
                    ok = True
                    vy.append(abs(got[1]))
            edges.append(("V", (r, c), (r + 1, c), got, ok))
    step_x = float(np.median(hx)) if hx else 0.0
    step_y = float(np.median(vy)) if vy else 0.0
    return step_x, step_y, edges


# ---------------- SIFT+CLAHE 配准（第二套口径，2026-11-29 第三组用） ----------------
_SIFT = None


def _sift():
    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create(nfeatures=2000, contrastThreshold=0.004, edgeThreshold=20)
    return _SIFT


def _prep_clahe(bgr):
    """荧光帧背景极暗，先 CLAHE 拉对比再模糊：实测关键点 2000/帧、good 20~60。"""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    return cv2.GaussianBlur(clahe.apply(g), (3, 3), 0)


def vote_shift_sift(a, b):
    """SIFT+CLAHE + RANSAC 求 b 相对 a 的平移。返回 (dx, dy, 内点, 尺度, 旋转度)。"""
    sift = _sift()
    ka, da = sift.detectAndCompute(_prep_clahe(a), None)
    kb, db = sift.detectAndCompute(_prep_clahe(b), None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return None
    knn = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [
        m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance
    ]
    if len(good) < 4:
        return None
    src = np.array([ka[m.queryIdx].pt for m in good], dtype=np.float32).reshape(-1, 1, 2)
    dst = np.array([kb[m.trainIdx].pt for m in good], dtype=np.float32).reshape(-1, 1, 2)
    M, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=6.0)
    if M is None or mask is None:
        return None
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    return float(M[0, 2]), float(M[1, 2]), int(mask.sum()), scale, rot


def estimate_edges_sift(frames, rows, cols, min_inliers=8, max_rot=2.0):
    """逐边 SIFT 配准。返回 (ux, uy, vx, vy, edges)。

    edges 里每条边的结果与点集版本同形：(kind, a, b, (dx, dy, 内点), 是否采信)，
    方便主流程、报告、逐帧位置共用一套代码。
    采信条件：内点≥min_inliers、尺度≈1、旋转≤max_rot、方向对（列间主 dx，行间主 dy）。
    """
    h, w = next(iter(frames.values())).shape[:2]
    edges = []
    hs, vs = [], []
    for r in range(1, rows + 1):
        for c in range(1, cols):
            got = vote_shift_sift(frames[(r, c)], frames[(r, c + 1)])
            ok = False
            if got is not None:
                dx, dy, inl, sc, rot = got
                ok = (
                    inl >= min_inliers
                    and abs(sc - 1.0) <= 0.02
                    and abs(rot) <= max_rot
                    and abs(dx) > 0.3 * w
                    and abs(dy) < 0.3 * h
                )
                if ok:
                    hs.append((dx, dy))
            edges.append(("H", (r, c), (r, c + 1), None if got is None else got[:3], ok))
    for c in range(1, cols + 1):
        for r in range(1, rows):
            got = vote_shift_sift(frames[(r, c)], frames[(r + 1, c)])
            ok = False
            if got is not None:
                dx, dy, inl, sc, rot = got
                ok = (
                    inl >= min_inliers
                    and abs(sc - 1.0) <= 0.02
                    and abs(rot) <= max_rot
                    and abs(dy) > 0.3 * h
                    and abs(dx) < 0.3 * w
                )
                if ok:
                    vs.append((dx, dy))
            edges.append(("V", (r, c), (r + 1, c), None if got is None else got[:3], ok))

    def med(pairs):
        if not pairs:
            return (0.0, 0.0)
        return float(np.median([p[0] for p in pairs])), float(np.median([p[1] for p in pairs]))

    ux, uy = med(hs)
    vx, vy = med(vs)
    return abs(ux), uy, vx, abs(vy), edges


# ---------------- 摆放（格点模型） ----------------
def lattice_pos(frames, rows, cols, ux, uy, vx=0.0, vy=0.0):
    """格点模型摆放：x=(cols-c)*ux+(rows-r)*vx，y=(cols-c)*uy+(rows-r)*vy。

    ux/uy = 走一列（c→c+1）在图像坐标里看到的位移；vx/vy = 走一行（r→r+1）的位移。
    画布两轴对图像坐标取反（与 1127 口径一致：照片像素不翻转，整幅等效转 180°），
    所以这里用减号：列间 dx>0 → 画布 x 变小。
    当 vx=uy=0 时退化成老公式 ((cols-c)*step_x, (rows-r)*step_y)。
    """
    return {
        k: (
            float((cols - k[1]) * ux + (rows - k[0]) * vx),
            float((cols - k[1]) * uy + (rows - k[0]) * vy),
        )
        for k in frames
    }


def compose_with_pos(frames, pos, cols, rows, px_per_mm=(0.0, 0.0)):
    """给定每帧位置（世界坐标）后做 Voronoi 最近帧硬缝融合。"""
    st = GridStitcher(frames, 5.0, cols, rows)
    # 不跑 build_edges/solve：位置由外部给定（点集投票或 SIFT）。
    # 单行（rows=1）时 build_edges 会去访问不存在的下一行而报 KeyError，
    # 而这里本来也不需要它。
    st.pos = dict(pos)
    st.rms = float("nan")
    st.px_per_mm = px_per_mm
    try:
        st.solve_gains()
    except Exception as exc:  # noqa: BLE001  增益失败不影响拼图
        print("  帧间增益求解失败（不影响拼图）:", exc)
    canvas = st.compose(mode="voronoi")
    return st, canvas


def compose_with_steps(frames, rows, cols, step_x, step_y):
    """老接口：两轴各自一个步距（vx=uy=0）。"""
    pos = lattice_pos(frames, rows, cols, step_x, step_y, 0.0, 0.0)
    return compose_with_pos(frames, pos, cols, rows, (step_x / 5.0, step_y / 5.0))


def draw_overlay(canvas, frames, pos):
    """在总图上画出每帧矩形 + 格号（画布列镜像，所以 rRcC 在左、rRc1 在右）。"""
    out = canvas.copy()
    h, w = next(iter(frames.values())).shape[:2]
    keys = sorted(frames)
    x0 = min(pos[k][0] for k in keys)
    y0 = min(pos[k][1] for k in keys)
    for r, c in keys:
        x = int(round(pos[(r, c)][0] - x0))
        y = int(round(pos[(r, c)][1] - y0))
        cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1), (80, 80, 80), 2)
        cv2.putText(
            out,
            "r{:02d}c{:02d}".format(r, c),
            (x + 12, y + 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.4,
            (0, 215, 255),
            3,
            cv2.LINE_AA,
        )
    return out


def deskew_canvas(canvas, pos, angle_deg, frame_size):
    """把总图整体转 -angle_deg，让计数板边线回到水平/垂直（格子才好归 8×8）。

    为什么在总图上转、不逐帧转：Voronoi 融合是刚性变换下的等价操作，
    拼完再转只重采样一次，逐帧转要重采样 16 次还得多转一套位置。
    位置同步转（同一仿射），所以 05_结果表 的框照样落得准。

    转完按「帧包围盒」重新裁边：裁边口径与 GridStitcher.compose 一致
    （x0=min(pos_x)、画布 = (max-min) + 帧尺寸 + 2），
    这样 board_results.frame_offset 用 pos-画布原点 仍能准确落框。
    """
    if abs(angle_deg) < 0.2:
        return canvas, pos, (0.0, 0.0)
    ch, cw = canvas.shape[:2]
    fw, fh = frame_size
    M = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), angle_deg, 1.0)
    corners = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], dtype=np.float32)
    moved = (M[:, :2] @ corners.T).T + M[:, 2]
    # 先按旋转后画布的包围盒落位，避免负坐标被裁掉
    M[0, 2] -= float(moved[:, 0].min())
    M[1, 2] -= float(moved[:, 1].min())
    nw = int(math.ceil(float(moved[:, 0].max() - moved[:, 0].min()))) + 1
    nh = int(math.ceil(float(moved[:, 1].max() - moved[:, 1].min()))) + 1
    rot = cv2.warpAffine(canvas, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))

    keys = list(pos)
    # 关键：帧位置是「世界坐标」，画布内容是按 pos-(画布原点) 摆的；
    # 旋转矩阵作用在**画布像素**上，所以位置必须先减画布原点再套 M，
    # 否则整幅图的框会整体偏一个常量（实测偏 ~(180,150)px）。
    px0 = min(pos[k][0] for k in keys)
    py0 = min(pos[k][1] for k in keys)
    pts = np.array([[pos[k][0] - px0, pos[k][1] - py0, 1.0] for k in keys], dtype=np.float64)
    moved_pos = pts @ M.T  # 旋转后的画布坐标（画布原点在左上角）
    # 再按帧包围盒裁边（与 compose 同一口径）
    x0 = float(moved_pos[:, 0].min())
    y0 = float(moved_pos[:, 1].min())
    ox, oy = int(round(x0)), int(round(y0))
    ow = int(math.ceil(moved_pos[:, 0].max() - x0 + fw)) + 2
    oh = int(math.ceil(moved_pos[:, 1].max() - y0 + fh)) + 2
    ow, oh = min(ow, nw - ox), min(oh, nh - oy)
    out = rot[oy : oy + oh, ox : ox + ow]
    new_pos = {k: (float(moved_pos[i, 0]), float(moved_pos[i, 1])) for i, k in enumerate(keys)}
    return out, new_pos, (float(ox), float(oy))


# ---------------- 主流程 ----------------
def main() -> int:
    ap = argparse.ArgumentParser(description="配准拼接（荧光稀疏帧：点集投票 / SIFT+CLAHE）")
    ap.add_argument("--dir", required=True, help="批次目录（含 grid_*.json + 原图）")
    ap.add_argument("--out-dir", default=None, help="默认 <批次>/拼接")
    ap.add_argument(
        "--method",
        default="auto",
        choices=["auto", "points", "sift"],
        help="auto=先点集投票，采信边不足自动转 SIFT+CLAHE；points/sift=强制",
    )
    ap.add_argument("--step-x", type=float, default=0.0, help="手工指定列步距 px（0=自动求解）")
    ap.add_argument("--step-y", type=float, default=0.0, help="手工指定行步距 px")
    ap.add_argument("--min-votes", type=int, default=4, help="点集口径：一条边至少几票才采信")
    ap.add_argument("--min-inliers", type=int, default=8, help="SIFT 口径：一条边至少几个内点")
    ap.add_argument("--no-row-wise", action="store_true", help="不输出逐行图")
    ap.add_argument(
        "--no-deskew", action="store_true", help="板子摆歪时不自动转正（默认 |转角|>0.5° 就转正）"
    )
    args = ap.parse_args()

    frames, centers, session = load_batch(args.dir)
    if not frames:
        print("在 {} 下没找到 grid_r*.json + 同名图".format(args.dir))
        return 2
    rows = max(k[0] for k in frames)
    cols = max(k[1] for k in frames)
    pitch_mm = float(session.get("pitch_mm") or 5.0)
    h, w = next(iter(frames.values())).shape[:2]
    print(
        "载入 {} 帧  {}×{} 网格  单帧 {}×{}  名义步距 {}mm".format(
            len(frames), rows, cols, w, h, pitch_mm
        )
    )

    # ---- 步距求解：两条口径，同一套输出 ----
    method = args.method
    ux = uy = vx = vy = 0.0
    edges = []
    if method in ("auto", "points"):
        print("\n【口径一】颗粒点集投票（原方法）")
        sx, sy, edges_p = estimate_steps(centers, rows, cols, args.min_votes)
        n_ok = sum(1 for e in edges_p if e[4])
        for kind, a, b, got, ok in edges_p:
            s = (
                "无投票"
                if got is None
                else "dx={:8.1f} dy={:8.1f} 票{:3d}".format(got[0], got[1], got[2])
            )
            print("  {} {}→{}  {}  {}".format(kind, a, b, s, "[采信]" if ok else ""))
        print("  点集解: X={:.1f}px  Y={:.1f}px  采信 {} 条".format(sx, sy, n_ok))
        if method == "points" or (sx > 0 and sy > 0 and n_ok >= 6):
            method = "points"
            ux, vy = sx, sy
            edges = edges_p
        else:
            print("  → 采信边不足，自动转【口径二】SIFT+CLAHE 配准")

    if method != "points":
        print("\n【口径二】SIFT+CLAHE + RANSAC（每帧 CLAHE 拉对比后提点）")
        ux, uy, vx, vy, edges = estimate_edges_sift(frames, rows, cols, args.min_inliers)
        for kind, a, b, got, ok in edges:
            s = (
                "无匹配"
                if got is None
                else "dx={:8.1f} dy={:8.1f} 内点{:3d}".format(got[0], got[1], got[2])
            )
            print("  {} {}→{}  {}  {}".format(kind, a, b, s, "[采信]" if ok else ""))
        print(
            "  SIFT 解: 走一列 (+{:.1f}, {:+.1f})px  走一行 ({:+.1f}, +{:.1f})px".format(
                ux, uy, vx, vy
            )
        )
        method = "sift"

    if args.step_x > 0:
        ux = args.step_x
    if args.step_y > 0:
        vy = args.step_y
    if ux <= 0 or vy <= 0:
        print("步距求解失败，请用 --step-x / --step-y 手工指定")
        return 3

    # 交叉项：板子摆歪 1~2° 时列走一步也带点 dy、行走一步也带点 dx（只在 SIFT 口径下有意义）
    if method == "sift":
        cx, cy = uy, vx
    else:
        cx, cy = 0.0, 0.0
    px_mm_step = (ux + vy) / 2.0 / pitch_mm

    def pos_of(keys):
        """格点模型取子集（逐行图用）。"""
        return {
            k: ((cols - k[1]) * ux + (rows - k[0]) * cx, (cols - k[1]) * cy + (rows - k[0]) * vy)
            for k in keys
        }

    pos = pos_of(list(frames))
    rot_deg = math.degrees(math.atan2(cx, ux)) if method == "sift" else 0.0
    deskew = bool(not args.no_deskew and abs(rot_deg) > 0.5)
    angle = -rot_deg if deskew else 0.0

    out_root = args.out_dir or os.path.join(args.dir, "拼接")
    tot_dir = os.path.join(out_root, "总图")
    row_dir = os.path.join(out_root, "逐行")
    try:
        os.makedirs(tot_dir, exist_ok=True)
    except OSError as exc:
        print("输出目录建不了 {}：{}".format(tot_dir, exc))
        return 4

    st, canvas = compose_with_pos(frames, pos, cols, rows, (px_mm_step, px_mm_step))
    if deskew:
        canvas, pos, _shift = deskew_canvas(canvas, pos, angle, (w, h))
        print("  板子歪 {:.2f}° → 已转正，画面按同角度旋转".format(rot_deg))
    ch, cw = canvas.shape[:2]
    print("\n总图 {}×{}  宽高比 {:.3f}（正方形=1.000）".format(cw, ch, cw / float(ch)))
    imwrite_u(os.path.join(tot_dir, "总拼接_去重.png"), canvas)
    imwrite_u(os.path.join(tot_dir, "总拼接_坐标.png"), draw_overlay(canvas, frames, pos))

    # 逐帧位置（给 board_results.py 用：保证「图里画的框」和「表里数的颗粒」同一坐标系）
    pos_json = os.path.join(out_root, "逐帧位置.json")
    try:
        with open(pos_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "method": method,
                    "lattice": {"ux": ux, "uy": cx, "vx": cy, "vy": vy},
                    "pitch_mm": pitch_mm,
                    "deskew_deg": angle,
                    "rows": rows,
                    "cols": cols,
                    "frame_size": [w, h],
                    "pos": {"r{:02d}c{:02d}".format(k[0], k[1]): list(v) for k, v in pos.items()},
                },
                f,
                ensure_ascii=False,
                indent=1,
            )
        print("逐帧位置:", pos_json)
    except OSError as exc:
        print("逐帧位置写失败 {}：{}".format(pos_json, exc))

    # 逐行图（先一行行拼，再合总图 —— 与 1127 流程一致）
    if not args.no_row_wise:
        try:
            os.makedirs(row_dir, exist_ok=True)
        except OSError as exc:
            print("逐行图目录建不了 {}：{}（跳过逐行图）".format(row_dir, exc))
            args.no_row_wise = True
    if not args.no_row_wise:
        for r in range(1, rows + 1):
            sub = {k: frames[k] for k in frames if k[0] == r}
            if not sub:
                continue
            sub_pos = pos_of(list(sub))
            _st, row_canvas = compose_with_pos(sub, sub_pos, cols, 1, (px_mm_step, px_mm_step))
            imwrite_u(os.path.join(row_dir, "r{:02d}_逐行_去重.png".format(r)), row_canvas)
            imwrite_u(
                os.path.join(row_dir, "r{:02d}_逐行_坐标.png".format(r)),
                draw_overlay(row_canvas, sub, sub_pos),
            )
            print("  逐行 r{:02d}: {}×{}".format(r, row_canvas.shape[1], row_canvas.shape[0]))

    # 报告
    n_ok_h = sum(1 for e in edges if e[4] and e[0] == "H")
    n_ok_v = sum(1 for e in edges if e[4] and e[0] == "V")
    tag_vote = "票" if method == "points" else "内点"
    rot = rot_deg
    lines = [
        "配准拼接报告（tools/stitch_points.py，method={}）".format(method),
        "=" * 46,
        "批次: {}".format(os.path.abspath(args.dir)),
        "帧数: {}  网格: {} 行 × {} 列  单帧: {}×{}".format(len(frames), rows, cols, w, h),
        "名义步距: {:g} mm".format(pitch_mm),
        "",
        "一、步距（{}）".format("颗粒点集投票" if method == "points" else "SIFT+CLAHE 特征配准"),
        "  走一列（列间）: dx={:.1f}px  dy={:+.1f}px   采信 {}/{} 条水平边".format(
            ux, cx, n_ok_h, rows * (cols - 1)
        ),
        "  走一行（行间）: dx={:+.1f}px  dy={:.1f}px   采信 {}/{} 条垂直边".format(
            cy, vy, n_ok_v, cols * (rows - 1)
        ),
        "  两轴步距 {:.1f} / {:.1f}px，比 {:.4f}".format(ux, vy, vy / ux if ux else 0.0),
        "  交叉项 : 列走一步 dy={:+.2f}px、行走一步 dx={:+.2f}px → 板子在载物台上转了 {:.2f}°".format(
            cx, cy, rot
        ),
        "  转角处理: {}".format(
            "已把总图整体转 {:+.2f}° 转正（位置同步转，CSV 坐标与图一致）".format(angle)
            if deskew
            else "未转正（|转角|≤0.5° 或 --no-deskew）"
        ),
        "",
        "二、画布",
        "  {}×{}  宽高比 {:.3f}".format(cw, ch, cw / float(ch)),
        "  预期: (cols-1)*{} + {} = {}   (rows-1)*{} + {} = {}".format(
            int(round(ux)), w, int((cols - 1) * ux + w), int(round(vy)), h, int((rows - 1) * vy + h)
        ),
        "",
        "三、标定提示",
        "  若名义步距 {:g}mm 可信 → {:.1f} px/mm（1px≈{:.2f}μm）".format(
            pitch_mm, px_mm_step, 1000.0 / px_mm_step
        ),
        "  正式标定请用 20mm 板框在总图上重测（board_results.py 会自己做一次）。",
        "",
        "四、每条边明细",
    ]
    for kind, a, b, got, ok in edges:
        if got is None:
            s = "无匹配/无投票"
        else:
            s = "dx={:8.1f} dy={:8.1f} {}{:3d}".format(got[0], got[1], tag_vote, got[2])
        lines.append("  {} {}→{}  {}  {}".format(kind, a, b, s, "采信" if ok else "未采信"))
    lines += [
        "",
        "五、口径",
        "  · 位置按「画布列=C+1-原列、画布行=R+1-原行」摆放，照片像素不翻转（与 1127 一致）。",
        "  · 融合为 Voronoi 最近帧硬缝：同一像素只取离帧中心最近的那一帧，同一颗粒只落一次。",
        "  · 未采信的边退回格点模型（同一套步距），接缝未经特征验证。",
        "  · 04_拼接/逐帧位置.json 与 05_结果表 同一坐标系来源，删了框和表会对不上。",
    ]
    rep = os.path.join(tot_dir, "拼接报告.txt")
    try:
        with open(rep, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    except OSError as exc:
        print("报告写失败 {}：{}".format(rep, exc))
    print("\n" + "\n".join(lines[:22]))
    print("\n报告:", rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
