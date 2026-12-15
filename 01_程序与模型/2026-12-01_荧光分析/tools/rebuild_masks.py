# -*- coding: utf-8 -*-
"""在总拼接图上重建掩膜：把「一根纤维被切成好几个方块框」重新合成一个整体目标。

要解决的问题（2026-11-29 第二组暴露）：
    板端是**逐帧 det 识别**，每帧各自出框；细长目标在 det 里回归不稳，
    于是一根长纤维被切成 N 个相邻小框，每个框内做局部 Otsu 只留最大连通域，
    拼到一张图上就变成「同一根纤维身首异处、排成一串正方形」。
    tools/board_results.py 的 mask_in_box 还把长宽比 >3 的连杆状掩膜直接丢弃
    （注释写着「荧光只有近圆颗粒，没有纤维」）——现在样品里有纤维，这条规则会
    把纤维整根吃掉。

本脚本的口径（与框级流程互补，不替换）：
    1. **不再逐框**：直接在已经配准、已经 Voronoi 去重的总图上做一次全局分割，
       一根纤维只要像素连通就是**一个**连通域，物理上不可能被切碎。
    2. **相对亮度平场**：rel = G / blur(G)，抵消接缝亮度差和暗角，
       这样跨缝的纤维不会被亮度跳变截断。
    3. **双通道分割**（实测 2026-11-29：颗粒 rel 4~8，纤维 rel 1.5~3，背景 rel 0.9~1.15）：
       通道 A「亮目标」= 低阈值连通域中**含高亮种子**的那些 → 边界准、噪声进不来；
       通道 B「暗长条」= 低阈值 + 闭运算，只收长径比大、长度够的 → 专补纤维。
       单靠一个阈值做不到：压住噪声就丢纤维，放开阈值就满屏假点。
    4. **剔除板框与板外**：边框条带挖掉 + 板框外清零，
       板端那串「沿边线排布的小方框假检出」自然消失。
    5. 面积/当量直径/长径比**全部在全局掩膜上量**，不经过框。
    6. **与板端框交叉验证**：每个重建目标报告它合并了几个板端框，
       这样「原来 5 个框 = 现在 1 个目标」有据可查。

用法：
    python tools/rebuild_masks.py --dir "1129实验/第二组"
    python tools/rebuild_masks.py --dir "1129实验/第二组" --th-seed 2.5 --min-area 100
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from statistics import median

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from detect_grid import detect_board_lines, imwrite_u  # noqa: E402

PX_PER_MM_FALLBACK = 332.19  # 第二组板框实测（6673px ÷ 20mm）

CAT_FIBER = "纤维"
CAT_FRAG = "碎片"
CAT_PART = "颗粒"
CAT_BEAD = "球状"
CAT_COLORS = {  # BGR
    CAT_FIBER: (0, 220, 255),
    CAT_FRAG: (40, 150, 255),
    CAT_PART: (90, 255, 120),
    CAT_BEAD: (255, 210, 70),
}
# 类别编号（用户指定的 00_ / 01_ 前缀）
# 2026-12-01 用户要求：球状/颗粒/碎片本质是一回事，合成「颗粒」，只留两类。
CAT_ORDER_TWO = [CAT_FIBER, CAT_PART]
CAT_ORDER_FOUR = [CAT_FIBER, CAT_FRAG, CAT_PART, CAT_BEAD]
CAT_CODE = {CAT_FIBER: 0, CAT_FRAG: 1, CAT_PART: 2, CAT_BEAD: 3}


# ---------------- 读入 ----------------
def imread_u(path):
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


# ---------------- 相对亮度平场 ----------------
def relative_brightness(img, ds=4, sigma_small=25.0):
    """rel = G / blur(G)。荧光图 B/R 几乎为 0，只看 G 通道。

    背景用降采样后再高斯，等效核很大但很快（7531×6911 上直接大核模糊要几十秒）。
    """
    g = img[:, :, 1].astype(np.float32)
    h, w = g.shape
    small = cv2.resize(g, (max(1, w // ds), max(1, h // ds)), interpolation=cv2.INTER_AREA)
    bg_s = cv2.GaussianBlur(small, (0, 0), sigma_small)
    bg = cv2.resize(bg_s, (w, h), interpolation=cv2.INTER_LINEAR)
    np.maximum(bg, 1.5, out=bg)  # 防止全黑区把噪声放大成前景
    return g, g / bg


# ---------------- 双通道分割 ----------------
def segment_dual(rel, g, th_low, th_seed, g_floor, g_seed, close_b, seed_min_area=30):
    """返回 (mask_strong, mask_long)。

    mask_strong: 低阈值连通域中「含高亮种子」的那些（形态学重建的连通域等价实现）。
    mask_long  : 低阈值 + 闭运算，给长条纤维用。

    seed_min_area: 种子先按连通域面积筛一道 —— 荧光背景里有零星 rel>3 的孤立噪点，
                   不筛的话每个噪点都会给一个假目标撑边界（实测 2026-11-29）。
    """
    low = ((rel > th_low) & (g > g_floor)).astype(np.uint8)
    seed = ((rel > th_seed) & (g > g_seed)).astype(np.uint8)

    # 种子去孤立噪点
    ns, ls, ss, _ = cv2.connectedComponentsWithStats(seed, connectivity=8)
    keep_s = np.zeros(ns, dtype=bool)
    if ns > 1:
        keep_s[1:] = ss[1:, cv2.CC_STAT_AREA] >= seed_min_area
    seed = np.where(keep_s[ls], 1, 0).astype(np.uint8)

    n, lab = cv2.connectedComponents(low, connectivity=8)
    has_seed = np.zeros(n, dtype=bool)
    if seed.any():
        has_seed[np.unique(lab[seed > 0])] = True
    has_seed[0] = False
    mask_strong = np.where(has_seed[lab], 255, 0).astype(np.uint8)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_b, close_b))
    mask_long = cv2.morphologyEx(low * 255, cv2.MORPH_CLOSE, k)
    mask_long = cv2.morphologyEx(mask_long, cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return mask_strong, mask_long


def remove_frame_lines(mask, board_rect, band=180, min_len=110):
    """在板框四条边的条带内，把贴近边框的横/竖直线结构挖掉。

    为什么不能只用 board_line_mask：计数板边框是双线甚至三线，
    detect_board_lines 只认最外侧那一条，内框线会漏；漏掉的残线在掩膜里是
    5~15px 宽、100~300px 长的竖条，会被判成「纤维」
    （2026-12-01 实测：右边线残留 47 个竖条，全被当成纤维）。

    只在 ±band 的条带里做，板内真正的直纤维不会被误删。
    """
    if not board_rect:
        return mask, None
    H, W = mask.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in board_rect]
    kh = cv2.getStructuringElement(cv2.MORPH_RECT, (min_len, 1))
    kv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_len))
    out = mask.copy()
    lines = np.zeros_like(mask)
    bands = [
        (max(0, y0 - band), min(H, y0 + band), 0, W),      # 上边框
        (max(0, y1 - band), min(H, y1 + band), 0, W),      # 下边框
        (0, H, max(0, x0 - band), min(W, x0 + band)),      # 左边框
        (0, H, max(0, x1 - band), min(W, x1 + band)),      # 右边框
    ]
    for ya, yb, xa, xb in bands:
        sub = mask[ya:yb, xa:xb]
        if sub.size == 0:
            continue
        hln = cv2.morphologyEx(sub, cv2.MORPH_OPEN, kh)
        vln = cv2.morphologyEx(sub, cv2.MORPH_OPEN, kv)
        ln = cv2.bitwise_or(hln, vln)
        if not ln.any():
            continue
        ln = cv2.dilate(ln, np.ones((3, 3), np.uint8), iterations=1)
        lines[ya:yb, xa:xb] |= ln
        out[ya:yb, xa:xb] = cv2.subtract(sub, ln)
    return out, lines


def remove_straight_lines(mask, min_len=601):
    """剔除笔直长线（板框、盖玻片边、划痕）。

    用长度 min_len 的水平/垂直直线核做开运算：只有“一直直到底”的结构会被留下。
    纤维通常带弯曲，拿不到这么长的连续直线段，所以不会被误删；
    阈值默认 601px≈1.8mm，而微塑料纤维绝大多数 <1mm，留了足够余量。
    """
    if min_len < 15:
        return mask, None
    kh = cv2.getStructuringElement(cv2.MORPH_RECT, (min_len, 1))
    kv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_len))
    h_lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kh)
    v_lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kv)
    lines = cv2.bitwise_or(h_lines, v_lines)
    if not lines.any():
        return mask, lines
    lines = cv2.dilate(lines, np.ones((3, 3), np.uint8), iterations=1)
    return cv2.subtract(mask, lines), lines


# ---------------- 板框亮线 / 板外剔除 ----------------
def merge_bands(bands, gap=60):
    """合并靠近的亮线条带。

    计数板边框在荧光下是一条粗线，find_light_lines 会把它切成好几段（实测 2026-12-01：
    右边线被拆成 7106-7113 / 7140-7145 / 7166-7180 三段），中间的空隙刚好把“要挖掉的
    掩膜”断成三条，缝隙里残留的边线又被切成 47 个竖条当成纤维。
    所以先把间距小于 gap 的条带并成一条。
    """
    if not bands:
        return []
    bs = sorted((int(a), int(b)) for a, b in bands)
    out = [[bs[0][0], bs[0][1]]]
    for a, b in bs[1:]:
        if a - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def board_line_mask(shape, diag, pad=6, gap=60):
    """把 detect_board_lines 找到的边框条带（合并后）做成「要挖掉」的掩膜。"""
    m = np.zeros(shape[:2], dtype=np.uint8)
    h, w = shape[:2]
    for a, b in merge_bands(diag.get("col_bands", []), gap):
        x0, x1 = max(0, a - pad), min(w, b + pad)
        m[:, x0:x1] = 255
    for a, b in merge_bands(diag.get("row_bands", []), gap):
        y0, y1 = max(0, a - pad), min(h, b + pad)
        m[y0:y1, :] = 255
    return m


def outside_board_mask(shape, rect, margin):
    """板框外的区域一律置为要挖掉（板外没有样品，只有台面/玻璃边）。"""
    m = np.zeros(shape[:2], dtype=np.uint8)
    if not rect:
        return m
    x0, y0, x1, y1 = rect
    x0 = max(0, int(x0) - margin)
    y0 = max(0, int(y0) - margin)
    x1 = min(shape[1], int(x1) + margin)
    y1 = min(shape[0], int(y1) + margin)
    m[:y0, :] = 255
    m[y1:, :] = 255
    m[:, :x0] = 255
    m[:, x1:] = 255
    return m


# ---------------- 特征 + 分类 ----------------
def measure(row, ppmm):
    """把一个连通域的统计量换成物理量（µm）。row 是 stats 的单行 (5,)。"""
    row = np.asarray(row).ravel()
    area = float(row[cv2.CC_STAT_AREA])
    w = float(row[cv2.CC_STAT_WIDTH])
    h = float(row[cv2.CC_STAT_HEIGHT])
    long_side = max(w, h)
    short_side = max(1.0, min(w, h))
    eq_d_um = 2.0 * math.sqrt(area / math.pi) / ppmm * 1000.0
    return {
        "area_px": int(round(area)),
        "w_px": int(round(w)),
        "h_px": int(round(h)),
        "eq_d_um": eq_d_um,
        "long_um": long_side / ppmm * 1000.0,
        "short_um": short_side / ppmm * 1000.0,
        "aspect": long_side / short_side,
        "fill": area / (w * h) if w * h > 0 else 0.0,
    }


def classify(f, fiber_ar, frag_ar, part_ar, fiber_min_um, two_class=False,
             fiber_fill=0.45, fiber_fill_min_um=150.0):
    """定类别。

    two_class=True（默认口径）：只分「纤维」和「颗粒」两类——
        球状/颗粒/碎片本质上都是颗粒状的微塑料，按形状再拆三类只会引起串类争议。

    纤维判据用**两条并列**，单靠长宽比会漏弯曲纤维：
      a) aspect ≥ fiber_ar 且 长 ≥ fiber_min_um   —— 直纤维
      b) fill ≤ fiber_fill 且 长 ≥ fiber_fill_min_um —— 弯曲纤维
    为什么 b 必要：U 形/螺旋形纤维的外接矩形接近正方形，aspect 只有 1.0~2.4，
    但填充率极低（实测弯曲纤维 fill 0.13~0.22，实心颗粒 0.55~0.85）。
    2026-12-01 实测：16 根弯曲纤维因为 aspect<2.5 全被误判成颗粒。
    """
    is_fiber = ((f["aspect"] >= fiber_ar and f["long_um"] >= fiber_min_um)
                or (f["fill"] <= fiber_fill and f["long_um"] >= fiber_fill_min_um))
    if is_fiber:
        return CAT_FIBER
    if two_class:
        return CAT_PART
    if f["aspect"] >= frag_ar:
        return CAT_FRAG
    if f["aspect"] >= part_ar:
        return CAT_PART
    return CAT_BEAD


# ---------------- 与板端框交叉验证 ----------------
def load_board_boxes(csv_path):
    out = []
    try:
        f = open(csv_path, "r", encoding="utf-8-sig", newline="")
    except OSError as e:
        print("[!] 读不到板端框表（交叉验证跳过）: {} ({})".format(csv_path, e))
        return out
    with f:
        for r in csv.DictReader(f):
            try:
                out.append({
                    "id": r.get("id", ""),
                    "cls": r.get("cls", ""),
                    "cx_px": float(r["cx_px"]),
                    "cy_px": float(r["cy_px"]),
                    "x1": float(r["x1"]),
                    "y1": float(r["y1"]),
                    "x2": float(r["x2"]),
                    "y2": float(r["y2"]),
                })
            except (KeyError, ValueError, TypeError):
                continue
    return out


def attach_box_counts(items, boxes, iou_thr=0.05):
    """给每个重建目标统计「落在它范围内的板端框个数」——碎片化的直接证据。"""
    if not boxes:
        return
    for it in items:
        ax1, ay1 = it["x_px"], it["y_px"]
        ax2, ay2 = ax1 + it["w_px"], ay1 + it["h_px"]
        n = 0
        for b in boxes:
            # 判据用「框心落在目标外接矩形内」，比 IOU 更稳（框通常比目标小很多）
            if ax1 <= b["cx_px"] <= ax2 and ay1 <= b["cy_px"] <= ay2:
                n += 1
        it["n_boxes"] = n


def dump_rel(rel, path):
    """把相对亮度 rel 导成可视化总图（0.6~2.0 线性映射到 0~255）。"""
    vis = np.clip(rel, 0.6, 2.0)
    vis = ((vis - 0.6) / 1.4 * 255.0).astype(np.uint8)
    vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
    d = os.path.dirname(path)
    if d:
        try:
            os.makedirs(d, exist_ok=True)
        except OSError as exc:
            print("[!] 对比度总图目录建不了: {}".format(exc))
            return False
    return imwrite_u(path, vis)


def exclude_seam_bands(mask_a, mask_b, seam_json, pad):
    """把拼接连缝两侧 ±pad 像素清零，返回排除的缝条数。

    为什么需要：拼图是 Voronoi 硬缝，相邻帧亮度/暗角不同，缝边形成一道
    几十像素宽的亮度台阶；rel=G/blur(G) 对台阶敏感，通道B会把缝边当细长
    暗线收进来，变成一串假「纤维」。这些目标物理上不存在，直接排除。
    缝位来自 04_拼接/逐帧位置.json（与拼接同一坐标系）。
    """
    try:
        with open(seam_json, encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError) as exc:
        print("[!] 接缝位置读不到，跳过接缝排除: {}".format(exc))
        return 0
    try:
        fw, fh = meta["frame_size"]
        pos = meta["pos"]
    except (KeyError, TypeError, ValueError):
        print("[!] 接缝位置格式不对，跳过接缝排除")
        return 0
    xs = sorted({round(v[0], 1) for v in pos.values()})
    ys = sorted({round(v[1], 1) for v in pos.values()})
    H, W = mask_a.shape[:2]
    bands = 0
    for vals, f, vertical in ((xs, fw, True), (ys, fh, False)):
        for i in range(len(vals) - 1):
            if vals[i + 1] - vals[i] < f * 0.2:
                continue
            c = int(round((vals[i] + vals[i + 1]) / 2.0 + f / 2.0))
            lo, hi = max(0, c - pad), min(W if vertical else H, c + pad + 1)
            if vertical:
                mask_a[:, lo:hi] = 0
                mask_b[:, lo:hi] = 0
            else:
                mask_a[lo:hi, :] = 0
                mask_b[lo:hi, :] = 0
            bands += 1
    return bands


def exclude_grid_lines(mask_a, mask_b, board_rect, ppmm, grid_mm, pad):
    """把计数板印制网格线两侧 ±pad 清零，返回每边格数。

    为什么需要：板面印有 2.5mm 格线，亮度不均 + 拼接使线变成断续亮点，
    rel 分割后每段连成一个细长连通域，长径比很大 → 被判成“纤维”。
    它们确实存在，但不是样品目标，必须排除。
    """
    x0, y0, x1, y1 = board_rect
    if ppmm <= 0:
        return 0
    n = int(round(((x1 - x0) / ppmm) / grid_mm))
    if n < 2 or n > 64:
        return 0
    H, W = mask_a.shape[:2]
    for k in range(1, n):
        xc = int(round(x0 + k * (x1 - x0) / n))
        lo, hi = max(0, xc - pad), min(W, xc + pad + 1)
        mask_a[:, lo:hi] = 0
        mask_b[:, lo:hi] = 0
        yc = int(round(y0 + k * (y1 - y0) / n))
        lo, hi = max(0, yc - pad), min(H, yc + pad + 1)
        mask_a[lo:hi, :] = 0
        mask_b[lo:hi, :] = 0
    return n


def cluster_box_chains(boxes, gap_factor=1.4):
    """把板端框按中心距串起来：中心距 < gap_factor×框长 → 同一根纤维被切碎。

    只为出报告数字，不影响重建结果。
    """
    if not boxes:
        return 0, 0, 0
    pts = [(b["cx_px"], b["cy_px"], b["x2"] - b["x1"], b["y2"] - b["y1"]) for b in boxes]
    used = [False] * len(pts)
    chains = members = longest = 0
    for i in range(len(pts)):
        if used[i]:
            continue
        stack = [i]
        used[i] = True
        n = 0
        while stack:
            j = stack.pop()
            n += 1
            xj, yj, wj, hj = pts[j]
            lim = gap_factor * max(wj, hj)
            for k in range(len(pts)):
                if used[k]:
                    continue
                xk, yk, wk, hk = pts[k]
                if math.hypot(xk - xj, yk - yj) <= lim:
                    used[k] = True
                    stack.append(k)
        if n >= 3:
            chains += 1
            members += n
            longest = max(longest, n)
    return chains, members, longest


# ---------------- 前后对比图 ----------------
def worst_chain_center(boxes, win=900.0, step=250.0):
    """取板端框最密集的位置——通常就是一根纤维被切碎的地方（备用口径）。"""
    if not boxes:
        return None
    xs = [b["cx_px"] for b in boxes]
    ys = [b["cy_px"] for b in boxes]
    best = None
    best_n = -1
    for gx in range(int(min(xs)), int(max(xs)) + 1, int(step)):
        for gy in range(int(min(ys)), int(max(ys)) + 1, int(step)):
            n = sum(1 for b in boxes
                    if abs(b["cx_px"] - gx) < win / 2 and abs(b["cy_px"] - gy) < win / 2)
            if n > best_n:
                best, best_n = (gx, gy), n
    return best


def merge_spots(items, top_k):
    """取「吞并板端框最多」的目标中心：那里就是「一根纤维被切成 N 个方块」现场。"""
    cand = [it for it in items if it.get("n_boxes", 0) >= 2]
    cand.sort(key=lambda d: -d["n_boxes"])
    spots = []
    for it in cand:
        cx = it["x_px"] + it["w_px"] / 2.0
        cy = it["y_px"] + it["h_px"] / 2.0
        # 扎堆的只留一个，避免几张图看同一个地方
        if any(math.hypot(cx - s[0], cy - s[1]) < 800 for s in spots):
            continue
        spots.append((cx, cy, it["n_boxes"], it["id"], it["cat"]))
        if len(spots) >= top_k:
            break
    return spots


def crop_pair(img_a, img_b, center, size, gap_color=45):
    w, h = size
    H, W = img_a.shape[:2]
    x0 = max(0, min(W - w, int(center[0] - w // 2)))
    y0 = max(0, min(H - h, int(center[1] - h // 2)))
    a = img_a[y0:y0 + h, x0:x0 + w]
    b = img_b[y0:y0 + h, x0:x0 + w]
    if b.ndim == 2:
        b = cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)
    gap = np.full((h, 24, 3), gap_color, dtype=np.uint8)
    return np.hstack([a, gap, b]), (x0, y0)


def label_strip(img, text, height=34):
    w = img.shape[1]
    bar = np.full((height, w, 3), 25, dtype=np.uint8)
    cv2.putText(bar, text, (10, height - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


# ---------------- 主流程 ----------------
def run(args) -> int:
    root = args.dir
    canvas_path = args.canvas or os.path.join(root, "04_拼接", "总拼接_去重.png")
    mark_before_path = os.path.join(root, "04_拼接", "总拼接_识别框.png")
    out_dir = args.out_dir or os.path.join(root, "04_拼接", "重建")

    img = imread_u(canvas_path)
    if img is None:
        print("[x] 读不到总拼接图：{}".format(canvas_path))
        return 2
    H, W = img.shape[:2]
    print("[i] 画布 {}×{}".format(W, H))

    # ---- 1. 板框检测（顺便拿 px/mm，与 board_results 同一套）----
    rb, cb, diag = detect_board_lines(img)
    ppmm = PX_PER_MM_FALLBACK
    board_rect = None
    # 条带先合并：粗边框会被切段，不合并的话缝隙残线会变成一堆假目标
    rb_m = merge_bands(rb, args.band_gap)
    cb_m = merge_bands(cb, args.band_gap)
    # 去缝/重编码后画布最外面 1~3 px 可能出现假条带，会把板框外边界撑到图像边缘，
    # 使 px/mm 被高估（2026-12-01 实测：131.8 对 124.3）。贴边的条带一律不采信。
    rb_m = _drop_edge_bands(rb_m, H)
    cb_m = _drop_edge_bands(cb_m, W)
    if len(cb_m) >= 2 and len(rb_m) >= 2:
        # 取条带的外边界（不是中心）：板框外没有样品，宁可多切一点
        x0 = float(cb_m[0][0])
        x1 = float(cb_m[-1][1])
        y0 = float(rb_m[0][0])
        y1 = float(rb_m[-1][1])
        if x1 - x0 > 200 and y1 - y0 > 200:
            board_rect = (x0, y0, x1, y1)
            ppmm = ((x1 - x0) + (y1 - y0)) / 2.0 / args.board_mm
    source = "板框测量（假定边长 {:g} mm）".format(args.board_mm)
    if args.px_per_mm is not None:
        ppmm, source = args.px_per_mm, "手动标定"
    elif not board_rect and args.scan_scale:
        ppmm, source = args.scan_scale, "未识别板框，使用拼接估值（可能含机械先验），尺寸仅供参考"
    elif not board_rect:
        source = "未识别板框，沿用历史参考值，勿直接引用"
    if not math.isfinite(ppmm) or ppmm <= 0:
        raise ValueError("标定值必须为正数")
    print("[i] px/mm = {:.2f}（{}）".format(ppmm, source))
    print("[i] 边框条带 行{}→{} 条  列{}→{} 条".format(
        len(rb), len(rb_m), len(cb), len(cb_m)))

    # ---- 2. 相对亮度 + 双通道分割 ----
    g, rel = relative_brightness(img)
    if args.rel_out:
        dump_rel(rel, args.rel_out)
        print("[i] 对比度总图已导出: {}".format(args.rel_out))
    mask_a, mask_b = segment_dual(rel, g, args.th_low, args.th_seed,
                                  args.g_floor, args.g_seed, args.close_b,
                                  args.seed_min_area)
    print("[i] 通道A(亮目标) {:.3f}%  通道B(低阈值) {:.3f}%".format(
        (mask_a > 0).mean() * 100, (mask_b > 0).mean() * 100))

    # ---- 3. 挖掉板框条带 + 板外 + 笔直长线 ----
    drop = np.zeros_like(mask_a)
    if not args.keep_board_lines:
        drop |= board_line_mask(mask_a.shape, diag, pad=args.line_pad, gap=args.band_gap)
    if board_rect and not args.keep_outside:
        drop |= outside_board_mask(mask_a.shape, board_rect, args.outside_margin)
    if not args.keep_straight:
        mask_a, lines_a = remove_straight_lines(mask_a, args.straight_len)
        mask_b, lines_b = remove_straight_lines(mask_b, args.straight_len)
        n_line_a = 0 if lines_a is None else int((lines_a > 0).sum())
        n_line_b = 0 if lines_b is None else int((lines_b > 0).sum())
        if n_line_a or n_line_b:
            print("[i] 剔除笔直长线（≥{}px）: 通道A {} px，通道B {} px".format(
                args.straight_len, n_line_a, n_line_b))
    # 板框带内的横/竖直线结构精剔（内框线、双线都靠这一步）
    if not args.no_frame_lines and board_rect:
        mask_a, fl_a = remove_frame_lines(mask_a, board_rect, args.frame_band, args.frame_min_len)
        mask_b, fl_b = remove_frame_lines(mask_b, board_rect, args.frame_band, args.frame_min_len)
        nf_a = 0 if fl_a is None else int((fl_a > 0).sum())
        nf_b = 0 if fl_b is None else int((fl_b > 0).sum())
        print("[i] 板框带内精剔长线（±{}px 带、长度≥{}px）: 通道A {} px，通道B {} px".format(
            args.frame_band, args.frame_min_len, nf_a, nf_b))
    mask_a[drop > 0] = 0
    mask_b[drop > 0] = 0
    print("[i] 剔除板框条带 {} 条{}".format(
        len(diag.get("row_bands", [])) + len(diag.get("col_bands", [])),
        "  + 板外区域" if (board_rect and not args.keep_outside) else ""))
    # 接缝带排除：Voronoi 硬缝两侧帧边缘有暗角，rel 会在缝边起响应形成假细线。
    # 默认关闭（不传 --seam-json 时行为与旧版完全一致）；传了就按缝位±pad 清零。
    if args.seam_json:
        nb = exclude_seam_bands(mask_a, mask_b, args.seam_json, args.seam_pad)
        print("[i] 接缝带排除：{} 条缝 × ±{}px（≈{:.0f}µm）".format(
            nb, args.seam_pad, args.seam_pad / ppmm * 1000.0))
    # 计数板印制网格线排除：1201 这批实测网格周期 2.5mm，线被打断后成串虚线，
    # 会被当成“纤维”。这里按格线位置±grid_pad 清零（默认关闭）。
    if args.board_grid_mm > 0 and board_rect:
        ng = exclude_grid_lines(mask_a, mask_b, board_rect, ppmm,
                                args.board_grid_mm, args.grid_pad)
        print("[i] 计数板网格线排除：{}×{} 格（每格 {:g}mm），{} 条线 × ±{}px（≈{:.0f}µm）".format(
            ng, ng, args.board_grid_mm, max(0, (ng - 1) * 2),
            args.grid_pad, args.grid_pad / ppmm * 1000.0))

    # ---- 4. 通道A：全部连通域（亮目标）----
    n_a, lab_a, stats_a, cent_a = cv2.connectedComponentsWithStats(mask_a, connectivity=8)

    # 板框四边内缩后的「可用区」：这里面的目标才留下
    inner_rect = None
    if board_rect and args.edge_inset > 0:
        ins = float(args.edge_inset)
        inner_rect = (board_rect[0] + ins, board_rect[1] + ins,
                      board_rect[2] - ins, board_rect[3] - ins)
        print("[i] 板框四边各向内缩 {:.0f}px（≈{:.2f}mm）内的目标全部删".format(
            ins, ins / ppmm))

    items = []
    drop_small = drop_long = drop_edge = drop_blob = 0
    drop_by_cat = {"edge": {}, "blob": {}}  # 按类别记账，方便解释“纤维怎么变少了”
    dropped_a = []  # 要同步从掩膜里挖掉的 label
    for i in range(1, n_a):
        f = measure(stats_a[i], ppmm)
        if f["area_px"] < args.min_area:
            drop_small += 1
            dropped_a.append(i)
            continue
        if not args.keep_long and f["aspect"] > args.line_ar and f["long_um"] > args.line_um:
            drop_long += 1
            dropped_a.append(i)
            continue
        bx = int(round(float(stats_a[i, cv2.CC_STAT_LEFT])))
        by = int(round(float(stats_a[i, cv2.CC_STAT_TOP])))
        # 四边剔除：贴边的不管大小、不管形状，一律不留
        if inner_rect and not _inside_rect(bx, by, f["w_px"], f["h_px"], inner_rect):
            drop_edge += 1
            _bump(drop_by_cat["edge"], classify(
                f, args.fiber_ar, args.frag_ar, args.part_ar, args.fiber_min_um,
                two_class=(args.classes == 2),
                fiber_fill=args.fiber_fill,
                fiber_fill_min_um=args.fiber_fill_min_um))
            dropped_a.append(i)
            continue
        # 特别小的点状颗粒：面积小 + 长径比小（长条即使小也留下）
        if (args.drop_blob_area > 0
                and f["aspect"] < args.drop_blob_aspect
                and f["area_px"] < args.drop_blob_area):
            drop_blob += 1
            _bump(drop_by_cat["blob"], classify(
                f, args.fiber_ar, args.frag_ar, args.part_ar, args.fiber_min_um,
                two_class=(args.classes == 2),
                fiber_fill=args.fiber_fill,
                fiber_fill_min_um=args.fiber_fill_min_um))
            dropped_a.append(i)
            continue
        cx, cy = cent_a[i]
        f.update({
            "x_px": bx,
            "y_px": by,
            "src": "A",
        })
        _finish_item(f, args, ppmm, board_rect, cx, cy)
        items.append(f)

    # ---- 5. 通道B：只补「长条且够大」的，且不与 A 已收录的重叠 ----
    n_b, lab_b, stats_b, cent_b = cv2.connectedComponentsWithStats(mask_b, connectivity=8)
    added_b = 0
    dropped_b = []
    for i in range(1, n_b):
        f = measure(stats_b[i], ppmm)
        if f["area_px"] < args.min_area_b:
            dropped_b.append(i)
            continue
        if f["aspect"] < args.frag_ar or f["long_um"] < args.fiber_min_um:
            # 通道 B 只负责长条目标，圆的一律交给 A；
            # 但像素必须从 B 掩膜里挖掉，否则掩膜上会出现“没框的白点”（2026-12-01 实测踩到）
            dropped_b.append(i)
            continue
        if not args.keep_long and f["aspect"] > args.line_ar and f["long_um"] > args.line_um:
            drop_long += 1
            dropped_b.append(i)
            continue
        bx = int(round(float(stats_b[i, cv2.CC_STAT_LEFT])))
        by = int(round(float(stats_b[i, cv2.CC_STAT_TOP])))
        bw = int(round(float(stats_b[i, cv2.CC_STAT_WIDTH])))
        bh = int(round(float(stats_b[i, cv2.CC_STAT_HEIGHT])))
        cx, cy = cent_b[i]
        if inner_rect and not _inside_rect(bx, by, bw, bh, inner_rect):
            drop_edge += 1
            dropped_b.append(i)
            continue
        # 与 A 的目标重叠过半就认为同一个东西，跳过（A 已经收到，B 的副本要挖掉）
        if any(_iou_rect(bx, by, bw, bh, it["x_px"], it["y_px"], it["w_px"], it["h_px"]) > 0.5
               for it in items):
            dropped_b.append(i)
            continue
        f.update({"x_px": bx, "y_px": by, "src": "B"})
        _finish_item(f, args, ppmm, board_rect, cx, cy)
        items.append(f)
        added_b += 1

    # 被删的目标同步从掩膜里挖掉，否则掩膜和盒子对不上
    # （用 np.take 查表 + np.where 重写，避开 ndarray 布尔下标的重载告警）
    if dropped_a:
        m_a = np.zeros(n_a, dtype=np.uint8)
        m_a[dropped_a] = 1
        m_a[0] = 0
        lab_a_arr = np.asarray(lab_a, dtype=np.int32)
        mask_a = np.where(m_a[lab_a_arr] > 0, np.uint8(0), mask_a).astype(np.uint8)
    if dropped_b:
        m_b = np.zeros(n_b, dtype=np.uint8)
        m_b[dropped_b] = 1
        m_b[0] = 0
        lab_b_arr = np.asarray(lab_b, dtype=np.int32)
        mask_b = np.where(m_b[lab_b_arr] > 0, np.uint8(0), mask_b).astype(np.uint8)

    items.sort(key=lambda d: (-d["area_px"], d["y_px"], d["x_px"]))
    for k, it in enumerate(items, 1):
        it["id"] = k
    # 类别序号：00_01,00_02… 01_01… （类内从上到下、从左到右）
    _assign_codes(items)
    print("[i] 目标 {} 个（通道B 补入 {}；删除：面积过小 {}，四边 {}，小点状 {}，长线 {}）".format(
        len(items), added_b, drop_small, drop_edge, drop_blob, drop_long))

    # ---- 6. 与板端框交叉验证 ----
    boxes = load_board_boxes(args.boxes_csv or os.path.join(
        root, "_中间数据", "particles_板端框与局部面积.csv"))
    attach_box_counts(items, boxes)
    chains, chain_members, longest = cluster_box_chains(boxes)
    # 单独统计「板端判为纤维的那批框」成串情况 —— 这是重复计数最直接的证据
    fiber_boxes = [b for b in boxes if "纤" in (b.get("cls") or "")]
    cf, mf, lf = cluster_box_chains(fiber_boxes)
    merged_items = [it for it in items if it.get("n_boxes", 0) >= 2]
    max_merge = max((it.get("n_boxes", 0) for it in items), default=0)
    print("[i] 板端框 {} 个 → 重建目标 {} 个；其中 {} 个目标各吞并 ≥2 个框，最多一个吞并 {} 个".format(
        len(boxes), len(items), len(merged_items), max_merge))

    # ---- 7. 出图（layout=structured 时分到子目录）----
    d_total = out_dir
    d_cmp = out_dir
    d_tab = out_dir
    d_rep = out_dir
    if args.layout == "structured":
        d_total = os.path.join(out_dir, "02_总图")
        d_cmp = os.path.join(out_dir, "03_局部对比")
        d_tab = os.path.join(out_dir, "04_表格")
        d_rep = os.path.join(out_dir, "05_报告")
    try:
        for d in {d_total, d_cmp, d_tab, d_rep}:
            os.makedirs(d, exist_ok=True)
    except OSError as e:
        print("[x] 建不了输出目录 {}: {}".format(out_dir, e))
        return 2

    plain_path = os.path.join(d_total, "重建_去重总图.png")
    imwrite_u(plain_path, img)

    mark = img.copy()
    mark_id = img.copy()
    for it in items:
        c = CAT_COLORS[it["cat"]]
        p1 = (it["x_px"], it["y_px"])
        p2 = (it["x_px"] + it["w_px"], it["y_px"] + it["h_px"])
        cv2.rectangle(mark, p1, p2, c, 2)
        cv2.rectangle(mark_id, p1, p2, c, 2)
        cv2.putText(mark_id, str(it["id"]), (p1[0], max(14, p1[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
    mark_path = os.path.join(d_total, "重建_合并框.png")
    markid_path = os.path.join(d_total, "重建_合并框_编号.png")
    imwrite_u(mark_path, mark)
    imwrite_u(markid_path, mark_id)

    mask_vis = cv2.cvtColor(cv2.bitwise_or(mask_a, mask_b), cv2.COLOR_GRAY2BGR)
    mask_path = os.path.join(d_total, "重建_掩膜.png")
    imwrite_u(mask_path, mask_vis)

    # ---- 7b. 红框 + 类别序号（用户指定口径：00_01 / 01_01 …）----
    red_path = os.path.join(d_total, "重建_红框编号完整图.png")
    red_img = draw_red_annot(img, items, args.red_thickness, args.red_font_scale)
    imwrite_u(red_path, red_img)
    red_thumb_path = ""
    try:
        th_img = cv2.resize(red_img, (max(1, W // 3), max(1, H // 3)),
                            interpolation=cv2.INTER_AREA)
        red_thumb_path = os.path.join(d_total, "重建_红框编号_缩略图.png")
        imwrite_u(red_thumb_path, th_img)
    except cv2.error as e:
        print("[!] 缩略图生成失败（不影响主图）: {}".format(e))

    # ---- 8. 局部前后对比（优先选「吞并框最多」的目标，即碎片化现场）----
    cmp_paths = []
    before_img = imread_u(mark_before_path)
    if before_img is not None:
        spots = merge_spots(items, args.top_cmp)
        if not spots and boxes:
            c0 = worst_chain_center(boxes)
            if c0:
                spots = [(c0[0], c0[1], 0, 0, "")]
        for rank, (cx, cy, nb, tid, tcat) in enumerate(spots, 1):
            size = (1300, 950)
            pair, origin = crop_pair(before_img, mark, (cx, cy), size)
            p = os.path.join(d_cmp, "对比{:d}_id{}_{}_吞并{}框.jpg".format(
                rank, tid, tcat or "-", nb))
            imwrite_u(p, label_strip(pair, "LEFT = board det boxes (same object split into {} boxes)"
                                           "   |   RIGHT = rebuilt global mask (1 target)".format(nb)))
            cmp_paths.append(p)
            print("[i] 对比{}: id={} {} 吞并 {} 框 中心({:.0f},{:.0f}) 原点({},{})".format(
                rank, tid, tcat, nb, cx, cy, origin[0], origin[1]))
        # 再出一张原图 vs 掩膜，给人看分割质量
        if spots:
            pair2, _ = crop_pair(img, mask_vis, (spots[0][0], spots[0][1]), (1300, 950))
            p2 = os.path.join(d_cmp, "对比0_原图对掩膜.jpg")
            imwrite_u(p2, label_strip(pair2, "LEFT = stitched image   |   RIGHT = global mask"))
            cmp_paths.append(p2)

    # ---- 9. CSV ----
    csv_path = os.path.join(d_tab, "重建_目标表.csv")
    cols = ["id", "code", "cat", "src", "cx_px", "cy_px", "x_px", "y_px", "w_px", "h_px",
            "area_px", "eq_d_um", "long_um", "short_um", "aspect", "fill",
            "cell_row", "cell_col", "on_board", "n_boxes"]
    try:
        fp = open(csv_path, "w", encoding="utf-8-sig", newline="")
    except OSError as e:
        print("[x] 写不了 CSV {}: {}".format(csv_path, e))
        return 2
    with fp:
        wtr = csv.DictWriter(fp, fieldnames=cols, extrasaction="ignore")
        wtr.writeheader()
        for it in items:
            wtr.writerow(it)

    # ---- 10. 报告 ----
    from collections import Counter
    cnt = Counter(it["cat"] for it in items)
    eqs = sorted(it["eq_d_um"] for it in items)

    def pct(vals, p):
        return vals[min(len(vals) - 1, int(len(vals) * p / 100))] if vals else 0.0

    rep = os.path.join(d_rep, "重建报告.txt")
    lines = [
        "总拼接图全局掩膜重建报告（tools/rebuild_masks.py）",
        "=" * 56,
        "批次目录: {}".format(root),
        "输入画布: {}  ({}×{})".format(os.path.basename(canvas_path), W, H),
        "标定: {:.2f} px/mm（1px ≈ {:.2f} µm）{}".format(
            ppmm, 1000.0 / ppmm, source),
        "",
        "一、为什么要重建",
        "  板端逐帧 det 识别，细长目标每帧各出一个框 → 一根纤维被切成 N 个相邻方块；",
        "  框级流程还会把长宽比>3 的连杆状掩膜直接丢弃 → 纤维整根消失。",
        "  本流程在配准后的总图上分割。接缝、相交和粘连处仍需人工复核。",
        "",
        "二、分割参数",
        "  相对亮度 rel = G / blur(G)，抵消接缝亮度差与暗角",
        "  通道A(亮目标): rel>{:.2f} 的连通域中只保留含 rel>{:.2f} 且 G>{:g} 种子的".format(
            args.th_low, args.th_seed, args.g_seed),
        "                 → 边界取低阈值、去噪靠种子，压住假点又不切薄颗粒",
        "  通道B(暗长条): rel>{:.2f} + 闭运算 {}×{}，只收 长径比≥{:g} 且 长≥{:g}µm".format(
            args.th_low, args.close_b, args.close_b, args.frag_ar, args.fiber_min_um),
        "  面积下限: A {} px²   B {} px²   亮种子最小 {} px²".format(
            args.min_area, args.min_area_b, args.seed_min_area),
        "  笔直长线（≥{}px≈{:.1f}mm）{}".format(
            args.straight_len, args.straight_len / ppmm,
            "保留" if args.keep_straight else "已剔除"),
        "  边缘剔除: 板框四边各向内缩 {}px（≈{:.2f}mm）内的目标全删".format(
            args.edge_inset, args.edge_inset / ppmm) if args.edge_inset > 0 else "  边缘剔除: 关闭",
        "  小点状剔除: 长径比<{:g} 且 面积<{} px²（当量直径<{:.0f}µm）{}".format(
            args.drop_blob_aspect, args.drop_blob_area,
            2 * math.sqrt(max(1, args.drop_blob_area) / math.pi) / ppmm * 1000,
            "已启用" if args.drop_blob_area > 0 else "关闭"),
        "  板框条带{} 板外区域{}".format(
            "保留" if args.keep_board_lines else "已剔除",
            "保留" if args.keep_outside else "已清零"),
        "",
        "三、结果",
        "  重建目标: {} 个".format(len(items)),
        "  分类: " + "  ".join("{} {} 个".format(k, v) for k, v in cnt.most_common()),
        "  当量直径: 中位 {:.1f} µm  p10 {:.1f}  p90 {:.1f}  最大 {:.1f}".format(
            median(eqs), pct(eqs, 10), pct(eqs, 90), eqs[-1]) if eqs else "  未检出符合阈值的目标，无直径统计。",
        "  来源: 通道A {} 个  通道B(纤维补入) {} 个".format(
            sum(1 for it in items if it["src"] == "A"), added_b),
        "  本次剔除: 面积过小 {}，四边内缩 {} {}，小点状 {} {}，长线 {}".format(
            drop_small, drop_edge, drop_by_cat["edge"], drop_blob,
            drop_by_cat["blob"], drop_long),
        "",
        "  类别编号图例（标在图上的 00_/01_ 前缀）：",
    ] + ["    {:02d} = {}  （共 {} 个，编号 {:02d}_01 ~ {:02d}_{:02d}）".format(
            code, cat, n, code, code, n)
         for code, cat, n in _code_legend(items)] + [
        "",
        "四、板端框关联（仅供复核）",
        "  板端框总数: {} （框级流程 Voronoi 去重后）".format(len(boxes)),
        "  相邻成串（≥3 框挨在一起）: {} 串，涉及 {} 个框，最长一串 {} 框".format(
            chains, chain_members, longest),
        "  其中板端判为「纤维」的 {} 个框 → {} 串，涉及 {} 框，最长一串 {} 框".format(
            len(fiber_boxes), cf, mf, lf),
        "  重建目标里吞并 ≥2 个板端框的: {} 个，最多一个目标吞并 {} 个框".format(
            len(merged_items), max_merge),
        "  口径对比: 板端纤维 {} 框 → 重建纤维 {} 个目标".format(
            len(fiber_boxes), cnt.get(CAT_FIBER, 0)),
        "  关联仅按框心落入目标外接矩形计算，不能据此确定重复数。" if boxes else "  本轮没有可用的板端框表。",
        "",
        "五、口径",
        "  · 面积在全局掩膜上量（不经过框），eq_d = 2·√(A/π)；",
        "  · 长/短径取连通域外接矩形边长，aspect = 长/短；",
        "  · 纤维：长宽比≥{:g} 且长边≥{:g}µm，或填充率≤{:g} 且长边≥{:g}µm。".format(
            args.fiber_ar, args.fiber_min_um, args.fiber_fill, args.fiber_fill_min_um),
        "  · 两分类中其余均归为颗粒。" if args.classes == 2 else
        "  · 其余按长宽比分类：≥{:g} 为碎片，≥{:g} 为颗粒，否则为球状。".format(args.frag_ar, args.part_ar),
        "  · 重建图用于展示与统计；逐颗粒复核仍请看原帧，别拿拼图当唯一依据。",
        "",
        "六、产物",
    ]
    for p in [plain_path, mark_path, markid_path, mask_path, red_path,
              red_thumb_path, csv_path] + cmp_paths:
        if p:
            try:
                lines.append("  " + os.path.relpath(p, root))
            except ValueError:
                lines.append("  " + os.path.abspath(p))
    try:
        fp = open(rep, "w", encoding="utf-8")
    except OSError as e:
        print("[x] 写不了报告 {}: {}".format(rep, e))
        return 2
    with fp:
        fp.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    return 0


def draw_red_annot(img, items, thickness=3, font_scale=1.5):
    """红线框住每个目标，并在左上角标「类别号_序号」（00_01 / 01_01 …）。

    标签用黑描边 + 红字双层绘制：荧光底图偏暗，单单一层红字在缩图后就看不清了。
    靠近画布顶边时把标签放到框内，避免超出画布被截。
    """
    out = img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    for it in items:
        x, y = it["x_px"], it["y_px"]
        x2, y2 = x + it["w_px"], y + it["h_px"]
        cv2.rectangle(out, (x, y), (x2, y2), (0, 0, 255), thickness)
        txt = str(it.get("code") or "")
        if not txt:
            continue
        (tw, th), _base = cv2.getTextSize(txt, font, font_scale, thickness)
        tx = x
        ty = y - 8
        if ty - th < 2:                      # 顶边放不下 → 挪到框内
            ty = y + th + 10
        if tx + tw > out.shape[1]:           # 右边越界 → 左移
            tx = max(0, out.shape[1] - tw - 2)
        cv2.putText(out, txt, (tx, ty), font, font_scale, (0, 0, 0),
                    thickness + 3, cv2.LINE_AA)
        cv2.putText(out, txt, (tx, ty), font, font_scale, (0, 0, 255),
                    thickness, cv2.LINE_AA)
    return out


def _iou_rect(ax, ay, aw, ah, bx, by, bw, bh):
    x0 = max(ax, bx)
    y0 = max(ay, by)
    x1 = min(ax + aw, bx + bw)
    y1 = min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _inside_rect(bx, by, bw, bh, rect):
    """目标外接矩形是否完全落在 rect 内。"""
    x0, y0, x1, y1 = rect
    return bx >= x0 and by >= y0 and bx + bw <= x1 and by + bh <= y1


def _drop_edge_bands(bands, limit, margin=4):
    """丢掉紧贴画布边缘的条带（重编码假边），全丢时退回原始列表。"""
    kept = [b for b in bands if b[0] > margin and b[1] < limit - 1 - margin]
    return kept if len(kept) >= 2 else bands


def _bump(d, k):
    d[k] = d.get(k, 0) + 1


def _code_legend(items):
    """按 cat_code 汇总成 [(类别号, 类别名, 数量), …]，按类别号升序。

    为什么不在模块顶层写死一张表：二类/四类两种口径下类别号不同，
    写死的话报告里的图例会跟着口径错位。
    """
    d = {}
    for it in items:
        c = int(it.get("cat_code", 0))
        cat = it["cat"]
        if c not in d:
            d[c] = {"cat": cat, "n": 0}
        d[c]["n"] += 1
    return [(c, d[c]["cat"], d[c]["n"]) for c in sorted(d)]


def _assign_codes(items):
    """类别号_序号：00_01 00_02…（第一类）01_01…（第二类）。

    类别顺序固定为 纤维 → 颗粒 → 碎片 → 球状（二类模式下只有前两类），
    所以二类时 00 = 纤维、01 = 颗粒。
    类内排序：先上后下、先左后右，跟人看图找东西的习惯一致。
    """
    by_cat = {}
    for it in items:
        by_cat.setdefault(it["cat"], []).append(it)
    order = [c for c in CAT_ORDER_FOUR if c in by_cat]
    for code, cat in enumerate(order):
        lst = by_cat[cat]
        lst.sort(key=lambda d: (float(d["y_px"]), float(d["x_px"])))
        for n, it in enumerate(lst, 1):
            it["code"] = "{:02d}_{:02d}".format(code, n)
            it["cat_code"] = code


def _finish_item(f, args, ppmm, board_rect, cx, cy):
    """补类别、中心坐标、8×8 小格归属。"""
    f["cat"] = classify(f, args.fiber_ar, args.frag_ar, args.part_ar, args.fiber_min_um,
                        two_class=(args.classes == 2),
                        fiber_fill=args.fiber_fill,
                        fiber_fill_min_um=args.fiber_fill_min_um)
    f["cx_px"] = float(cx)
    f["cy_px"] = float(cy)
    f["n_boxes"] = 0
    f["on_board"] = -1
    if board_rect:
        bx0, by0, bx1, by1 = board_rect
        col = int((cx - bx0) / ((bx1 - bx0) / 8.0)) + 1
        row = int((cy - by0) / ((by1 - by0) / 8.0)) + 1
        f["cell_col"] = col
        f["cell_row"] = row
        f["on_board"] = int(1 <= col <= 8 and 1 <= row <= 8)
    return f


def main() -> int:
    ap = argparse.ArgumentParser(description="总拼接图全局掩膜重建")
    ap.add_argument("--dir", required=True, help="批次目录")
    ap.add_argument("--canvas", default="", help="总拼接去重图路径")
    ap.add_argument("--out-dir", default="", help="输出目录")
    ap.add_argument("--layout", choices=["flat", "structured"], default="flat",
                    help="structured：分 02_总图/03_局部对比/04_表格/05_报告 子目录")
    ap.add_argument("--board-mm", type=float, default=20.0)
    ap.add_argument("--px-per-mm", type=float, help="指定本批次标定，优先于板框估算")
    ap.add_argument("--scan-scale", type=float, help="未检出板框时使用本轮拼接步距估算值")
    ap.add_argument("--th-low", type=float, default=1.22, help="低阈值（通道A/B 共用）")
    ap.add_argument("--th-seed", type=float, default=3.0, help="亮种子阈值（通道A）")
    ap.add_argument("--g-floor", type=float, default=5.0, help="低阈值配套的 G 下限")
    ap.add_argument("--g-seed", type=float, default=30.0, help="亮种子配套的 G 下限")
    ap.add_argument("--min-area", type=int, default=150, help="通道A 最小面积 px²")
    ap.add_argument("--min-area-b", type=int, default=400, help="通道B 最小面积 px²")
    ap.add_argument("--close-b", type=int, default=9, help="通道B 闭运算核（奇数）")
    ap.add_argument("--line-pad", type=int, default=6, help="板框条带挖除扩边")
    ap.add_argument("--band-gap", type=int, default=60, help="亮线条带合并间距 px")
    ap.add_argument("--outside-margin", type=int, default=25, help="板框外保留余量 px")
    ap.add_argument("--line-ar", type=float, default=15.0, help="判为板框线的长径比")
    ap.add_argument("--line-um", type=float, default=2500.0, help="判为板框线的长度下限 µm")
    ap.add_argument("--seed-min-area", type=int, default=30, help="亮种子最小面积 px²")
    ap.add_argument("--top-cmp", type=int, default=4, help="输出几张「吞并最多」局部对比图")
    ap.add_argument("--seam-json", default="",
                    help="逐帧位置.json；给了就按缝位排除接缝带（默认不做）")
    ap.add_argument("--seam-pad", type=int, default=6, help="接缝带半宽 px")
    ap.add_argument("--rel-out", default="",
                    help="导出对比度（相对亮度 rel=G/blur(G)）总图到该路径；不给则不导")
    ap.add_argument("--board-grid-mm", type=float, default=0.0,
                    help="计数板网格线周期 mm（0=不排除）；给了就按格线±pad 清零")
    ap.add_argument("--grid-pad", type=int, default=2, help="网格线排除半宽 px")
    ap.add_argument("--boxes-csv", default="",
                    help="逐帧框表（默认读 _中间数据/particles_板端框与局部面积.csv）")
    # 出图口径（2026-12-01 用户要的：去小点、去四边、红框+类别序号）
    ap.add_argument("--edge-inset", type=float, default=90.0,
                    help="板框四边向内这么多 px 内的目标全部删（0=不删）")
    ap.add_argument("--drop-blob-area", type=int, default=400,
                    help="小于此面积且长径比小的「点状颗粒」删掉（0=不删）")
    ap.add_argument("--drop-blob-aspect", type=float, default=1.8,
                    help="配合 --drop-blob-area：长径比低于此值才算点状")
    ap.add_argument("--red-thickness", type=int, default=3, help="红框线宽")
    ap.add_argument("--red-font-scale", type=float, default=1.5, help="编号字号")
    ap.add_argument("--straight-len", type=int, default=601, help="判为笔直长线的长度 px")
    ap.add_argument("--keep-straight", action="store_true", help="不剔除笔直长线")
    # 板框带内直线精剔 + 分类口径（2026-12-01 用户要求：只分纤维/颗粒两类）
    ap.add_argument("--no-frame-lines", action="store_true",
                    help="不在板框带内精剔长直线（默认要剔，否则内框线会冒充纤维）")
    ap.add_argument("--frame-band", type=int, default=180, help="板框带半宽 px")
    ap.add_argument("--frame-min-len", type=int, default=50, help="带内判线的长度 px")
    ap.add_argument("--classes", type=int, choices=[2, 4], default=2,
                    help="2=只分纤维/颗粒（默认）；4=纤维/碎片/颗粒/球状")
    ap.add_argument("--keep-board-lines", action="store_true", help="不剔除板框条带")
    ap.add_argument("--keep-outside", action="store_true", help="不清零板框外区域")
    ap.add_argument("--keep-long", action="store_true", help="保留超长细线")
    ap.add_argument("--fiber-ar", type=float, default=3.0, help="纤维长径比门槛")
    ap.add_argument("--fiber-min-um", type=float, default=60.0, help="纤维长度门槛 µm")
    ap.add_argument("--fiber-fill", type=float, default=0.25,
                    help="纤维填充率上限（弯曲纤维靠这条检出）")
    ap.add_argument("--fiber-fill-min-um", type=float, default=150.0,
                    help="配合 --fiber-fill：长度下限 µm")
    ap.add_argument("--frag-ar", type=float, default=1.8, help="碎片长径比门槛")
    ap.add_argument("--part-ar", type=float, default=1.2, help="颗粒长径比门槛")
    return run(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
