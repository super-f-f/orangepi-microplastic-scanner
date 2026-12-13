# -*- coding: utf-8 -*-
"""板端识别结果 → 全局拼图 + 颗粒表（PC 端第一版，命令行）。

它解决的是什么：
    板端逐帧识别后，每帧有一份 grid_rNN_cNN.json（框/分数/类别/面积）。
    这些框是**帧内坐标**，必须先拼图、再把框搬到全局坐标，才能：
      1. 出一张「带框的大图」给人看；
      2. 同一颗粒在相邻帧重叠区被两次检出时只算一次；
      3. 把颗粒归到计数板 8×8 的哪一小格，并按 mm 出粒径/面积。

三个关键决定（都有实测依据）：
    拼接：直接复用 tools/stitch_v2.py 的 GridStitcher（SIFT + 全局最小二乘 + Voronoi），
          1127 那三批就是它出的图，残差 RMS 0.58px。
    去重：跟拼图**同一条规则** —— Voronoi 最近帧。拼图里某个像素取自哪一帧，
          那个位置的框就只认那一帧。这样「图里看得见的颗粒」和「表里数的颗粒」一致，
          不会出现图上没框、表里多一个的情况。
    标定：不用钢尺。计数板边长 20mm 就是标尺：在拼图上找板框两条亮线，
          像素跨度 ÷ 20mm = px/mm。找不到亮线时退回步距回归值（st.px_per_mm）。

用法：
    python tools/board_results.py --dir 1127实验/第二组
    python tools/board_results.py --dir <批次> --board-mm 20 --no-mark
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from detect_grid import detect_board_lines, imread_u, imwrite_u  # noqa: E402
from stitch_v2 import GridStitcher  # noqa: E402

DEFAULT_PITCH_MM = 5.0  # 4×4 帧 / 板 8×8 格 → 一帧覆盖 2×2 小格 = 5mm
DEFAULT_BOARD_MM = 20.0  # 计数板边长（8 格 × 2.5mm）
DEFAULT_CELLS = 8  # 板 8×8 小格


# ---------------- 读入 ----------------
def parse_key(path):
    """从 grid_r03_c02.jpg 这种文件名里取 (row, col)。"""
    name = os.path.basename(path)
    try:
        body = name.split(".")[0]
        r = int(body.split("_r")[1].split("_")[0])
        c = int(body.split("_c")[1].split("_")[0])
        return r, c
    except (IndexError, ValueError):
        return None


def load_batch(root):
    """返回 (frames, recs, meta)。frames={(r,c): BGR}，recs={(r,c): json dict}。

    json 与原图可以分开放（如 识别结果/ 和 原图/）：先按 json 同目录找图，
    找不到再到整个批次目录下按同名 stem 找（排除 _mark 图）。
    """
    frames, recs, meta = {}, {}, {}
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
            print("跳过读不了的 json:", jp)
            continue
        stem = os.path.basename(jp)[:-5]
        img_path = os.path.join(os.path.dirname(jp), rec.get("image") or stem + ".jpg")
        if not os.path.isfile(img_path):
            img_path = img_index.get(stem, img_path)
        img = imread_u(img_path)
        if img is None:
            print("跳过缺图的格:", img_path)
            continue
        r = rec.get("row") or key[0]
        c = rec.get("col") or key[1]
        frames[(int(r), int(c))] = img
        recs[(int(r), int(c))] = rec
        meta.setdefault("csc", rec.get("csc"))
        meta.setdefault("mode", rec.get("mode"))
        meta.setdefault("model", rec.get("model"))
        meta.setdefault("conf", rec.get("conf"))
    return frames, recs, meta


# ---------------- 拼接 ----------------
def imread_any(path):
    """带中文路径的读图（cv2.imread 在 Windows 中文路径下会返回 None）。"""
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None


def stitch(
    frames,
    pitch_mm,
    cols,
    rows,
    step_x=0.0,
    step_y=0.0,
    pos=None,
    px_per_mm_hint=0.0,
    canvas_pre=None,
):
    """拼接。canvas_pre 给定 → 直接用现成总图（转正过的）+ pos，不再重拼。

    为什么需要 canvas_pre：stitch_points.py 会在拼完把整幅图转正 1.58°（板子摆歪），
    这时再拿「原始帧 + 转正后的位置」重拼一遍会得到几何不一致的画布，
    框就会整体偏掉。现成总图 + 同一份 pos 才是唯一自洽的组合。
    """
    """拼接。pos 给定 → 直接用逐帧位置（stitch_points 写出的 逐帧位置.json）；
    step_x/step_y > 0 → 均匀步距；两者都没有 → 走 SIFT。

    为什么要 pos：荧光帧 SIFT 不可靠（2026-11-29 实测 18 条边只有 1 条成功），
    步距由颗粒点集投票（第二组）或 SIFT+CLAHE（第三组，板子摆歪 1.58°）测出后，
    直接搬用同一套位置，图里的框才能和表里的数对得上。
    """
    st = GridStitcher(frames, pitch_mm, cols, rows)
    if canvas_pre is not None and pos:
        st.pos = {k: (float(pos[k][0]), float(pos[k][1])) for k in st.keys}
        st.rms = float("nan")
        hint = float(px_per_mm_hint) if px_per_mm_hint > 0 else 1.0
        st.px_per_mm = (hint, hint)
        ch, cw = canvas_pre.shape[:2]
        st.canvas_bounds = (
            min(p[0] for p in st.pos.values()),
            min(p[1] for p in st.pos.values()),
            cw,
            ch,
        )
        return st, canvas_pre
    if pos:
        st.pos = {k: (float(pos[k][0]), float(pos[k][1])) for k in st.keys}
        st.rms = float("nan")
        # px/mm 只能从格点步距推（位置本身不含标定信息）；没给提示时退回 1.0 占位
        hint = float(px_per_mm_hint) if px_per_mm_hint > 0 else 1.0
        st.px_per_mm = (hint, hint)
    elif step_x > 0 and step_y > 0:
        # 位置按「画布列=C+1-原列、画布行=R+1-原行」（与 1127 一致）
        st.pos = {k: ((cols - k[1]) * step_x, (rows - k[0]) * step_y) for k in st.keys}
        st.rms = float("nan")
        st.px_per_mm = (step_x / pitch_mm, step_y / pitch_mm)
    else:
        st.build_edges()
        st.solve()
    try:
        st.solve_gains()
    except Exception as exc:  # noqa: BLE001
        print("帧间增益求解失败（不影响拼图）:", exc)
    canvas = st.compose(mode="voronoi")
    return st, canvas


def frame_offset(st, key):
    """帧左上角在画布上的像素坐标（与 compose/_place 完全同一套换算）。"""
    h, w = st.frames[key].shape[:2]
    x0, y0 = st.canvas_bounds[0], st.canvas_bounds[1]
    return int(round(st.pos[key][0] - x0)), int(round(st.pos[key][1] - y0)), w, h


# ---------------- 去重（与拼图同规则） ----------------
def keep_by_voronoi(st, boxes_global):
    """Voronoi 去重：框中心离哪一帧的帧中心最近，就只认哪一帧的这个框。

    boxes_global: [(key, (x1,y1,x2,y2), score, cls, area)]
    """
    centers = {}
    for k in st.keys:
        px, py, w, h = frame_offset(st, k)
        centers[k] = (px + (w - 1) / 2.0, py + (h - 1) / 2.0)
    out = []
    dropped = 0
    for item in boxes_global:
        key, bb = item[0], item[1]
        cx = (bb[0] + bb[2]) / 2.0
        cy = (bb[1] + bb[3]) / 2.0
        best, best_d = key, float("inf")
        for k, (fx, fy) in centers.items():
            d = (fx - cx) ** 2 + (fy - cy) ** 2
            if d < best_d:
                best, best_d = k, d
        if best == key:
            out.append(item)
        else:
            dropped += 1
    return out, dropped


def dedup_iou(dets, iou_thres=0.5):
    """兜底：全局 NMS（同一颗粒在重叠区两次检出时合并）。"""
    if not dets:
        return dets, 0
    boxes = np.array([d[1] for d in dets], dtype=np.float32)
    scores = np.array([d[2] for d in dets], dtype=np.float32)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        a1 = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        a2 = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.maximum(a1 + a2 - inter, 1e-6)
        order = rest[iou <= iou_thres]
    return [dets[i] for i in sorted(keep)], len(dets) - len(keep)


# ---------------- 标定 ----------------
def board_box(canvas, board_mm):
    """在拼图上找计数板亮框线，返回 (x0, y0, x1, y1, px_per_mm, diag)。"""
    rb, cb, diag = detect_board_lines(canvas)
    if len(cb) < 2 or len(rb) < 2:
        return None, diag
    x0 = (cb[0][0] + cb[0][1]) / 2.0
    x1 = (cb[-1][0] + cb[-1][1]) / 2.0
    y0 = (rb[0][0] + rb[0][1]) / 2.0
    y1 = (rb[-1][0] + rb[-1][1]) / 2.0
    if x1 - x0 < 50 or y1 - y0 < 50:
        return None, diag
    px = (x1 - x0) / board_mm
    py = (y1 - y0) / board_mm
    return (x0, y0, x1, y1, (px + py) / 2.0), diag


def mask_in_box(img, bb, pad=3, min_pixels=12):
    """框内凹部 Otsu 分割，返回 (area_px, mask_uint8, (x0, y0))。

    板端 2026-11-29 起只出框（json 的 areas 留空），面积/粒径统一在这里算：
    框比颗粒大 30~50%，拿框面积当颗粒面积会让粒径虚高一倍。
    与板端以前用的 traditional_segment.segment_in_box 同一套思路（局部阈值 +
    形态学 + 只留最大连通域），区别是**只返回局部掩膜**——一批几百个框逐个返回
    全图尺寸 bool 数组会吃爆内存。
    返回 area=0 表示框内没切出东西（空框 / 只有亮线），调用方按未计处理。
    """
    h, w = img.shape[:2]
    x0 = max(0, int(math.floor(min(bb[0], bb[2]))) - pad)
    y0 = max(0, int(math.floor(min(bb[1], bb[3]))) - pad)
    x1 = min(w, int(math.ceil(max(bb[0], bb[2]))) + pad)
    y1 = min(h, int(math.ceil(max(bb[1], bb[3]))) + pad)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return 0, None, (0, 0)
    # 荧光图用 G 通道（B/R 几乎为 0，用灰度会丢掉大部分对比度）
    crop = img[y0:y1, x0:x1, 1]
    blur = cv2.GaussianBlur(crop, (3, 3), 0)
    _, m = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if float((m > 0).mean()) > 0.6:
        # Otsu 把大半个框都判成前景 → 框内基本是背景/亮线，不是单颗颗粒
        return 0, None, (x0, y0)
    k = max(3, (min(crop.shape[:2]) // 10) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, _cent = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return 0, None, (x0, y0)
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = int(stats[idx, cv2.CC_STAT_AREA])
    if area < min_pixels:
        return 0, None, (x0, y0)
    # 线状剔除：计数板亮线/划痕会被 Otsu 切成长条，它们不是颗粒。
    # 用长宽比判（2026-11-29：荧光样品只有近圆形小颗粒，没有纤维；
    # 长宽比 >3 的都是框线/划痕，票数上也是靠这一个条件把底部一排假框干掉的）。
    bw = int(stats[idx, cv2.CC_STAT_WIDTH])
    bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
    if max(bw, bh) / max(1, min(bw, bh)) > 3.0:
        return 0, None, (x0, y0)
    return area, (lab == idx).astype(np.uint8) * 255, (x0, y0)


# ---------------- 主流程 ----------------
def run(args) -> int:
    root = args.dir
    frames, recs, meta = load_batch(root)
    if not frames:
        print("在 {} 下没找到 grid_r*.json + 同名图".format(root))
        return 2

    rows = max(k[0] for k in frames)
    cols = max(k[1] for k in frames)
    pitch = args.pitch
    sess_path = os.path.join(root, "scan_session.json")
    if pitch is None and os.path.isfile(sess_path):
        try:
            with open(sess_path, encoding="utf-8") as f:
                pitch = float(json.load(f).get("pitch_mm", DEFAULT_PITCH_MM))
        except (OSError, ValueError):
            pitch = DEFAULT_PITCH_MM
    pitch = DEFAULT_PITCH_MM if pitch is None else float(pitch)

    print("载入 {} 帧  {}×{} 网格  步距 {:.2f}mm".format(len(frames), rows, cols, pitch))
    print(
        "板端: mode={} model={} csc={} conf={}".format(
            meta.get("mode"), meta.get("model"), meta.get("csc"), meta.get("conf")
        )
    )

    # 逐帧位置：优先用 stitch_points 导出的同一套坐标系，保证框和表对得上
    pos_cfg = None
    pos_px_mm = 0.0
    pos_path = args.pos_json or os.path.join(root, "04_拼接", "逐帧位置.json")
    if os.path.isfile(pos_path):
        try:
            with open(pos_path, encoding="utf-8") as f:
                raw = json.load(f)
            pos_cfg = {
                tuple(int(x) for x in k[1:].replace("c", " ").split()): tuple(v)
                for k, v in raw.get("pos", {}).items()
            }
            lat = raw.get("lattice") or {}
            pitch_json = float(raw.get("pitch_mm") or pitch or 5.0)
            ux, vy = abs(float(lat.get("ux") or 0.0)), abs(float(lat.get("vy") or 0.0))
            if ux > 0 and vy > 0:
                pos_px_mm = (ux + vy) / 2.0 / pitch_json
            print(
                "逐帧位置: {}（method={}，格点 {:.1f}/{:.1f}px → {:.2f} px/mm）".format(
                    pos_path, raw.get("method"), ux, vy, pos_px_mm
                )
            )
        except (OSError, ValueError, KeyError) as exc:
            print("逐帧位置读失败 {}：{}（改为自动解）".format(pos_path, exc))
            pos_cfg = None

    # 现成总图（stitch_points 出的 04_拼接/总拼接_去重.png）：有就直接用
    canvas_pre = None
    if pos_cfg:
        cands = (
            [args.canvas]
            if args.canvas
            else [
                os.path.join(root, "04_拼接", "总拼接_去重.png"),
                os.path.join(root, "04_拼接", "总图", "总拼接_去重.png"),
            ]
        )
        cp = next((c for c in cands if c and os.path.isfile(c)), "")
        if cp:
            canvas_pre = imread_any(cp)
            if canvas_pre is not None:
                print("用现成总图: {}（{}×{}）".format(cp, *canvas_pre.shape[1::-1]))

    st, canvas = stitch(
        frames, pitch, cols, rows, args.step_x, args.step_y, pos_cfg, pos_px_mm, canvas_pre
    )
    ch, cw = canvas.shape[:2]
    print(
        "画布 {}×{}  配准残差 RMS {}".format(
            cw, ch, "—" if st.rms != st.rms else "{:.2f}px".format(st.rms)
        )
    )

    # --- 标定：板框 20mm 优先 ---
    calib, diag = board_box(canvas, args.board_mm)
    if calib:
        bx0, by0, bx1, by1, px_per_mm = calib
        src = "板框实测（{:.0f}px ÷ {:g}mm）".format(bx1 - bx0, args.board_mm)
    else:
        bx0, by0, bx1, by1 = 0, 0, cw - 1, ch - 1
        px_per_mm = float(sum(st.px_per_mm) / 2.0)
        src = "步距回归（{}）".format(np.round(st.px_per_mm, 2))
    if args.px_per_mm > 0:
        px_per_mm = float(args.px_per_mm)
        src = "人工指定"
    print("标定 {:.2f} px/mm  ← {}".format(px_per_mm, src))

    # --- 框搬到全局坐标 ---
    boxes_global = []
    for key, rec in recs.items():
        if key not in st.frames:
            continue
        ox, oy, _w, _h = frame_offset(st, key)
        areas = rec.get("areas") or []
        names = rec.get("names") or []
        for i, bb in enumerate(rec.get("boxes") or []):
            g = [bb[0] + ox, bb[1] + oy, bb[2] + ox, bb[3] + oy]
            area = (
                int(areas[i])
                if i < len(areas) and areas[i]
                else int((bb[2] - bb[0]) * (bb[3] - bb[1]))
            )
            cls = int((rec.get("clses") or [0] * (i + 1))[i])
            cname = names[cls] if 0 <= cls < len(names) else str(cls)
            boxes_global.append((key, g, float((rec.get("scores") or [0])[i]), cname, area))
    n_raw = len(boxes_global)

    if args.dedup == "voronoi":
        dets, n_drop = keep_by_voronoi(st, boxes_global)
        dedup_msg = "Voronoi 最近帧（与拼图同规则）"
    elif args.dedup == "iou":
        dets, n_drop = dedup_iou(boxes_global, args.iou)
        dedup_msg = "全局 NMS(在重叠区合并)"
    else:
        dets, n_drop = boxes_global, 0
        dedup_msg = "不去重"
    print("框：原始 {} → 去重后 {}（丢弃 {}，{}）".format(n_raw, len(dets), n_drop, dedup_msg))

    # --- 框内掩膜（面积/粒径的唯一来源，用户 2026-11-29 定：分割放到 PC 做）---
    mask_areas, mask_items = [], []
    for _k, bb, _sc, _cn, _a in dets:
        m_area, m_mask, m_off = mask_in_box(canvas, bb)
        mask_areas.append(m_area)
        mask_items.append((m_mask, m_off))
    n_mask = sum(1 for a in mask_areas if a > 0)
    print("框内掩膜：切出 {} 个，空框（无线状/无颗粒）{} 个".format(n_mask, len(dets) - n_mask))

    # --- 归属 8×8 小格 + mm ---
    nc = args.cells
    cell_w = (bx1 - bx0) / float(nc)
    cell_h = (by1 - by0) / float(nc)
    out_rows = []
    for i, (key, bb, score, cname, area) in enumerate(dets):
        cx = (bb[0] + bb[2]) / 2.0
        cy = (bb[1] + bb[3]) / 2.0
        x_mm = (cx - bx0) / px_per_mm
        y_mm = (cy - by0) / px_per_mm
        cr = int((cy - by0) / cell_h) + 1
        cc = int((cx - bx0) / cell_w) + 1
        inside = 1 <= cr <= nc and 1 <= cc <= nc
        cr = min(nc, max(1, cr))
        cc = min(nc, max(1, cc))
        m_area = int(mask_areas[i]) if i < len(mask_areas) else 0
        box_area = int((bb[2] - bb[0]) * (bb[3] - bb[1]))
        area = m_area  # 面积只认掩膜；0 = 框内没切出颗粒
        eq_d_um = 2.0 * math.sqrt(area / math.pi) / px_per_mm * 1000.0 if area > 0 else 0.0
        # suspect：0=正常  1=尺寸超限（成片荧光）  2=掩膜为空（框住了亮线/背景）
        if area <= 0:
            suspect = 2
        elif eq_d_um > args.max_um or area > 0.002 * cw * ch:
            suspect = 1
        else:
            suspect = 0
        out_rows.append(
            {
                "id": i + 1,
                "cls": cname,
                "score": round(score, 3),
                "cx_px": int(round(cx)),
                "cy_px": int(round(cy)),
                "x_mm": round(x_mm, 3),
                "y_mm": round(y_mm, 3),
                "cell_row": cr,
                "cell_col": cc,
                "on_board": int(inside),
                "x1": int(round(bb[0])),
                "y1": int(round(bb[1])),
                "x2": int(round(bb[2])),
                "y2": int(round(bb[3])),
                "area_px": area,
                "box_area_px": box_area,
                "eq_d_um": round(eq_d_um, 1),
                "suspect": suspect,
                "src_row": key[0],
                "src_col": key[1],
            }
        )

    out_dir = args.out_dir or os.path.join(root, "板端结果")
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        print("输出目录建不了 {}：{}".format(out_dir, exc))
        return 3

    csv_path = os.path.join(out_dir, "particles.csv")
    if out_rows:
        try:
            with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
                w.writeheader()
                w.writerows(out_rows)
            print("已写", csv_path)
        except OSError as exc:
            print("CSV 写失败 {}：{}".format(csv_path, exc))

    # --- 每格计数 ---
    counts = {}
    for r in out_rows:
        if r["on_board"]:
            counts[(r["cell_row"], r["cell_col"])] = (
                counts.get((r["cell_row"], r["cell_col"]), 0) + 1
            )
    empty = [(r, c) for r in range(1, nc + 1) for c in range(1, nc + 1) if (r, c) not in counts]

    # --- 带框大图 ---
    mark_path = ""
    if not args.no_mark:
        mark = canvas.copy()
        for i, r in enumerate(out_rows):
            if r["suspect"] == 2:
                color = (90, 90, 90)  # 空框（无线状/无颗粒）：灰
            elif r["suspect"] == 1:
                color = (0, 140, 255)  # 尺寸可疑（成片荧光）：橙
            else:
                color = (0, 255, 0)  # 正常：绿
            cv2.rectangle(mark, (r["x1"], r["y1"]), (r["x2"], r["y2"]), color, 2)
            # 掩膜轮廓（黄）：颗粒真实形状；框只是模型给的定位
            m_mask, m_off = mask_items[i] if i < len(mask_items) else (None, (0, 0))
            if m_mask is not None:
                cnts, _hier = cv2.findContours(m_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                shifted = [c + np.array([[m_off[0], m_off[1]]], dtype=c.dtype) for c in cnts]
                cv2.drawContours(mark, shifted, -1, (0, 215, 255), 2)
        if calib:
            for i in range(nc + 1):
                x = int(round(bx0 + i * cell_w))
                y = int(round(by0 + i * cell_h))
                cv2.line(mark, (x, int(by0)), (x, int(by1)), (60, 60, 60), 1)
                cv2.line(mark, (int(bx0), y), (int(bx1), y), (60, 60, 60), 1)
        mark_path = os.path.join(out_dir, "panorama_particles.jpg")
        imwrite_u(mark_path, mark)
        pano_path = os.path.join(out_dir, "panorama.jpg")
        imwrite_u(pano_path, canvas)
        print("已写", mark_path)

    # --- 报告 ---
    lines = [
        "板端识别结果汇总（tools/board_results.py）",
        "=" * 44,
        "批次目录: {}".format(root),
        "帧数: {}  网格: {} 行 × {} 列  步距: {:.2f} mm".format(len(frames), rows, cols, pitch),
        "板端: mode={} model={} csc={} conf={}".format(
            meta.get("mode"), meta.get("model"), meta.get("csc"), meta.get("conf")
        ),
        "画布: {}×{}  配准残差 RMS: {}".format(
            cw, ch, "—" if st.rms != st.rms else "{:.2f}px".format(st.rms)
        ),
        "标定: {:.2f} px/mm ← {}".format(px_per_mm, src),
        "去重: {}  原始 {} → {}".format(dedup_msg, n_raw, len(dets)),
        "颗粒: {}（落在板内 {}，尺寸可疑 {}，掩膜为空 {}）".format(
            len(out_rows),
            sum(r["on_board"] for r in out_rows),
            sum(1 for r in out_rows if r["suspect"] == 1),
            sum(1 for r in out_rows if r["suspect"] == 2),
        ),
        "空格: {}/{}".format(len(empty), nc * nc),
        "",
        "口径提醒：",
        "  · 面积来自 **PC 端框内局部 Otsu 掩膜**（板端 2026-11-29 起只出框，areas 留空）。",
        "  · 掩膜为空（suspect=2）的框多是框住了计数板亮线或背景，请当噪声处理。",
        "  · eq_d_um = 2·√(面积/π) 当量直径，单位微米；掩膜为空的记为 0。",
        "  · suspect=1：当量直径 > {:g}μm 或面积 > 画布 0.2%，多是成片荧光被当成一颗。".format(
            args.max_um
        ),
        "     不要直接当颗粒数用；真颗粒应在 10~1000μm 量级。",
        "  · 板内判定用的是板框（边框线），板外检出被标 on_board=0，仍保留在 CSV 里。",
    ]
    rep_path = os.path.join(out_dir, "board_results_report.txt")
    try:
        with open(rep_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    except OSError as exc:
        print("报告写失败 {}：{}".format(rep_path, exc))
    print("\n".join(lines))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="板端识别结果 → 拼图 + 颗粒表")
    ap.add_argument("--dir", required=True, help="批次目录（含 grid_rNN_cNN.jpg + 同名 .json）")
    ap.add_argument("--pitch", type=float, default=None, help="步距 mm，默认读 scan_session.json")
    ap.add_argument(
        "--board-mm", type=float, default=DEFAULT_BOARD_MM, help="计数板边长 mm（默认 20）"
    )
    ap.add_argument("--cells", type=int, default=DEFAULT_CELLS, help="计数板每边小格数（默认 8）")
    ap.add_argument("--px-per-mm", type=float, default=0.0, help="人工指定标定，覆盖自动计算")
    ap.add_argument("--dedup", default="voronoi", choices=["voronoi", "iou", "none"])
    ap.add_argument(
        "--step-x",
        type=float,
        default=0.0,
        help="列步距 px（>0 时不用 SIFT，直接按点集步距摆；荧光图必用）",
    )
    ap.add_argument("--step-y", type=float, default=0.0, help="行步距 px")
    ap.add_argument(
        "--canvas",
        default="",
        help="现成总图（默认 <批次>/04_拼接/总拼接_去重.png；有 pos-json 时自动用）",
    )
    ap.add_argument(
        "--pos-json",
        default="",
        help="逐帧位置（stitch_points.py 写的 04_拼接/逐帧位置.json；默认自动找）",
    )
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument(
        "--max-um", type=float, default=1000.0, help="粒径合理性上限（μm），超过标 suspect"
    )
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--no-mark", action="store_true")
    return run(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
