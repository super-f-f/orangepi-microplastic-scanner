# -*- coding: utf-8 -*-
"""板端结果导入：读 grid_rNN_cNN.json + 原图 → 拼图 + 全局框 + 归格。

为什么单独一个模块：
    板端（香橙派 NPU）逐帧识别后，每帧落一份 json（框/分数/类别/面积）。
    这些框是**帧内坐标**，PC 端要拼成一张大图、把框搬到全局坐标，
    才能出「带框的大图 + 每格颗粒数 + 粒径」。界面只负责显示，算法都在这里。

与 tools/board_results.py 的区别：
    tools 版用 SIFT 配准（精度更高，用于离线核对/写报告）；
    这里用**坐标摆**（步距已知），不依赖 SIFT，也不需要板框检测在图上找线——
    装到别的电脑上也能跑，速度快、结果可复现。

坐标约定（与 1127 那批已认可的拼图一致）：
    画布左上角对应 r=rows、c=cols 那一帧（即 r04c04），
    行号向下减、列号向左减。这样拼出来的图和之前 panorama_v2 方向一致。

用法：
    from mp.board_import import import_board
    result = import_board(r"D:\\批次目录", pitch_mm=5.0, px_per_mm=124.3)
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np

from .board import BoardConfig
from .detect import Detection
from .io import imread

DEFAULT_PITCH_MM = 5.0  # 一帧覆盖 2×2 小格 = 5mm（板 8×8，格距 2.5mm）
DEFAULT_PX_PER_MM = 124.3  # 20mm 板边 ÷ 2486px 实测（与 1127 标定 123.3 差 0.8%）


def _parse_key(path: str):
    body = os.path.basename(path).split(".")[0]
    try:
        r = int(body.split("_r")[1].split("_")[0])
        c = int(body.split("_c")[1].split("_")[0])
        return r, c
    except (IndexError, ValueError):
        return None


def load_batch(root: str):
    """读一个批次目录，返回 (recs, images, warnings)。

    recs   {(r, c): json dict}
    images {(r, c): BGR ndarray}
    """
    recs: dict = {}
    images: dict = {}
    warns: list[str] = []
    pattern = os.path.join(root, "**", "grid_r*.json")
    for jp in sorted(glob.glob(pattern, recursive=True)):
        key = _parse_key(jp)
        if key is None:
            continue
        try:
            with open(jp, encoding="utf-8") as f:
                rec = json.load(f)
        except (OSError, ValueError) as exc:
            warns.append("读不了 {}：{}".format(os.path.basename(jp), exc))
            continue
        name = rec.get("image") or os.path.basename(jp)[:-5] + ".jpg"
        img = imread(os.path.join(os.path.dirname(jp), name))
        if img is None:
            warns.append("缺图：{}".format(name))
            continue
        r = int(rec.get("row") or key[0])
        c = int(rec.get("col") or key[1])
        recs[(r, c)] = rec
        images[(r, c)] = img
    return recs, images, warns


def stitch_by_grid(images: dict, pitch_mm: float, px_per_mm: float, rows: int, cols: int):
    """按已知步距把帧摆到画布上（不做图像配准）。返回 (canvas, offsets)。"""
    h, w = next(iter(images.values())).shape[:2]
    step = int(round(pitch_mm * px_per_mm))
    cw = (cols - 1) * step + w
    ch = (rows - 1) * step + h
    canvas = np.zeros((ch, cw, 3), np.uint8)
    offsets: dict = {}
    for (r, c), img in images.items():
        x = (cols - c) * step
        y = (rows - r) * step
        x = max(0, min(int(x), cw - w))
        y = max(0, min(int(y), ch - h))
        canvas[y : y + h, x : x + w] = img
        offsets[(r, c)] = (x, y)
    return canvas, offsets, step


def _voronoi_keep(offsets: dict, frame_shape, dets: list[Detection]) -> tuple[list[Detection], int]:
    """只保留「该位置离它最近的帧」检出的框 —— 与 Voronoi 拼图同一条规则。

    重叠区同一颗粒会被相邻两帧各检一次，不这么处理就会重复计数。
    frame_shape 必须是**单帧**尺寸；拿画布尺寸会算错帧中心（所有框都会被误判）。
    """
    h, w = frame_shape[:2]
    centers = {k: (x + w / 2.0, y + h / 2.0) for k, (x, y) in offsets.items()}
    keep, drop = [], 0
    for d in dets:
        src = d.extra.get("key")
        best, best_d = src, float("inf")
        for k, (fx, fy) in centers.items():
            dd = (fx - d.cx) ** 2 + (fy - d.cy) ** 2
            if dd < best_d:
                best, best_d = k, dd
        if best == src:
            keep.append(d)
        else:
            drop += 1
    return keep, drop


def import_board(
    root: str,
    pitch_mm: float = DEFAULT_PITCH_MM,
    px_per_mm: float = DEFAULT_PX_PER_MM,
    rows: int = 8,
    cols: int = 8,
    max_um: float = 1000.0,
) -> dict:
    """返回与界面 result 同结构：{images, dets, board, elapsed, log}。"""
    recs, images, warns = load_batch(root)
    if not images:
        raise FileNotFoundError("{} 下没有 grid_r*.json + 同名图".format(root))

    scan_rows = max(k[0] for k in images)
    scan_cols = max(k[1] for k in images)
    canvas, offsets, step = stitch_by_grid(images, pitch_mm, px_per_mm, scan_rows, scan_cols)

    cfg = BoardConfig(rows=rows, cols=cols, cells_per_frame=max(1, rows // max(1, scan_rows)))

    raw: list[Detection] = []
    for (r, c), rec in recs.items():
        if (r, c) not in offsets:
            continue
        ox, oy = offsets[(r, c)]
        areas = rec.get("areas") or []
        names = rec.get("names") or []
        boxes = rec.get("boxes") or []
        scores = rec.get("scores") or []
        clses = rec.get("clses") or []
        for i, bb in enumerate(boxes):
            area = (
                float(areas[i])
                if i < len(areas) and areas[i]
                else float((bb[2] - bb[0]) * (bb[3] - bb[1]))
            )
            cls = int(clses[i]) if i < len(clses) else 0
            name = names[cls] if 0 <= cls < len(names) else str(cls)
            d = Detection(
                block="r{:02d}c{:02d}".format(r, c),
                x1=bb[0] + ox,
                y1=bb[1] + oy,
                x2=bb[2] + ox,
                y2=bb[3] + oy,
                conf=float(scores[i]) if i < len(scores) else 0.0,
                cls=cls,
                name=name,
                area_px=area,
                source="board",
                extra={"key": (r, c), "src": "r{:02d}c{:02d}".format(r, c)},
            )
            raw.append(d)

    dets, dropped = _voronoi_keep(offsets, next(iter(images.values())).shape[:2], raw)

    ch, cw = canvas.shape[:2]
    for i, d in enumerate(dets):
        cr, cc = cfg.point_to_cell(d.cx, d.cy, cw, ch)
        um = d.eq_d / px_per_mm * 1000.0 if px_per_mm > 0 else 0.0
        d.extra.update(
            {
                "cell_row": cr,
                "cell_col": cc,
                "um": round(um, 1),
                "suspect": int(um > max_um or d.area_px > 0.002 * cw * ch),
                "id": i + 1,
            }
        )

    log = [
        "批次 {}：{} 帧，{}×{} 扫描网格".format(
            os.path.basename(root.rstrip("\\/")), len(images), scan_rows, scan_cols
        ),
        "画布 {}×{}，步距 {}px（{:.1f}mm × {:.1f}px/mm）".format(cw, ch, step, pitch_mm, px_per_mm),
        "框：原始 {} → 去重后 {}（丢弃 {}，最近帧规则）".format(len(raw), len(dets), dropped),
    ]
    log.extend(warns)

    return {
        "images": {"panorama（板端拼接）": canvas},
        "dets": dets,
        "board": cfg,
        "elapsed": 0,
        "log": log,
        "px_per_mm": px_per_mm,
    }
