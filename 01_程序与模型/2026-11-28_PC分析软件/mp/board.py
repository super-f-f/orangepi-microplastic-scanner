# -*- coding: utf-8 -*-
"""计数板配置与颗粒归属。

为什么单独抽出来：
    旧软件的「信息提取」只给总数，颗粒落在哪一小格没人说得清。
    知道计数板是几行几列、每帧拍几个格之后，就能：
      1. 把每个颗粒归到具体小格（第几行第几列）
      2. 出「每格颗粒数」表，看出分布是否均匀
      3. 反推扫描网格（板 8×8、每帧 2×2 -> 需扫 4×4 帧）
      4. 做覆盖率自检（哪些格没拍到）

坐标约定：
    图像左上角 = 计数板左上角（第 1 行第 1 列）。
    行号向下增，列号向右增。
    板子若没铺满整图，用 inset_px 把边缘余量排除。
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class BoardConfig:
    """计数板与扫描配置。"""

    rows: int = 8          # 计数板行数（小格）
    cols: int = 8          # 计数板列数（小格）
    cells_per_frame: int = 2   # 每帧覆盖几×几小格（镜头视场决定）
    inset_px: int = 0      # 板子在图中四周内缩的像素（0 = 整图就是整板）

    def __post_init__(self) -> None:
        if self.rows < 1 or self.cols < 1:
            raise ValueError("计数板行列必须 >= 1")
        if self.cells_per_frame < 1:
            raise ValueError("每帧覆盖格数必须 >= 1")

    # ---------- 扫描网格推算 ----------
    @property
    def scan_rows(self) -> int:
        """覆盖整板需要的扫描行数。板 8 行、每帧 2 行 -> 4 行扫描。"""
        return int(math.ceil(self.rows / self.cells_per_frame))

    @property
    def scan_cols(self) -> int:
        return int(math.ceil(self.cols / self.cells_per_frame))

    @property
    def scan_grid(self) -> tuple[int, int]:
        return self.scan_rows, self.scan_cols

    # ---------- 几何 ----------
    def cell_size(self, img_w: int, img_h: int) -> tuple[float, float]:
        """一个小格在图上占多少像素。"""
        w = max(1, img_w - 2 * self.inset_px)
        h = max(1, img_h - 2 * self.inset_px)
        return w / float(self.cols), h / float(self.rows)

    def point_to_cell(self, x: float, y: float, img_w: int, img_h: int) -> tuple[int, int]:
        """像素坐标 -> 小格 (行, 列)，从 1 开始；超出范围夹到边界。"""
        cw, ch = self.cell_size(img_w, img_h)
        cx = (x - self.inset_px) / cw
        cy = (y - self.inset_px) / ch
        col = min(self.cols, max(1, int(cx) + 1))
        row = min(self.rows, max(1, int(cy) + 1))
        return row, col

    def cell_box(self, row: int, col: int, img_w: int, img_h: int) -> tuple[int, int, int, int]:
        """小格的像素范围 (x0, y0, x1, y1)，用于画网格线。"""
        cw, ch = self.cell_size(img_w, img_h)
        x0 = int(self.inset_px + (col - 1) * cw)
        y0 = int(self.inset_px + (row - 1) * ch)
        x1 = int(self.inset_px + col * cw)
        y1 = int(self.inset_px + row * ch)
        return x0, y0, min(x1, img_w), min(y1, img_h)

    def describe(self) -> dict:
        return {
            "board_rows": self.rows,
            "board_cols": self.cols,
            "cells_per_frame": self.cells_per_frame,
            "scan_rows": self.scan_rows,
            "scan_cols": self.scan_cols,
            "inset_px": self.inset_px,
            "total_cells": self.rows * self.cols,
        }


def assign_cells(dets, cfg: BoardConfig, img_w: int, img_h: int) -> dict:
    """给每个检出补上所属小格，返回每格颗粒数。

    dets: 具 cx / cy 属性的对象列表（mp.detect.Detection）
    返回 {"cells": {(row,col): count}, "unplaced": n}
    """
    counts: dict[tuple[int, int], int] = {}
    for d in dets:
        row, col = cfg.point_to_cell(d.cx, d.cy, img_w, img_h)
        counts[(row, col)] = counts.get((row, col), 0) + 1
    return {"cells": counts, "total": len(dets)}


def cell_table(cfg: BoardConfig, counts: dict) -> list[dict]:
    """生成每格一行的表，包含空格（便于看分布是否均匀）。"""
    out = []
    for r in range(1, cfg.rows + 1):
        for c in range(1, cfg.cols + 1):
            n = counts.get((r, c), 0)
            out.append({"cell_row": r, "cell_col": c, "count": n})
    return out


def coverage(dets_per_frame: int, cfg: BoardConfig) -> dict:
    """覆盖率自检：按扫描网格推算应有帧数，与实到帧数对比。"""
    need_r, need_c = cfg.scan_grid
    need = need_r * need_c
    covered_cells = min(cfg.rows * cfg.cols, dets_per_frame * cfg.cells_per_frame ** 2)
    return {
        "need_frames": need,
        "got_frames": dets_per_frame,
        "frames_ok": dets_per_frame >= need,
        "board_cells": cfg.rows * cfg.cols,
        "covered_cells_estimate": covered_cells,
        "coverage_ratio": round(covered_cells / float(cfg.rows * cfg.cols), 3),
    }
