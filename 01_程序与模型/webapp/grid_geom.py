# -*- coding: utf-8 -*-
"""格子几何的**唯一真源**：像素 ↔ 毫米 ↔ 格号。

为什么单独抽一个模块
------------------
「把 64 张图拼成一张大图」和「某个颗粒属于哪一格、毫米坐标是多少」，
看起来是两件事，其实是同一套坐标的两个用法：

    拼接：  (row, col) → 画布像素 (x0, y0)
    产出物：(row, col) + 格内像素 (u, v) → 全局像素 → 毫米 → 格号

以前这套换算埋在 `stitch_grid.build()` 里面，产出物就只能照着再写一份。
两份一旦有一个数不一致（哪怕差 1 个像素的步长），拼出来的图和统计出来的数
就是互相矛盾的，而且极难查。所以抽到这里，谁要坐标谁来问它。

坐标系约定（**改动前先读这三条**）
-------------------------------
1. 原点 = 第 1 行第 1 列那一格的**中心**，也就是台面坐标 (0.00, 0.00)。
   这与 `scan_session.json` 里 `cells['r01c01']['x_mm']=0.0` 完全一致
   （载物台是走到格中心拍照，见 `stage_controller.py:506`）。
2. X 向右为正（列号增大），Y 向下为正（行号增大）。
   与图象坐标一致（u 向右、v 向下），**不需要翻转符号**。
3. 每格的物理边长是 `pitch_mm`（计数板格距 2.5mm），格心之间相隔 `pitch_mm`。

毫米换算
--------
`mm_per_px` 来自实拍的视野宽度 FOV：

    mm_per_px = fov_mm / tile_w

FOV 没实测时退化成 `pitch_mm / tile_w`（假设「一帧刚好拍一格」，即 FOV=2.5mm）。
这个退化值必须当成**占位**，所有报告里要标出来，等 FOV 标定后重算。

重叠与画布尺寸
--------------
`overlap_x/overlap_y` 是相邻格画面真正重叠的像素。由 FOV 与格距直接决定：

    overlap_x = tile_w × (1 − pitch_mm / fov_mm)

FOV = 2.5mm 且格距 2.5mm → overlap=0（一格一帧，零重叠）；
FOV = 3.5mm → overlap ≈ 366px（与文档里 `--overlap 366` 对得上）。

**末列/末行不裁**（后面没有格子接上去了），所以画布尺寸是：

    canvas_w = (cols − 1) × (tile_w − overlap_x) + tile_w
    canvas_h = (rows − 1) × (tile_h − overlap_y) + tile_h

（老代码用 `(c−1)×tile_w` 做步长、又只填 `tile_w−overlap` 宽 → 每格之间留一条
`overlap` 像素宽的黑缝。这就是「拼接看着不齐」的根因，本模块一并修掉。）
"""
from __future__ import annotations

import json
import math
import os
import sys

# Windows 控制台默认 cp936，单位符号会炸；强制按 UTF-8 输出
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except (AttributeError, OSError):
    pass

DEFAULT_PITCH_MM = 2.5      # 8×8 计数板格距（0918 实物量过）
DEFAULT_ROWS = 8
DEFAULT_COLS = 8


class GridGeom:
    """一套扫描结果的几何：格子怎么摆、像素怎么换毫米、颗粒归谁。"""

    def __init__(self, rows=DEFAULT_ROWS, cols=DEFAULT_COLS,
                 tile_w=1280, tile_h=720, pitch_mm=DEFAULT_PITCH_MM,
                 fov_mm=None, overlap_x=0, overlap_y=0):
        if rows < 1 or cols < 1:
            raise ValueError('rows/cols 必须 ≥ 1，收到 {}×{}'.format(rows, cols))
        if tile_w < 1 or tile_h < 1:
            raise ValueError('tile 尺寸必须 ≥ 1，收到 {}×{}'.format(tile_w, tile_h))
        if pitch_mm <= 0:
            raise ValueError('pitch_mm 必须 > 0，收到 {}'.format(pitch_mm))

        self.rows, self.cols = int(rows), int(cols)
        self.tile_w, self.tile_h = int(tile_w), int(tile_h)
        self.pitch_mm = float(pitch_mm)

        # FOV 实测值（None = 没标定，用占位假设）
        self.fov_mm = float(fov_mm) if fov_mm else None
        self.fov_is_measured = self.fov_mm is not None
        if self.fov_mm is None:
            # 占位假设：一帧宽度正好一格 → mm_per_px = pitch / tile_w
            self.mm_per_px = self.pitch_mm / self.tile_w
        else:
            self.mm_per_px = self.fov_mm / self.tile_w

        # 图像各向同性（方形像素），高度方向用同一个 mm_per_px 反推
        self.fov_h_mm = self.mm_per_px * self.tile_h

        # 重叠像素：调用方显式给了就用给的，否则由 FOV 推
        if overlap_x or overlap_y:
            self.overlap_x = max(0, int(overlap_x))
            self.overlap_y = max(0, int(overlap_y))
        else:
            self.overlap_x, self.overlap_y = self.estimate_overlap()

        # 每格在画布上的实际步长（末列/末行不裁，见模块文档）
        self.step_x = self.tile_w - self.overlap_x
        self.step_y = self.tile_h - self.overlap_y

    # ---------- 由 FOV 推重叠 ----------

    def estimate_overlap(self):
        """按 FOV 与格距算相邻格重叠像素。FOV 小于格距时会有缝隙（返回 0）。"""
        ox = int(round(self.tile_w * (1.0 - self.pitch_mm / self.fov_mm))) \
            if self.fov_is_measured else 0
        oy = int(round(self.tile_h * (1.0 - self.pitch_mm / self.fov_h_mm))) \
            if self.fov_is_measured else 0
        return max(0, ox), max(0, oy)

    # ---------- 画布布局 ----------

    def canvas_size(self):
        """拼接后的整图尺寸 (宽, 高)。"""
        w = (self.cols - 1) * self.step_x + self.tile_w
        h = (self.rows - 1) * self.step_y + self.tile_h
        return w, h

    def cell_origin_px(self, r, c):
        """格 (r,c) 的图块贴到画布上的左上角像素坐标。r/c 从 1 开始。"""
        return (c - 1) * self.step_x, (r - 1) * self.step_y

    def cell_rect_px(self, r, c):
        """格 (r,c) 在画布上占的矩形 (x0, y0, x1, y1)。"""
        x0, y0 = self.cell_origin_px(r, c)
        return x0, y0, x0 + self.tile_w, y0 + self.tile_h

    # ---------- 毫米 ----------

    def cell_center_mm(self, r, c):
        """格中心在样品坐标系里的毫米坐标（第 1 格是原点 0,0）。"""
        return (c - 1) * self.pitch_mm, (r - 1) * self.pitch_mm

    def px_to_mm(self, r, c, u, v):
        """格内像素 (u,v) → 全局样品毫米坐标。

        u/v 是这一格**自己那张原图**里的像素（0..tile_w/0..tile_h），
        不是画布坐标。这样产出物脚本不需要先拼图就能算坐标。
        """
        cx, cy = self.cell_center_mm(r, c)
        x_mm = cx + (float(u) - self.tile_w / 2.0) * self.mm_per_px
        y_mm = cy + (float(v) - self.tile_h / 2.0) * self.mm_per_px
        return x_mm, y_mm

    def canvas_px_to_mm(self, gx, gy):
        """画布像素 → 毫米（看拼接图时用，和 px_to_mm 同一套原点）。"""
        x_mm = (float(gx) - self.tile_w / 2.0) * self.mm_per_px
        y_mm = (float(gy) - self.tile_h / 2.0) * self.mm_per_px
        return x_mm, y_mm

    def mm_to_cell(self, x_mm, y_mm):
        """毫米坐标 → 归属格号 (r, c)。落在板子外面返回 None。

        归属规则（需求文档 §3）：**质心落在哪一格就算哪一格**。
        格子是以格心为中心的、边长 = pitch_mm 的方块，所以用 round 就是
        「离哪个格心最近就归谁」，天然保证一个颗粒只算一次。
        """
        c = int(round(float(x_mm) / self.pitch_mm)) + 1
        r = int(round(float(y_mm) / self.pitch_mm)) + 1
        if 1 <= r <= self.rows and 1 <= c <= self.cols:
            return r, c
        return None

    def cell_half_span_mm(self):
        """格子的半边长（毫米）——判断「越界多远」时用。"""
        return self.pitch_mm / 2.0

    def area_mm2(self, area_px):
        """像素面积 → 平方毫米。"""
        return float(area_px) * self.mm_per_px * self.mm_per_px

    def equivalent_diameter_mm(self, area_px):
        """按面积折成等效圆直径（微塑料报告里最常用的一个数）。"""
        return 2.0 * math.sqrt(max(0.0, self.area_mm2(area_px)) / math.pi)

    # ---------- 覆盖能力自检 ----------

    def coverage(self):
        """回答一个很实用的问题：这套参数能不能把 8×8 板子拍全？

        FOV 小于格距 → 相邻格画面之间有缝 → 有颗粒从来没被拍到过。
        这不是拼图的问题，是**采集**的问题，只能在扫描参数上解决
        （加行数/列数，或减小格距）。
        """
        gap_x = max(0.0, self.pitch_mm - self.fov_mm
                    if self.fov_is_measured else 0.0)
        gap_y = max(0.0, self.pitch_mm - self.fov_h_mm)
        return {
            'fov_mm': self.fov_mm,
            'fov_h_mm': self.fov_h_mm,
            'pitch_mm': self.pitch_mm,
            'gap_mm_x': gap_x,          # >0 = X 方向漏拍条带宽度
            'gap_mm_y': gap_y,          # >0 = Y 方向漏拍条带宽度
            'covers_x': gap_x <= 1e-9,
            'covers_y': gap_y <= 1e-9,
            'mm_per_px': self.mm_per_px,
            'overlap_x': self.overlap_x,
            'overlap_y': self.overlap_y,
        }

    def describe(self):
        """一行人类可读摘要，日志和报告里直接用。"""
        cov = self.coverage()
        tag = '实测' if self.fov_is_measured else '占位未标定'
        s = ('{}×{} 格 / 格距 {:.2f}mm / {:.3f} um每像素 / '
             'FOV {:.2f}mm宽×{:.2f}mm高 [{}]'
             .format(self.rows, self.cols, self.pitch_mm,
                     self.mm_per_px * 1000.0,
                     self.mm_per_px * self.tile_w, self.fov_h_mm, tag))
        if not cov['covers_y']:
            s += '  ⚠ Y 方向每格漏拍 {:.2f}mm'.format(cov['gap_mm_y'])
        if not cov['covers_x']:
            s += '  ⚠ X 方向每格漏拍 {:.2f}mm'.format(cov['gap_mm_x'])
        return s

    # ---------- 构造 ----------

    @classmethod
    def from_session(cls, session_path, fov_mm=None, **kw):
        """从 scan_session.json 建：格数/格距/图尺寸都从真实扫描记录里读。"""
        if not os.path.isfile(session_path):
            return cls(fov_mm=fov_mm, **kw)
        try:
            with open(session_path, encoding='utf-8') as f:
                sj = json.load(f)
        except (OSError, ValueError) as exc:   # 文件读不了 / JSON 坏了
            print('读 {} 失败（{}），用默认几何'.format(session_path, exc))
            return cls(fov_mm=fov_mm, **kw)
        rows = int(sj.get('rows') or kw.pop('rows', DEFAULT_ROWS))
        cols = int(sj.get('cols') or kw.pop('cols', DEFAULT_COLS))
        pitch = float(sj.get('pitch_mm') or kw.pop('pitch_mm', DEFAULT_PITCH_MM))
        # 图尺寸优先从某格记录里的 size 取（[宽, 高]）
        tile_w = kw.pop('tile_w', None)
        tile_h = kw.pop('tile_h', None)
        for v in (sj.get('cells') or {}).values():
            size = v.get('size')
            if size and len(size) == 2:
                tile_w, tile_h = int(size[0]), int(size[1])
                break
        return cls(rows=rows, cols=cols, pitch_mm=pitch,
                   tile_w=tile_w or 1280, tile_h=tile_h or 720,
                   fov_mm=fov_mm, **kw)


def parse_cell_key(key):
    """把 'r03c05' 拆成 (3, 5)，拆不动返回 (None, None)。"""
    if not key or key[:1] != 'r' or 'c' not in key:
        return None, None
    try:
        r_s, c_s = key[1:].split('c', 1)
        return int(r_s), int(c_s)
    except ValueError:
        return None, None


if __name__ == '__main__':
    # 自检：跑 python -m webapp.grid_geom 或 python webapp/grid_geom.py
    print('=== 未标定 FOV（占位假设 FOV=2.5mm）===')
    g = GridGeom(8, 8, 1280, 720, 2.5)
    print(g.describe())
    print('画布:', g.canvas_size(), ' 步长 px:', g.step_x, g.step_y)
    print('r01c01 原点 px:', g.cell_origin_px(1, 1),
          ' r08c08 原点 px:', g.cell_origin_px(8, 8))
    print('r01c01 格心 mm:', g.cell_center_mm(1, 1),
          ' r02c02 格心 mm:', g.cell_center_mm(2, 2))
    print('像素(640,360)@r01c01 → mm:', g.px_to_mm(1, 1, 640, 360))
    print('像素(0,0)@r01c01 → mm:', tuple(round(v, 4) for v in g.px_to_mm(1, 1, 0, 0)))
    print('mm(2.5,2.5) → 格:', g.mm_to_cell(2.5, 2.5))
    print('mm(100,0) → 格:', g.mm_to_cell(100, 0), '(越界应为 None)')

    print('\n=== 实测 FOV=3.5mm ===')
    g2 = GridGeom(8, 8, 1280, 720, 2.5, fov_mm=3.5)
    print(g2.describe())
    print('画布:', g2.canvas_size(), ' 重叠 px:', g2.overlap_x, g2.overlap_y,
          ' 步长 px:', g2.step_x, g2.step_y)
