# -*- coding: utf-8 -*-
"""把拼接图切成 N×N 块，输出可直接导入 MicroplasticDetector 的图。

为什么必须切：软件把输入缩到 640，拼接图 3132 宽被压 4.9 倍，
100μm 颗粒只剩 2.5 像素，模型看不见（实测整图检出 2 个，切 4×4 后 52 个）。
切块后每块 783 宽，几乎不缩放，颗粒保留 10 像素。

两个硬性要求：
1) 存 PNG，不存 JPEG —— 实测同一块存 JPEG(质量95)，检出从 6 个掉到 2 个，
   低对比度的小颗粒会被 JPEG 压没。
2) 块之间**不留重叠** —— 软件是逐张独立计数，重叠区会重复算一遍。

用法：
    python tools/slice_grid.py --img "1127实验/第三组/拼接/panorama_v2.jpg"
    python tools/slice_grid.py --groups            # 1127 三组一次全做
    python tools/slice_grid.py --img ... --grid 8  # 切 8×8（64 张）

输出：<拼接图所在目录>/切块NxN/r01c01.png ... r04c04.png + 切块说明.txt
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 1127 三组的拼接图（第一组是旧目录结构，图在组根目录）
GROUPS = [
    ("第一组", os.path.join('C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-27_扫描与拼接', "第一组", "panorama_v2.jpg")),
    ("第二组", os.path.join('C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-27_扫描与拼接', "第二组", "拼接", "panorama_v2.jpg")),
    ("第三组", os.path.join('C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-27_扫描与拼接', "第三组", "拼接", "panorama_v2.jpg")),
]


def imread_u(path: str):
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def imwrite_png(path: str, img) -> bool:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return False
    try:
        buf.tofile(path)
        return True
    except OSError:
        return False


def slice_image(img, grid: int, out_dir: str, quality_note: list) -> list[str]:
    """切 grid×grid 块，存 PNG，返回写出的文件名列表。"""
    h, w = img.shape[:2]
    bw = int(np.ceil(w / grid))
    bh = int(np.ceil(h / grid))
    written = []
    for r in range(grid):
        for c in range(grid):
            x0, y0 = c * bw, r * bh
            x1, y1 = min(w, x0 + bw), min(h, y0 + bh)
            block = np.ascontiguousarray(img[y0:y1, x0:x1])
            if block.size == 0:
                continue
            name = "r{:02d}c{:02d}.png".format(r + 1, c + 1)
            dst = os.path.join(out_dir, name)
            if imwrite_png(dst, block):
                written.append(name)
                quality_note.append(
                    "  {}  在图上的位置 x={}~{} y={}~{}\t{}×{}".format(
                        name, x0, x1, y0, y1, block.shape[1], block.shape[0]
                    )
                )
    return written


def do_one(img_path: str, grid: int, out_root: str | None) -> int:
    full = img_path if os.path.isabs(img_path) else os.path.join(BASE, img_path)
    if not os.path.isfile(full):
        print("找不到拼接图：", full)
        return 1
    img = imread_u(full)
    if img is None:
        print("读不了这张图：", full)
        return 1
    h, w = img.shape[:2]

    out_dir = out_root or os.path.join(os.path.dirname(full), "切块{}x{}".format(grid, grid))
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        print("建目录失败：{}（{}）".format(out_dir, exc))
        return 1

    print("拼接图 {}  {}×{}".format(os.path.basename(full), w, h))
    note: list[str] = []
    names = slice_image(img, grid, out_dir, note)
    print("  切 {}×{} → {} 张，落在 {}".format(grid, grid, len(names), out_dir))

    txt = (
        [
            "切块说明",
            "=" * 50,
            "源图: {}".format(os.path.basename(full)),
            "源图尺寸: {}×{}".format(w, h),
            "切块: {}×{}，共 {} 张，每块约 {}×{}".format(
                grid, grid, len(names), int(np.ceil(w / grid)), int(np.ceil(h / grid))
            ),
            "",
            "为什么存 PNG：同一块存 JPEG(质量95) 后，低对比度颗粒会被压没，"
            "实测检出从 6 个掉到 2 个。",
            "为什么不重叠：软件逐张独立计数，重叠区会重复算。",
            "",
            "各块在图上的位置（行 r01 在最上方，列 c01 在最左侧）：",
        ]
        + note
        + [
            "",
            "导入方法：软件里逐张导入，光源选「荧光」，点「识别」。",
            "软件不支持一次多选，这是它自身的限制。",
        ]
    )
    try:
        with open(os.path.join(out_dir, "切块说明.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(txt) + "\n")
    except OSError as exc:
        print("  写说明失败：", exc)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="把拼接图切成 N×N 块（PNG），喂给 MicroplasticDetector"
    )
    ap.add_argument("--img", default=None, help="拼接图路径；不给则配合 --groups 用")
    ap.add_argument("--grid", type=int, default=4, help="切 N×N，默认 4")
    ap.add_argument("--out-dir", default=None, help="输出目录，默认 <图所在目录>/切块NxN")
    ap.add_argument("--groups", action="store_true", help="1127 三组一次全做")
    args = ap.parse_args()

    if args.groups:
        rc = 0
        for name, rel in GROUPS:
            print("\n=== {} ===".format(name))
            rc |= do_one(rel, args.grid, None)
        return rc
    if not args.img:
        ap.print_help()
        return 2
    return do_one(args.img, args.grid, args.out_dir)


if __name__ == "__main__":
    sys.exit(main())
