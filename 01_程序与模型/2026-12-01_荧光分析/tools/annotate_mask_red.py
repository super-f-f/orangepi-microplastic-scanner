# -*- coding: utf-8 -*-
"""在掩膜图上画红框 + 汉字类别标签（纤维1 / 碎片2 / 颗粒3 / 球状4 …）。

为什么要单独一个脚本：
    OpenCV 的 putText 不支持中文，写「纤维」会变成一串问号。
    所以这里走 PIL + Windows 中文字体（msyh.ttc / simhei.ttf）绘制文字，
    红框用 PIL 的 rectangle 画（不用再转回 cv2）。

输入：
    02_总图/重建_掩膜.png        二值掩膜（黑底白目标）
    04_表格/重建_目标表.csv      已过滤+编号的目标表（有 cat / code / bbox）

输出：
    02_总图/重建_掩膜_红框汉字编号.png

用法：
    python tools/annotate_mask_red.py --dir "1201-1129-2优化"（批次根目录）
    python tools/annotate_mask_red.py --dir "1129实验/第二组" \
        --mask "1201-1129-2优化/02_总图/重建_掩膜.png" \
        --csv  "1201-1129-2优化/04_表格/重建_目标表.csv" \
        --out  "1201-1129-2优化/02_总图/重建_掩膜_红框汉字编号.png"
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# 中文字体候选（Windows 自带）
FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",    # 微软雅黑
    r"C:\Windows\Fonts\simhei.ttf",  # 黑体
    r"C:\Windows\Fonts\simsun.ttc",  # 宋体
]

RED = (255, 0, 0)


def imread_u(path):
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    import cv2
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def load_targets(csv_path):
    """读目标表。seq 取 code 的后半段（就是该类别内的序号）。"""
    rows = []
    try:
        f = open(csv_path, "r", encoding="utf-8-sig", newline="")
    except OSError as e:
        print("[x] 读不到目标表 {}: {}".format(csv_path, e))
        return rows
    with f:
        for r in csv.DictReader(f):
            code = (r.get("code") or "").strip()
            cat = (r.get("cat") or "").strip()
            if not code or not cat:
                continue
            seq = code.split("_")[-1]
            try:
                seq_i = int(seq)
            except ValueError:
                continue
            rows.append({
                "cat": cat,
                "seq": seq_i,
                "x": int(float(r["x_px"])),
                "y": int(float(r["y_px"])),
                "w": int(float(r["w_px"])),
                "h": int(float(r["h_px"])),
            })
    return rows


def pick_font(size):
    for p in FONT_CANDIDATES:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    print("[!] 找不到中文字体，用默认字体（汉字会显示成方块）")
    return ImageFont.load_default()


def run(args) -> int:
    mask_path = args.mask
    csv_path = args.csv
    out_path = args.out
    if not os.path.isfile(mask_path):
        print("[x] 掩膜图不存在：{}".format(mask_path))
        return 2

    bgr = imread_u(mask_path)
    if bgr is None:
        print("[x] 掩膜图读不出来（中文路径要用 np.fromfile）：{}".format(mask_path))
        return 2
    img = Image.fromarray(bgr[:, :, ::-1])  # BGR → RGB
    W, H = img.size
    print("[i] 掩膜 {}×{}".format(W, H))

    targets = load_targets(csv_path)
    print("[i] 目标 {} 个".format(len(targets)))
    if not targets:
        print("[x] 目标表为空，不画了")
        return 2

    draw = ImageDraw.Draw(img)
    font = pick_font(args.font_size)
    pad = args.label_pad

    for t in targets:
        x0, y0 = t["x"], t["y"]
        x1, y1 = x0 + t["w"], y0 + t["h"]
        draw.rectangle([x0, y0, x1, y1], outline=RED, width=args.thickness)

        text = "{}{}".format(t["cat"], t["seq"])
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = x0
        ty = y0 - th - pad
        if ty < 0:                       # 顶边放不下 → 挪到框内
            ty = y0 + pad
        if tx + tw > W:                  # 右边越界 → 左移
            tx = max(0, W - tw - 2)
        # 黑描边 + 红字：掩膜是黑底白目标，红字压在白色目标上也能读清
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                if dx or dy:
                    draw.text((tx + dx, ty + dy), text, font=font, fill=(0, 0, 0))
        draw.text((tx, ty), text, font=font, fill=RED)

    try:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    except OSError as e:
        print("[x] 建不了输出目录: {}".format(e))
        return 2
    # 不走 PIL 的 save：中文路径在 Windows 上会抛 OSError(22)，
    # 统一改回 np.tofile + cv2.imencode（跟项目里 imwrite_u 一个路子）
    import cv2
    arr = np.asarray(img)[:, :, ::-1]  # RGB → BGR
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        print("[x] PNG 编码失败")
        return 2
    try:
        buf.tofile(out_path)
    except OSError as e:
        print("[x] 写文件失败 {}: {}".format(out_path, e))
        return 2
    print("[i] 已输出 {}".format(out_path))

    # 统计各类别数量，方便核对
    from collections import Counter
    cnt = Counter(t["cat"] for t in targets)
    print("[i] 类别: " + "  ".join("{} {} 个".format(k, v) for k, v in cnt.most_common()))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="掩膜图红框 + 汉字类别标签")
    ap.add_argument("--dir", default="", help="批次根目录（用于推导默认路径）")
    ap.add_argument("--mask", default="", help="掩膜图路径")
    ap.add_argument("--csv", default="", help="目标表 CSV 路径")
    ap.add_argument("--out", default="", help="输出图路径")
    ap.add_argument("--thickness", type=int, default=4, help="红框线宽")
    ap.add_argument("--font-size", type=int, default=46, help="汉字字号")
    ap.add_argument("--label-pad", type=int, default=6, help="标签与框的间距")
    a = ap.parse_args()
    if not a.mask:
        a.mask = os.path.join(a.dir, "02_总图", "重建_掩膜.png")
    if not a.csv:
        a.csv = os.path.join(a.dir, "04_表格", "重建_目标表.csv")
    if not a.out:
        a.out = os.path.join(a.dir, "02_总图", "重建_掩膜_红框汉字编号.png")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())