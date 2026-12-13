# -*- coding: utf-8 -*-
"""颗粒形态学量化 → 微塑料物化信息表（xlsx）。

为什么需要它（2026-11-29 对齐师兄软件的出数口径）：
    板端只给"框"，board_results.py 只给"面积/当量直径"。要交老师的那张
    《微塑料物化信息表》（附表1-1，23 列）要的是**每个颗粒的形态参数**：
    最长轴/最短轴/等效直径/周长/面积/凸包面积/费雷特直径/形态类别/
    长宽比/圆形度/紧凑度/球形度/纤维指数/颜色/HSV/RGB。

    参数公式是从师兄软件导出的表里反解验证过的（G1: A=734.65、P=110.61、
    Deq=30.58、AR=2.286、C=0.755、Comp=0.89、S=0.709、FI=1.411 全部能对上）：
        Deq  = 2·√(A/π)
        C    = 4πA / P²                （圆形度 circularity）
        Comp = A / A_conv              （紧凑度 compactness，凸包比）
        AR   = L / W                   （长宽比）
        S    = Deq / L                 （球形度 sphericity）
        FI   = L / Deq = 1/S           （纤维指数 fiber index）
        Fmax/Fmin = 轮廓点对最大距离 / 最小外接矩形短边

    形态类别（五类，判据写在报告里，与师兄同口径）：
        纤维状 fiber   : AR ≥ 2.2                      （细长，含 FI ≥ 2.2）
        片状   film    : Comp < 0.9 且 C < 0.55 且 L ≥ 60μm （薄片：外轮廓凹、边界不规则、尺寸大）
        球状   sphere  : C ≥ 0.75 且 AR ≤ 1.3 且 Comp ≥ 0.85 （近圆、边界光滑）
        碎屑状 fragment: Deq < 25μm 且 C < 0.6          （极小且不规则）
        颗粒状 granule : 其余                            （成块但不规则）

用法：
    python tools/mp_physical.py --dir "1129实验/第二组"
    python tools/mp_physical.py --dir <批次> --px-per-mm 332.2 --out <xlsx路径>

输出（默认 <批次>/05_结果表/）：
    微塑料物化信息表.xlsx        附表1-1（23 列，一行一个颗粒）
    particles_morph.csv          同一批数据的 CSV（给 mp_report.py 画图用，不重复切掩膜）
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from typing import cast

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from board_results import imread_any, mask_in_box  # noqa: E402

# 表头：与师兄软件导出的《微塑料物化信息表》23 列完全一致
HEADERS = [
    "样品编号",
    "图片批次",
    "图片序号",
    "颗粒序号",
    "全局颗粒ID",
    "位置X",
    "位置Y",
    "最长轴L (μm)",
    "最短轴W (μm)",
    "等效直径Deq (μm)",
    "周长 P(μm)",
    "面积A (μm2)",
    "凸包面积Aconv",
    "费雷特直径[Fmax,Fmin]",
    "形态类别",
    "长宽比AR",
    "圆形度C",
    "紧凑度Comp",
    "球形度S",
    "纤维指数FI",
    "颜色类别",
    "平均HSV",
    "平均RGB",
]

# 形态分类判据（写在报告里，改这里就等于改口径）
CLASS_RULE = {
    "fiber_ar": 2.2,  # AR ≥ 2.2 → 纤维状
    "film_comp": 0.9,  # 片状：Comp < 0.9
    "film_c": 0.55,  #       且 C < 0.55
    "film_l_um": 60.0,  #     且 L ≥ 60μm
    "sphere_c": 0.75,  # 球状：C ≥ 0.75
    "sphere_ar": 1.3,  #       且 AR ≤ 1.3
    "sphere_comp": 0.85,  #    且 Comp ≥ 0.85
    "frag_deq_um": 25.0,  # 碎屑状：Deq < 25μm
    "frag_c": 0.6,  #          且 C < 0.6
}


def classify(ar, c, comp, l_um, deq_um, rule=CLASS_RULE):
    """五类形态归类。顺序即优先级：纤维 > 片状 > 球状 > 碎屑 > 颗粒。"""
    if ar >= rule["fiber_ar"]:
        return "纤维状"
    if comp < rule["film_comp"] and c < rule["film_c"] and l_um >= rule["film_l_um"]:
        return "片状"
    if c >= rule["sphere_c"] and ar <= rule["sphere_ar"] and comp >= rule["sphere_comp"]:
        return "球状"
    if deq_um < rule["frag_deq_um"] and c < rule["frag_c"]:
        return "碎屑状"
    return "颗粒状"


def color_name(bgr):
    """按掩膜内平均色给个中文色名（荧光样品基本是绿色系）。"""
    b, g, r = (float(v) for v in bgr)
    mx, mn = max(b, g, r), min(b, g, r)
    if mx < 45:
        return "暗色"
    if mx - mn < 28:
        return "白色" if mx > 170 else "灰色"
    if g >= r and g >= b:
        return "绿色"
    if r >= g and r >= b:
        return "红色" if r - g > 40 else "橙黄色"
    return "蓝色"


def measure_one(img, bb, px_per_um):
    """框内重切掩膜 → 23 列里除编号以外全部量。返回 dict 或 None。"""
    area_px, mask, off = mask_in_box(img, bb)
    if mask is None or area_px <= 0:
        return None
    cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    a_px = float(cv2.contourArea(cnt))
    if a_px < 4:
        return None
    p_px = float(cv2.arcLength(cnt, True))
    aconv_px = float(cv2.contourArea(cv2.convexHull(cnt)))
    (rcx, rcy), (rw, rh), _ang = cv2.minAreaRect(cnt)
    l_px, w_px = max(rw, rh), min(rw, rh)
    deq_px = 2.0 * math.sqrt(a_px / math.pi)

    # 费雷特最大直径：轮廓点对最大欧氏距离（用外接圆直径近似上界再做精确化）
    pts = cnt.reshape(-1, 2).astype(np.float32)
    hull = cv2.convexHull(pts).reshape(-1, 2)
    fmax = 0.0
    for i in range(len(hull)):
        d = np.linalg.norm(hull - hull[i], axis=1)
        fmax = max(fmax, float(d.max()))
    fmin = float(w_px)

    # 颜色：掩膜内像素平均（img 是 BGR）
    x0, y0 = int(off[0]), int(off[1])
    sub = img[y0 : y0 + mask.shape[0], x0 : x0 + mask.shape[1]]
    sel = mask > 0
    if sub.shape[:2] == mask.shape[:2] and sel.any():
        mean_bgr = sub[sel].mean(axis=0)
    else:
        mean_bgr = np.array([0.0, 0.0, 0.0])
    mean_rgb = mean_bgr[::-1]
    pix = np.array([[mean_bgr]], dtype=np.uint8)
    hsv = cv2.cvtColor(pix, cv2.COLOR_BGR2HSV)[0, 0]

    ar = l_px / max(w_px, 1e-6)
    circ = 4.0 * math.pi * a_px / max(p_px * p_px, 1e-6)
    comp = a_px / max(aconv_px, 1e-6)
    deq_um = deq_px / px_per_um
    l_um = l_px / px_per_um
    sph = deq_px / max(l_px, 1e-6)
    fi = 1.0 / max(sph, 1e-6)

    return {
        "位置X": round(float(bb[0] + rcx), 1),
        "位置Y": round(float(bb[1] + rcy), 1),
        "最长轴L (μm)": round(l_um, 2),
        "最短轴W (μm)": round(w_px / px_per_um, 2),
        "等效直径Deq (μm)": round(deq_um, 2),
        "周长 P(μm)": round(p_px / px_per_um, 2),
        "面积A (μm2)": round(a_px / (px_per_um**2), 2),
        "凸包面积Aconv": round(aconv_px / (px_per_um**2), 2),
        "费雷特直径[Fmax,Fmin]": "[{:.2f}, {:.2f}]".format(fmax / px_per_um, fmin / px_per_um),
        "形态类别": classify(ar, circ, comp, l_um, deq_um),
        "长宽比AR": round(ar, 3),
        "圆形度C": round(circ, 3),
        "紧凑度Comp": round(comp, 3),
        "球形度S": round(sph, 3),
        "纤维指数FI": round(fi, 3),
        "颜色类别": color_name(mean_bgr),
        "平均HSV": "[{}, {}, {}]".format(*[int(v) for v in hsv]),
        "平均RGB": "[{}, {}, {}]".format(*[int(round(v)) for v in mean_rgb]),
        "_deq_um": deq_um,  # 画图用（数值型），不进 xlsx
        "_area_um2": a_px / (px_per_um**2),
    }


def infer_px_per_um(rows, fallback_mm=332.2):
    """从 particles.csv 的 area_px / eq_d_um 反解标定（比记忆里的常数可靠）。"""
    vals = []
    for r in rows:
        try:
            a, d = float(r["area_px"]), float(r["eq_d_um"])
        except (KeyError, ValueError, TypeError):
            continue
        if a > 0 and d > 0:
            vals.append(2.0 * math.sqrt(a / math.pi) / d * 1000.0)
    if not vals:
        return fallback_mm / 1000.0
    return float(np.median(vals)) / 1000.0


def write_xlsx(path, records, meta):
    """照师兄的《微塑料物化信息表》版式写 xlsx（openpyxl）。"""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.worksheet import Worksheet

    wb = Workbook()
    # openpyxl 的类型存根把 create_sheet 标成 WriteOnlyWorksheet，实际是 Worksheet；
    # 这里 cast 一下，避免 pyright 把后面所有 ws[...] 都判错。
    ws = cast(Worksheet, wb.create_sheet("附表1-1"))
    if "Sheet" in wb.sheetnames:
        del wb["Sheet"]

    bold = Font(bold=True)
    title_font = Font(bold=True, size=12)
    thin = Side(style="thin", color="999999")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)
    center = Alignment(horizontal="center", vertical="center", wrap_text=True)
    head_fill = PatternFill(fill_type="solid", start_color="FFDDEBF7", end_color="FFDDEBF7")

    ws["A1"] = "基本信息"
    ws["A1"].font = title_font
    ws.merge_cells("A1:G1")

    labels = [
        ("A2", "样品编号： ", meta.get("sample_id", "")),
        ("C2", "采样点位（经纬度）： ", meta.get("site", "")),
        ("F2", "采样时间： ", meta.get("sampled_at", "")),
        ("A3", "环境介质： ", meta.get("medium", "")),
        ("C3", "样品体积/质量（单位）： ", meta.get("volume", "")),
        ("F3", "检测方法： ", meta.get("method", "显微荧光成像 + 目标检测 + 像素分割")),
        ("A4", "图片类型： ", meta.get("image_type", "荧光显微拼接图")),
        ("C4", "图片张数： ", str(meta.get("n_images", 1))),
        ("F4", "图片格式： ", meta.get("image_format", "PNG")),
    ]
    for cell, label, value in labels:
        ws[cell] = label
        ws[cell].font = bold
        r, c = ws[cell].row, ws[cell].column
        ws.cell(row=r, column=c + 1, value=value)

    ws["A5"] = "附表1-1 样品微塑料物化信息详表"
    ws["A5"].font = title_font
    ws.merge_cells("A5:G5")

    head_row = 6
    for j, name in enumerate(HEADERS, start=1):
        cell = ws.cell(row=head_row, column=j, value=name)
        cell.font = bold
        cell.fill = head_fill
        cell.alignment = center
        cell.border = box

    for i, rec in enumerate(records, start=1):
        row = head_row + i
        for j, name in enumerate(HEADERS, start=1):
            cell = ws.cell(row=row, column=j, value=rec.get(name))
            cell.alignment = center
            cell.border = box

    widths = [
        10,
        14,
        16,
        9,
        11,
        10,
        10,
        12,
        12,
        14,
        11,
        12,
        14,
        20,
        10,
        10,
        10,
        11,
        10,
        11,
        10,
        14,
        16,
    ]
    for j, wd in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(j)].width = wd
    ws.freeze_panes = ws.cell(row=head_row + 1, column=1)

    ws2 = cast(Worksheet, wb.create_sheet("统计摘要"))
    ws2["A1"] = "项"
    ws2["B1"] = "值"
    for cell in ("A1", "B1"):
        ws2[cell].font = bold
        ws2[cell].fill = head_fill
        ws2[cell].border = box
        ws2[cell].alignment = center
    for i, (k, v) in enumerate(meta.get("summary", []), start=2):
        ws2.cell(row=i, column=1, value=k).border = box
        ws2.cell(row=i, column=2, value=v).border = box
    ws2.column_dimensions["A"].width = 28
    ws2.column_dimensions["B"].width = 42

    wb.save(path)
    return path


def run(args) -> int:
    root = args.dir
    csv_path = args.csv or os.path.join(root, "05_结果表", "particles.csv")
    pano = args.canvas or next(
        (
            p
            for p in (
                os.path.join(root, "04_拼接", "总拼接_去重.png"),
                os.path.join(root, "04_拼接", "总图", "总拼接_去重.png"),
            )
            if os.path.isfile(p)
        ),
        "",
    )
    if not os.path.isfile(csv_path):
        print("颗粒表读不到:", csv_path)
        return 2
    if not pano:
        print("总图读不到（需要 04_拼接/总拼接_去重.png）")
        return 2
    img = imread_any(pano)
    if img is None:
        print("总图解码失败:", pano)
        return 2
    try:
        with open(csv_path, encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh))
    except OSError as exc:
        print("颗粒表读失败 {}：{}".format(csv_path, exc))
        return 2
    if not rows:
        print("颗粒表是空的:", csv_path)
        return 2

    px_um = args.px_per_um if args.px_per_um > 0 else infer_px_per_um(rows)
    print("批次: {}".format(root))
    print("总图: {} ({}x{})".format(pano, img.shape[1], img.shape[0]))
    print(
        "颗粒表: {} 行；标定 {:.4f} px/μm（= {:.2f} px/mm）".format(len(rows), px_um, px_um * 1000)
    )

    records, skipped = [], 0
    for r in rows:
        try:
            bb = tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))
        except (KeyError, ValueError, TypeError):
            skipped += 1
            continue
        # 空掩膜（框住计数板亮线/背景）不进物化表：它没有"颗粒形态"可言
        if r.get("suspect") == "2":
            skipped += 1
            continue
        m = measure_one(img, bb, px_um)
        if m is None:
            skipped += 1
            continue
        records.append(m)

    if not records:
        print("没有测到任何颗粒（掩膜全空？）")
        return 3

    n = len(records)
    for i, rec in enumerate(records, start=1):
        rec["样品编号"] = ""
        rec["图片批次"] = os.path.basename(root.rstrip("\\/"))
        rec["图片序号"] = "总拼接_去重"
        rec["颗粒序号"] = i
        rec["全局颗粒ID"] = "G{}".format(i)

    deq = np.array([r["_deq_um"] for r in records])
    from collections import Counter

    cnt = Counter(r["形态类别"] for r in records)
    q1, q2, q3 = np.percentile(deq, [25, 50, 75])
    summary = [
        ("检出颗粒数（进表）", n),
        ("被判为噪声跳过", skipped),
        ("粒径中位数 (μm)", round(float(q2), 1)),
        ("平均粒径 (μm)", round(float(deq.mean()), 1)),
        ("粒径四分位范围 (μm)", "{:.1f} ~ {:.1f}".format(float(q1), float(q3))),
        ("粒径最小/最大 (μm)", "{:.1f} / {:.1f}".format(float(deq.min()), float(deq.max()))),
    ]
    summary += [
        ("类别·{}".format(k), "{} 个（{:.1f}%）".format(v, 100.0 * v / n))
        for k, v in cnt.most_common()
    ]

    out_dir = args.out_dir or os.path.join(root, "05_结果表")
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        print("输出目录建不了 {}：{}".format(out_dir, exc))
        return 3
    xlsx = args.out or os.path.join(out_dir, "微塑料物化信息表.xlsx")
    meta = {
        "sample_id": args.sample_id,
        "site": args.site,
        "sampled_at": args.sampled_at,
        "medium": args.medium,
        "volume": args.volume,
        "method": "显微荧光成像 + YOLO 目标检测 + 像素级分割（PC 端复核）",
        "image_type": "荧光显微拼接图（4×4 视场 / 5.0mm 步距）",
        "n_images": 1,
        "image_format": "PNG",
        "summary": summary,
    }
    try:
        write_xlsx(xlsx, records, meta)
    except Exception as exc:  # noqa: BLE001  写盘失败要报清楚，别静默
        print("xlsx 写失败 {}：{}".format(xlsx, exc))
        return 4
    print("已写 xlsx:", xlsx)

    summary_out = "\n统计：\n" + "\n".join("  {:22s} {}".format(k, v) for k, v in summary)
    if not args.keep_csv:
        print(summary_out)
        return 0

    # 可选：中间 CSV（默认不写，mp_report.py 直接读 xlsx）
    mcsv = os.path.join(out_dir, "particles_morph.csv")
    try:
        f = open(mcsv, "w", newline="", encoding="utf-8-sig")
    except OSError as exc:
        print("CSV 写不了 {}：{}".format(mcsv, exc))
        return 4
    with f:
        w = csv.DictWriter(
            f, fieldnames=["id", "cls", "deq_um", "area_um2", "x", "y", "ar", "circ", "comp", "sph"]
        )
        w.writeheader()
        for rec in records:
            w.writerow(
                {
                    "id": rec["全局颗粒ID"],
                    "cls": rec["形态类别"],
                    "deq_um": round(rec["_deq_um"], 2),
                    "area_um2": round(rec["_area_um2"], 2),
                    "x": rec["位置X"],
                    "y": rec["位置Y"],
                    "ar": rec["长宽比AR"],
                    "circ": rec["圆形度C"],
                    "comp": rec["紧凑度Comp"],
                    "sph": rec["球形度S"],
                }
            )
    print("已写 CSV:", mcsv)
    print(summary_out)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="颗粒形态学量化 → 微塑料物化信息表 xlsx")
    ap.add_argument(
        "--dir",
        required=True,
        help="批次目录（含 04_拼接/总拼接_去重.png 与 05_结果表/particles.csv）",
    )
    ap.add_argument("--csv", default="", help="自定义 particles.csv")
    ap.add_argument("--canvas", default="", help="自定义总图")
    ap.add_argument(
        "--px-per-um", type=float, default=0.0, help="标定 px/μm（0=从 particles.csv 反解）"
    )
    ap.add_argument("--out", default="", help="xlsx 输出路径")
    ap.add_argument("--out-dir", default="", help="输出目录，默认 <批次>/05_结果表")
    ap.add_argument("--sample-id", default="", help="样品编号（写进表头）")
    ap.add_argument("--site", default="", help="采样点位（经纬度）")
    ap.add_argument("--sampled-at", default="", help="采样时间")
    ap.add_argument("--medium", default="水样", help="环境介质")
    ap.add_argument("--volume", default="", help="样品体积/质量")
    ap.add_argument("--keep-csv", action="store_true", help="额外导出中间 CSV（默认不写）")
    return run(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
