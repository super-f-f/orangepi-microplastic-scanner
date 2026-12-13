# -*- coding: utf-8 -*-
"""命令行入口。

第一阶段只有 detect（检测），后续按需加 calib / segment / report / codec。

用法：
    python -m mp detect --src "1127实验/第三组/拼接/panache.jpg" --grid 4
    python -m mp detect --src "某文件夹" --grid 4 --out 结果/
    python -m mp detect --src ... --grid 1 --compare    # 整图 vs 切块对比

输出（默认落到 <src 同级>/mp_detect/）：
    detections.csv    每个检出：源图/块/坐标/置信度/类别/面积/等效直径
    summary.json      参数与统计（可追溯）
    marked/           标注图
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

from mp import __version__
from mp.detect import Detection, ModelHub, nms_per_class
from mp.io import channel_stats, ensure_dir, imread, imwrite, list_images
from mp.preprocess import slice_blocks, trim_border

CSV_FIELDS = [
    "source",
    "block",
    "x1",
    "y1",
    "x2",
    "y2",
    "w",
    "h",
    "cx",
    "cy",
    "conf",
    "cls",
    "name",
    "area_px",
    "eq_d_px",
    "eq_d_um",
    "area_um2",
]


def _row(d: Detection, px_per_mm: float) -> dict:
    eq_um = d.eq_d / px_per_mm * 1000.0 if px_per_mm > 0 else ""
    area_um2 = d.area_px / (px_per_mm**2) * 1e6 if px_per_mm > 0 else ""
    return {
        "source": d.source,
        "block": d.block,
        "x1": round(d.x1, 1),
        "y1": round(d.y1, 1),
        "x2": round(d.x2, 1),
        "y2": round(d.y2, 1),
        "w": round(d.w, 1),
        "h": round(d.h, 1),
        "cx": round(d.cx, 1),
        "cy": round(d.cy, 1),
        "conf": round(d.conf, 3),
        "cls": d.cls,
        "name": d.name,
        "area_px": round(d.area_px, 1),
        "eq_d_px": round(d.eq_d, 2),
        "eq_d_um": round(eq_um, 1) if eq_um != "" else "",
        "area_um2": round(area_um2, 1) if area_um2 != "" else "",
    }


def _draw(img: np.ndarray, dets: list[Detection], bx: int, by: int) -> np.ndarray:
    import cv2

    out = img.copy()
    for d in dets:
        p1 = (int(d.x1 - bx), int(d.y1 - by))
        p2 = (int(d.x2 - bx), int(d.y2 - by))
        cv2.rectangle(out, p1, p2, (0, 255, 0), 2)
    return out


def detect_one(path: str, hub: ModelHub, args, out_root: str) -> list[Detection]:
    img = imread(path)
    if img is None:
        print("  [跳过] 读不了:", path)
        return []
    st = channel_stats(img)
    img = trim_border(img, args.trim)
    blocks = slice_blocks(img, args.grid, args.overlap)
    print(
        "  {}  {}x{}  G={}  {} 块{}".format(
            os.path.basename(path),
            img.shape[1],
            img.shape[0],
            st["g"],
            "荧光" if st["is_fluorescence"] else "彩色",
            len(blocks),
        )
    )

    dets: list[Detection] = []
    for name, ox, oy, block in blocks:
        got = hub.detect(block, block=name, ox=ox, oy=oy, source=os.path.basename(path))
        dets.extend(got)

    if args.overlap > 0 and len(dets) > 1:
        before = len(dets)
        dets = nms_per_class(dets, args.iou)
        print("    跨块去重 {} -> {}".format(before, len(dets)))

    print("    检出 {} 个".format(len(dets)))

    if not args.no_mark:
        marked_dir = ensure_dir(os.path.join(out_root, "marked"))
        stem = os.path.splitext(os.path.basename(path))[0]
        suffix = "整图" if args.grid == 1 else "切{}x{}".format(args.grid, args.grid)
        imwrite(os.path.join(marked_dir, "{}_{}.jpg".format(stem, suffix)), _draw(img, dets, 0, 0))
    return dets


def cmd_detect(args) -> int:
    src = args.src
    files: list[str] = []
    if os.path.isdir(src):
        files = list_images(src, recursive=args.recursive)
    elif os.path.isfile(src):
        files = [src]
    if not files:
        print("没有可处理的图片:", src)
        return 1

    out_root = args.out or os.path.join(
        os.path.dirname(os.path.abspath(files[0])) if len(files) == 1 else os.path.abspath(src),
        "mp_detect",
    )
    try:
        ensure_dir(out_root)
        ensure_dir(os.path.join(out_root, "marked"))
    except RuntimeError as exc:
        print(exc)
        return 1

    t0 = time.time()
    hub = ModelHub(
        name=args.model, imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=args.device
    ).load()
    info = hub.info()
    print("模型:", os.path.basename(info["path"]))
    print(
        "  task={}  类别={}  训练尺寸={}  实际 imgsz={}".format(
            info["task"], info["names"], info["train_imgsz"], info["imgsz"]
        )
    )
    print("  conf={} iou={} device={}".format(info["conf"], info["iou"], info["device"]))
    print(
        "文件 {} 个，切块 {}x{}，重叠 {:.0%}".format(len(files), args.grid, args.grid, args.overlap)
    )

    all_dets: list[Detection] = []
    per_file: dict[str, int] = {}
    for i, f in enumerate(files, 1):
        print("[{}/{}]".format(i, len(files)))
        dets = detect_one(f, hub, args, out_root)
        all_dets.extend(dets)
        per_file[os.path.basename(f)] = len(dets)

    # ---- CSV ----
    csv_path = os.path.join(out_root, "detections.csv")
    try:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writeheader()
            for d in all_dets:
                w.writerow(_row(d, args.px_per_mm))
    except OSError as exc:
        print("写 CSV 失败:", exc)
        return 1

    # ---- 统计 ----
    by_name: dict[str, list[float]] = {}
    for d in all_dets:
        by_name.setdefault(d.name, []).append(d.area_px)
    stats = {}
    for name, areas in by_name.items():
        arr = np.array(areas, dtype=np.float64)
        eq = 2.0 * np.sqrt(arr / np.pi)
        stats[name] = {
            "count": int(arr.size),
            "area_px_median": round(float(np.median(arr)), 1),
            "eq_d_px_median": round(float(np.median(eq)), 2),
            "eq_d_px_min": round(float(eq.min()), 2),
            "eq_d_px_max": round(float(eq.max()), 2),
        }
        if args.px_per_mm > 0:
            um = eq / args.px_per_mm * 1000.0
            stats[name]["eq_d_um_median"] = round(float(np.median(um)), 1)

    summary = {
        "tool": "mp {}".format(__version__),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": info,
        "params": {
            "grid": args.grid,
            "overlap": args.overlap,
            "trim": args.trim,
            "conf": args.conf,
            "iou": args.iou,
            "imgsz": info["imgsz"],
            "px_per_mm": args.px_per_mm,
        },
        "files": per_file,
        "total_detections": len(all_dets),
        "by_class": stats,
        "elapsed_s": round(time.time() - t0, 1),
        "notes": [
            "px_per_mm 未标定时，eq_d_um / area_um2 为空，不要引用微米数",
            "荧光图必须用 --model fluo，可见光模型对纯绿图检出为 0",
        ],
    }
    summary_path = os.path.join(out_root, "summary.json")
    try:
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    except OSError as exc:
        print("写 summary 失败:", exc)

    print("\n" + "=" * 52)
    print("检出总数 {}   耗时 {:.1f}s".format(len(all_dets), summary["elapsed_s"]))
    for name, s in stats.items():
        line = "  {:<10s} {} 个   等效直径中位 {}px".format(name, s["count"], s["eq_d_px_median"])
        if "eq_d_um_median" in s:
            line += "  ({}μm)".format(s["eq_d_um_median"])
        print(line)
    print("CSV :", csv_path)
    print("参数:", summary_path)
    print("=" * 52)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mp", description="微塑料检测分析系统（重写版）")
    ap.add_argument("--version", action="version", version="mp " + __version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("detect", help="检测（支持目录批量 + 分块推理）")
    d.add_argument("--src", required=True, help="图片或文件夹")
    d.add_argument("--model", default="fluo", help="fluo / vis / 或 .pt 路径")
    d.add_argument("--grid", type=int, default=4, help="切 N×N 块，1=不切（默认 4）")
    d.add_argument("--overlap", type=float, default=0.0, help="块间重叠比例，0~0.5")
    d.add_argument("--trim", type=int, default=0, help="裁掉最外圈像素")
    d.add_argument("--imgsz", type=int, default=0, help="<=0 表示用模型训练尺寸")
    d.add_argument("--conf", type=float, default=0.4, help="置信度阈值（默认与旧软件对齐 0.4）")
    d.add_argument("--iou", type=float, default=0.45)
    d.add_argument("--px-per-mm", type=float, default=0.0, help="像素标定；给了才输出微米")
    d.add_argument("--device", default="cpu")
    d.add_argument("--out", default=None, help="输出目录")
    d.add_argument("--recursive", action="store_true", help="递归子目录")
    d.add_argument("--no-mark", action="store_true", help="不写标注图")
    d.set_defaults(func=cmd_detect)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
