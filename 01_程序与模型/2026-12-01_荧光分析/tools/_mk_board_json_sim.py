# -*- coding: utf-8 -*-
"""临时工具：用 PC 端荧光模型，把一批原图模拟成「板端识别结果」格式。

为什么要它：
    板端还没上板跑，但 PC 端 board_results.py 必须先能验证。
    这个脚本用 mp（自研软件）的荧光模型跑同一批 16 帧，写成板端会写的
    grid_rNN_cNN.json（同字段），于是 PC 端全流程可以离线跑通。

    ⚠ 它模拟的是「框」这一层，不代表板端 NPU 的真实检出数——
      上板后要拿板端真实 json 重跑一次对照。

用法：
    python tools/_mk_board_json_sim.py --src 1127实验/第二组/原图 --out 1127实验/第二组/板端模拟
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys

import cv2
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, 'C:/Desktop/gongke/orangepi_2026_0803/01_程序与模型/2026-11-28_PC分析软件'))
sys.path.insert(0, os.path.join(_ROOT, 'C:/Desktop/gongke/orangepi_2026_0803/01_程序与模型/2026-09-20_早期程序与设计'))

from mp.detect import ModelHub, nms_per_class  # noqa: E402
from traditional_segment import segment_in_box  # noqa: E402


def imread_u(path):
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except (OSError, ValueError):
        return None


def _tile_starts(total, tile, step):
    """与板端 webapp/scanner.py 的 _tile_starts 完全一致：末块贴边。"""
    if total <= tile:
        return [0]
    starts = list(range(0, total - tile + 1, step))
    if starts[-1] != total - tile:
        starts.append(total - tile)
    return starts


def detect_tiled(hub, img, tile=640, overlap=128):
    """按板端同款切块推理（640 小块 + 重叠 128 + 跟块 NMS），坐标回原图。

    为什么必须切：整帧 1280×720 直送 640 时被缩 2 倍，成片荧光会被糊成
    976×704 的巨框（实测 eq_d 算出 7.5mm，明显是假的）。切块后颗粒才分得开。
    """
    h, w = img.shape[:2]
    step = max(1, tile - overlap)
    dets = []
    for y0 in _tile_starts(h, tile, step):
        for x0 in _tile_starts(w, tile, step):
            block = np.ascontiguousarray(img[y0 : y0 + tile, x0 : x0 + tile])
            if block.shape[0] != tile or block.shape[1] != tile:
                pad = np.full((tile, tile, 3), 114, np.uint8)
                pad[: block.shape[0], : block.shape[1]] = block
                block = pad
            dets.extend(hub.detect(block, block="t", ox=x0, oy=y0))
    if not dets:
        return []
    return nms_per_class(dets, iou_thres=0.45)


def parse_key(name):
    body = os.path.basename(name).split(".")[0]
    try:
        r = int(body.split("_r")[1].split("_")[0])
        c = int(body.split("_c")[1].split("_")[0])
        return r, c
    except (IndexError, ValueError):
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="fluo")
    ap.add_argument("--conf", type=float, default=0.40)
    args = ap.parse_args()

    try:
        os.makedirs(args.out, exist_ok=True)
    except OSError as exc:
        print("输出目录建不了 {}：{}".format(args.out, exc))
        return 3
    hub = ModelHub(name=args.model, conf=args.conf, iou=0.45).load()
    print("模型:", hub.path, "task=", hub.task, "train_imgsz=", hub.train_imgsz)

    files = sorted(glob.glob(os.path.join(args.src, "grid_r*.jpg")))
    total = 0
    for p in files:
        key = parse_key(p)
        img = imread_u(p)
        if img is None or key is None:
            print("跳过:", p)
            continue
        dets = detect_tiled(hub, img)
        # 面积用框内局部 Otsu，和板端 box_segment 同一套口径；
        # 别用框面积——成片荧光会给出 600×600 的框，算出来 5mm 粒径是假的。
        areas = []
        for d in dets:
            try:
                _m, area, _c = segment_in_box(img, [d.x1, d.y1, d.x2, d.y2], pad=3)
            except (ValueError, cv2.error):
                area = 0
            areas.append(int(area) if area else int(d.area_px))
        h, w = img.shape[:2]
        rec = {
            "tag": os.path.basename(p)[:-4],
            "row": key[0],
            "col": key[1],
            "image": os.path.basename(p),
            "size": [w, h],
            "mode": "ir",
            "kind": "det",
            "model": os.path.basename(hub.path),
            "csc": "sim-pc(fluo.pt)",
            "conf": args.conf,
            "iou": 0.45,
            "infer_enabled": True,
            "infer_ms": 0.0,
            "names": [hub.names.get(i, str(i)) for i in sorted(hub.names)],
            "boxes": [
                [round(d.x1, 1), round(d.y1, 1), round(d.x2, 1), round(d.y2, 1)] for d in dets
            ],
            "scores": [round(d.conf, 4) for d in dets],
            "clses": [int(d.cls) for d in dets],
            "areas": areas,
        }
        json_path = os.path.join(args.out, rec["tag"] + ".json")
        try:
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False, indent=1)
            shutil.copy2(p, os.path.join(args.out, os.path.basename(p)))
        except OSError as exc:
            print("写 json 失败 {}：{}".format(json_path, exc))
            continue
        total += len(dets)
        print("  r{:02d}c{:02d}: {} 个".format(key[0], key[1], len(dets)))
    print("共 {} 帧, {} 框 → {}".format(len(files), total, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
