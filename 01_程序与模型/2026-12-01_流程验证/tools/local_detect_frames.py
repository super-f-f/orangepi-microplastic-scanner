"""本地重新识别：用电脑上的荧光 ONNX 跑一批原图，输出板端同格式的逐帧 JSON。

为什么需要：1201 这批板端跑的是 vis_seg.om（可见光分割模型）却对着荧光图，
16 格只有 3 个框，等于没识别。这里用 Fluorescence_model.onnx 在本地重跑，
得到可信的逐帧框，供 stitch_points 做点集配准、并与全局掩膜交叉核对。

用法:
    py 流程验证/tools/local_detect_frames.py --dir 1201实拍/荧光-1/01_原图 \
        --out 1201实拍/荧光-1/02_识别结果_本地 --preproc g3 --conf 0.25
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_ROOT, 'C:/Desktop/gongke/orangepi_2026_0803/01_程序与模型/2026-12-01_荧光分析', "tools"))
import detect_offline as det  # noqa: E402

NAMES = {0: "颗粒", 1: "碎片", 2: "纤维"}


def key_of(name):
    body = os.path.splitext(os.path.basename(name))[0]
    return int(body.split("_r")[1].split("_")[0]), int(body.split("_c")[1].split("_")[0])


def imread_u(path):
    buf = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None


def imwrite_u(path, img):
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".jpg", img)
    if ok:
        buf.tofile(path)
    return bool(ok)


def main() -> int:
    ap = argparse.ArgumentParser(description="本地荧光模型逐帧重识别")
    ap.add_argument("--dir", required=True, help="原图目录")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--model", default="fluo", choices=sorted(det.MODELS))
    ap.add_argument("--preproc", default="g3", choices=["auto", "rgb", "bgr", "gray", "g3", "clahe"])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    a = ap.parse_args()

    try:
        os.makedirs(a.out, exist_ok=True)
    except OSError as exc:
        print("[x] 建不了输出目录 {}: {}".format(a.out, exc))
        return 2
    files = sorted(f for f in glob.glob(os.path.join(a.dir, "grid_r??_c??.jpg")))
    if not files:
        print("[x] 目录里没有 grid_rXX_cXX.jpg:", a.dir)
        return 2
    sess = ort.InferenceSession(det.MODELS[a.model], providers=["CPUExecutionProvider"])
    print("[i] 模型 {}  预处理 {}  conf={} iou={}  共 {} 帧".format(
        os.path.basename(det.MODELS[a.model]), a.preproc, a.conf, a.iou, len(files)))

    rows, total = [], 0
    for f in files:
        img = imread_u(f)
        if img is None:
            print("  [x] 读不出", os.path.basename(f))
            continue
        h, w = img.shape[:2]
        dst = det.run(img, sess, a.conf, a.iou, a.preproc)
        r, c = key_of(f)
        boxes = [[float(b[0]), float(b[1]), float(b[2]), float(b[3])] for _cls, _s, b, _m in dst]
        scores = [round(float(s), 4) for _cls, s, _b, _m in dst]
        clses = [int(cls) for cls, _s, _b, _m in dst]
        areas = [int(int(m.sum())) for _cls, _s, _b, m in dst]
        rec = {
            "tag": "grid_r{:02d}_c{:02d}".format(r, c),
            "row": r, "col": c, "image": os.path.basename(f),
            "size": [w, h], "mode": "local-fluo", "kind": "seg",
            "model": os.path.basename(det.MODELS[a.model]),
            "preproc": a.preproc, "conf": a.conf, "iou": a.iou,
            "names": ["颗粒", "碎片", "纤维"],
            "boxes": boxes, "scores": scores, "clses": clses, "areas": areas,
        }
        stem = os.path.splitext(os.path.basename(f))[0]
        try:
            with open(os.path.join(a.out, stem + ".json"), "w", encoding="utf-8") as fp:
                json.dump(rec, fp, ensure_ascii=False, indent=1)
            imwrite_u(os.path.join(a.out, stem + "_mark.jpg"), det.draw(img, dst))
        except OSError as exc:
            print("  [!] 写不出 {}: {}".format(stem, exc))
            continue
        total += len(dst)
        cnt = {NAMES[k]: clses.count(k) for k in NAMES}
        rows.append([stem, len(dst), cnt["颗粒"], cnt["碎片"], cnt["纤维"]])
        print("  {:<12} 检出 {:3d}  (颗粒 {} / 碎片 {} / 纤维 {})".format(
            stem, len(dst), cnt["颗粒"], cnt["碎片"], cnt["纤维"]))

    try:
        with open(os.path.join(a.out, "本地识别汇总.csv"), "w", newline="", encoding="utf-8-sig") as fp:
            wr = csv.writer(fp)
            wr.writerow(["帧", "检出数", "颗粒", "碎片", "纤维"])
            wr.writerows(rows)
    except OSError as exc:
        print("[!] 汇总表写不进去: {}".format(exc))
    print("[i] 合计检出 {} 个，平均 {:.1f} 个/帧".format(total, total / max(1, len(rows))))
    print("[i] 输出:", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())