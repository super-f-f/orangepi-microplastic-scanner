"""在总拼接图上跑模型：切片推理 + 跨块 NMS + 掩膜合成，输出识别与分割结果。

为什么切片：模型输入 640，直接喂 3000+ 像素的总图会把目标缩小 5 倍以上；
按 grid×grid 切块、每块多取 overlap 边缘，再跨块 NMS 去重。

用法:
    py 流程验证/tools/detect_panorama.py --dir 1201实拍/可见光-1 --model vis --grid 4 --overlap 0.15
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_ROOT, 'C:/Desktop/gongke/orangepi_2026_0803/01_程序与模型/2026-12-01_荧光分析', "tools"))
import detect_offline as off  # noqa: E402
from detect_grid import nms_per_class, slice_blocks  # noqa: E402

NAMES = {0: "颗粒", 1: "碎片", 2: "纤维"}
COLORS = {0: (255, 176, 96), 1: (120, 200, 120), 2: (160, 140, 240)}


def imread_u(path):
    buf = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None


def imwrite_u(path, img):
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".png", img)
    if ok:
        buf.tofile(path)
    return bool(ok)


def main() -> int:
    ap = argparse.ArgumentParser(description="总图切片模型识别 + 分割掩膜")
    ap.add_argument("--dir", required=True, help="批次目录")
    ap.add_argument("--img", default="", help="总图路径，默认 04_拼接/总图/总拼接_去重.png")
    ap.add_argument("--out", default="", help="输出目录，默认 06_模型识别")
    ap.add_argument("--model", default="vis", choices=sorted(off.MODELS))
    ap.add_argument("--preproc", default="auto",
                    choices=["auto", "rgb", "bgr", "gray", "g3", "clahe"])
    ap.add_argument("--grid", type=int, default=4)
    ap.add_argument("--overlap", type=float, default=0.15)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    a = ap.parse_args()

    img_p = a.img or os.path.join(a.dir, "04_拼接", "总图", "总拼接_去重.png")
    out = a.out or os.path.join(a.dir, "06_模型识别")
    pano = imread_u(img_p)
    if pano is None:
        print("[x] 读不到总图:", img_p)
        return 2
    try:
        os.makedirs(out, exist_ok=True)
    except OSError as exc:
        print("[x] 建不了输出目录 {}: {}".format(out, exc))
        return 2
    H, W = pano.shape[:2]
    sess = ort.InferenceSession(off.MODELS[a.model], providers=["CPUExecutionProvider"])
    print("[i] 总图 {}×{}  模型 {}  预处理 {}  conf={} iou={}  切块 {}×{} 重叠 {:.0%}".format(
        W, H, os.path.basename(off.MODELS[a.model]), a.preproc, a.conf, a.iou,
        a.grid, a.grid, a.overlap))

    boxes, scores, classes, masks = [], [], [], []
    for idx, x0, y0, blk in slice_blocks(pano, a.grid, a.overlap):
        dets = off.run(blk, sess, a.conf, a.iou, a.preproc)
        for cls, sc, bx, mk in dets:
            boxes.append([bx[0] + x0, bx[1] + y0, bx[2] + x0, bx[3] + y0])
            scores.append(float(sc))
            classes.append(int(cls))
            masks.append((x0, y0, mk))
        print("  块{:02d} ({},{}) 检出 {}".format(idx, x0, y0, len(dets)))
    if not boxes:
        print("[!] 全图无检出")
        return 0

    keep = nms_per_class(boxes, scores, classes, a.iou)
    boxes = [boxes[i] for i in keep]
    scores = [scores[i] for i in keep]
    classes = [classes[i] for i in keep]
    masks = [masks[i] for i in keep]
    print("[i] 跨块 NMS 后 {} 个".format(len(boxes)))

    mask_png = np.zeros((H, W), np.uint8)
    overlay = pano.copy()
    tint = np.zeros_like(pano)
    for (x0, y0, mk), cls in zip(masks, classes):
        mh, mw = mk.shape[:2]
        sub = mask_png[y0:y0 + mh, x0:x0 + mw]
        sub[mk] = 255
        sub_t = tint[y0:y0 + mh, x0:x0 + mw]
        sub_t[mk] = COLORS.get(cls, (255, 255, 255))
    overlay = cv2.addWeighted(tint, 0.5, overlay, 0.5, 0)
    for bx, cls, sc in zip(boxes, classes, scores):
        c = COLORS.get(cls, (255, 255, 255))
        p1, p2 = (int(bx[0]), int(bx[1])), (int(bx[2]), int(bx[3]))
        cv2.rectangle(overlay, p1, p2, c, 2)
        cv2.putText(overlay, "{} {:.2f}".format(NAMES.get(cls, cls), sc),
                    (p1[0], max(14, p1[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, c, 2, cv2.LINE_AA)
    cv2.putText(overlay, "n=%d" % len(boxes), (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (255, 255, 255), 2, cv2.LINE_AA)

    imwrite_u(os.path.join(out, "总图_模型识别.png"), overlay)
    imwrite_u(os.path.join(out, "总图_模型掩膜.png"), mask_png)
    rows = []
    for i, (bx, cls, sc) in enumerate(zip(boxes, classes, scores), 1):
        rows.append([i, NAMES.get(cls, cls), round(sc, 4), round(bx[0], 1), round(bx[1], 1),
                     round(bx[2], 1), round(bx[3], 1),
                     round(bx[2] - bx[0], 1), round(bx[3] - bx[1], 1),
                     int(masks[i - 1][2].sum())])
    try:
        with open(os.path.join(out, "总图_模型识别.csv"), "w", newline="", encoding="utf-8-sig") as fp:
            wr = csv.writer(fp)
            wr.writerow(["id", "类别", "置信度", "x1", "y1", "x2", "y2", "宽", "高", "掩膜面积px"])
            wr.writerows(rows)
    except OSError as exc:
        print("[!] CSV 写失败:", exc)
    cnt = {v: classes.count(k) for k, v in NAMES.items()}
    print("[i] 分类: " + "  ".join("{} {}".format(k, v) for k, v in cnt.items()))
    print("[i] 输出 →", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())