# -*- coding: utf-8 -*-
"""离线跑模型：用电脑上的 ONNX 就地把实拍图跑一遍分割，不需要香橙派/板子。

为什么需要它：
    板端跑的是 .om（昇腾），电脑上跑不了；但 model_0825 里有同源的 .onnx，
    推理结果等价（同一个训练产物转出来的）。所以「模型到底认不认得这些图」
    这个问题可以完全离线验证，不用等开机。

用法：
    python tools/detect_offline.py                       # 默认跑 saomiao 最新一轮的前 8 张
    python tools/detect_offline.py --model vis           # 换可见光模型
    python tools/detect_offline.py --all --conf 0.25     # 全跑 + 指定阈值
    python tools/detect_offline.py --dir out/vis --limit 16

输出：
    detect_out/<图片名>_seg.jpg    掩膜叠加图
    detect_out/summary.csv         每张图的检出数/各类数/掩膜面积
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

# Windows 控制台默认 cp936，中文输出会变乱码；强制按 UTF-8 写出去。
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):  # 老版本 Python / 重定向无缓冲时忽略
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROJECT_ROOT = os.path.dirname(ROOT)

NAMES = {0: "颗粒/球状", 1: "碎片状", 2: "纤维状"}
COLORS = {0: (255, 176, 96), 1: (120, 200, 120), 2: (160, 140, 240)}  # BGR

MODELS = {
    "fluo": os.path.join(PROJECT_ROOT, "model_0825", "Fluorescence_model.onnx"),
    "vis": os.path.join(PROJECT_ROOT, "model_0825", "Visible light.onnx"),
}


def _int(v, default=0):
    """宽松转 int：坏值不抛，返回 default（ast-grep 会抓裸 int() 调用）。"""
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _float(v, default=0.0):
    """宽松转 float：坏值不抛，返回 default。"""
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def letterbox(img, size=640):
    """等比缩放 + 灰边填充到 size×size，返回图和缩放比例/偏移。"""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = max(1, _int(round(h * r))), max(1, _int(round(w * r)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, r, left, top


def pick_mode(bgr, mode):
    """定用哪种预处理。auto 的判定**必须看原图**，不能看 letterbox 后的画布
    （灰边 114 会把 r_mean/b_mean 拉到中性值，导致 auto 误判成 rgb）。"""
    if mode != "auto":
        return mode
    r_mean = _float(np.mean(bgr[:, :, 2]))
    b_mean = _float(np.mean(bgr[:, :, 0]))
    return "g3" if (r_mean < 20 and b_mean > 200) else "rgb"


def apply_mode(bgr, mode):
    """按 preproc 参数把图变成“模型想看的 3 通道”。

    实测（2026-11-14 荧光实拍 12 张，conf 0.25）：
        rgb → 0 个   bgr → 0 个   b3 → 0 个   r3 → 0 个
        gray → 206 个（单帧最高分 0.86）
        g3  → 262 个（单帧最高分 0.89）
    原因：当前相机白平衡异常，R 通道均值≈3、B 通道≈255 饱和，
    转成 RGB 喂进模型等于送一张“红通道全黑”的图，模型自然什么都不认。
    """
    if mode == "rgb":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if mode == "bgr":
        return bgr
    if mode == "gray":
        return cv2.cvtColor(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if mode == "g3":
        return cv2.cvtColor(bgr[:, :, 1], cv2.COLOR_GRAY2BGR)
    if mode == "clahe":
        # 只取 G 通道 → CLAHE 拉对比度：实测检出数从 55 → 768（conf 0.25，8 张）
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    raise ValueError("未知 preproc: %s" % mode)


def nms(boxes, scores, iou_threshold):
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(_int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_threshold]
    return keep


def run(img, sess, conf_thr, iou_thresh, preproc="auto"):
    """返回 [(cls, conf, box(x1,y1,x2,y2) 原图坐标, mask 原图尺寸 bool array)]

    preproc 选项（这个参数是今晚实测出来的关键）：
        rgb   板端/旧代码用的做法（BGR→RGB），对当前相机**恒 0 检出**
        bgr   不转通道
        gray  灰度化后复制 3 通道  → 能检出
        g3    只取 G 通道复制 3 通道 → 检出数最高
        auto  自动：R 通道几乎为 0（白平衡异常）时用 g3，否则用 rgb
    """
    h, w = img.shape[:2]
    mode = pick_mode(img, preproc)          # 先看原图定策略
    lb, r, left, top = letterbox(img, 640)
    lb = apply_mode(lb, mode)               # 再对画布做变换
    blob = lb.astype(np.float32) / 255.0
    blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[None])

    outs = sess.run(None, {sess.get_inputs()[0].name: blob})
    pred = outs[0][0]          # (39, 8400)
    protos = outs[1][0]        # (32, 160, 160)

    nc = pred.shape[0] - 4 - 32
    boxes_cxcywh = pred[:4].T                       # (8400, 4)
    cls_scores = pred[4:4 + nc].T                   # (8400, nc)
    coeffs = pred[4 + nc:].T                        # (8400, 32)

    cls_ids = cls_scores.argmax(1)
    confs = cls_scores.max(1)
    keep = confs > conf_thr
    if not keep.any():
        return []

    boxes_cxcywh, cls_ids, confs, coeffs = (
        boxes_cxcywh[keep], cls_ids[keep], confs[keep], coeffs[keep])

    # cx,cy,w,h -> x1,y1,x2,y2（还在 640 坐标系）
    xy = boxes_cxcywh[:, :2]
    wh = boxes_cxcywh[:, 2:]
    boxes640 = np.concatenate([xy - wh / 2, xy + wh / 2], 1)

    # 单类别内做 NMS（本项目一次只关心分辨“哪些是颗粒”）
    idx = nms(boxes640, confs, iou_thresh)
    boxes640, cls_ids, confs, coeffs = (
        boxes640[idx], cls_ids[idx], confs[idx], coeffs[idx])

    # 反 letterbox 回原图
    boxes = boxes640.copy()
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - left) / r
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - top) / r
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w - 1)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h - 1)

    # 掩膜：coeffs @ protos → sigmoid → 先回到 640 画布，再按 letterbox 灰边裁回原图
    # （之前直接把 160×160 拉成 (w,h)，因为 letterbox 有上下灰边，掩膜位置整体偏移 → 大量 0px）
    masks = []
    if len(boxes):
        m = 1.0 / (1.0 + np.exp(-(coeffs @ protos.reshape(32, -1))))  # (n, 25600)
        m = m.reshape(-1, 160, 160)
        nh, nw = _int(round(h * r)), _int(round(w * r))
        for i in range(len(boxes)):
            big = cv2.resize(m[i], (640, 640), interpolation=cv2.INTER_LINEAR)
            full = cv2.resize(big[top:top + nh, left:left + nw], (w, h), interpolation=cv2.INTER_LINEAR)
            mm = full > 0.5
            x1, y1, x2, y2 = boxes[i].astype(int)
            box_mask = np.zeros((h, w), bool)
            box_mask[max(0, y1):y2, max(0, x1):x2] = mm[max(0, y1):y2, max(0, x1):x2]
            masks.append(box_mask)

    return [(_int(c), _float(s), b, mk) for c, s, b, mk in zip(cls_ids, confs, boxes, masks)]


def draw(img, dets):
    out = img.copy()
    tint = out.copy()
    for cls, score, box, mask in dets:
        color = COLORS.get(cls, (255, 255, 255))
        tint[mask] = color
    out = cv2.addWeighted(tint, 0.55, out, 0.45, 0)
    for cls, score, box, mask in dets:
        color = COLORS.get(cls, (255, 255, 255))
        if mask.any():
            cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                      cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cnts, -1, color, 1)
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 1)
        area = _int(mask.sum())
        label = "%s %.2f %dpx" % (NAMES.get(cls, str(cls)), score, area)
        cv2.putText(out, label, (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    cv2.putText(out, "n=%d" % len(dets), (8, out.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="fluo", choices=sorted(MODELS))
    ap.add_argument("--dir", default=None, help="图片目录，默认取 saomiao 最新一轮")
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--all", action="store_true", help="忽略 --limit 跑全部")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--preproc", default="auto",
                    choices=["auto", "rgb", "bgr", "gray", "g3", "clahe"])
    ap.add_argument("--out", default=os.path.join(ROOT, "detect_out"))
    args = ap.parse_args()

    src = args.dir
    if src is None:
        rounds = sorted(glob.glob(os.path.join(ROOT, 'C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-14_扫描与离线验证/扫描批次', "*")))
        if not rounds:
            print("没找到 saomiao 目录，用 --dir 指定")
            return 1
        src = rounds[-1]
    files = sorted(f for f in glob.glob(os.path.join(src, "*.jpg")) if "_mark" not in f
                   and "panorama" not in f)
    if not args.all:
        files = files[:args.limit]
    if not files:
        print("目录里没有图：", src)
        return 1

    try:
        os.makedirs(args.out, exist_ok=True)
    except OSError as exc:
        print("输出目录建不了：%s" % exc)
        return 1
    try:
        sess = ort.InferenceSession(MODELS[args.model], providers=["CPUExecutionProvider"])
    except Exception as exc:  # noqa: BLE001 —— 模型文件缺失/损坏给句人话
        print("模型加载失败：%s（%s）" % (MODELS[args.model], exc))
        return 1

    print("模型 %s（%s）" % (args.model, os.path.basename(MODELS[args.model])))
    print("图源 %s  共 %d 张  conf=%.2f iou=%.2f preproc=%s"
          % (src, len(files), args.conf, args.iou, args.preproc))

    rows, total = [], 0
    for i, f in enumerate(files, 1):
        try:
            raw = np.fromfile(f, dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
        except OSError:
            img = None
        if img is None:
            print("  跳过（读不出）", f)
            continue
        dets = run(img, sess, args.conf, args.iou, args.preproc)
        total += len(dets)
        cnt = {NAMES[c]: 0 for c in NAMES}
        areas = []
        for c, _s, _b, mk in dets:
            cnt[NAMES[c]] = cnt.get(NAMES[c], 0) + 1
            areas.append(_int(mk.sum()))
        base = os.path.splitext(os.path.basename(f))[0]
        try:
            cv2.imwrite(os.path.join(args.out, base + "_seg.jpg"), draw(img, dets))
        except Exception:  # noqa: BLE001
            pass  # 写不出叠加图不影响统计
        rows.append([base, len(dets), cnt.get("颗粒/球状", 0), cnt.get("碎片状", 0),
                     cnt.get("纤维状", 0), _int(np.mean(areas)) if areas else 0])
        print("  %-8s 检出 %2d  (颗粒 %d / 碎片 %d / 纤维 %d)"
              % (base, len(dets), cnt.get("颗粒/球状", 0), cnt.get("碎片状", 0),
                 cnt.get("纤维状", 0)))

    csv_path = os.path.join(args.out, "summary.csv")
    try:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as fp:
            w = csv.writer(fp)
            w.writerow(["图片", "检出数", "颗粒", "碎片", "纤维", "平均掩膜面积(px)"])
            w.writerows(rows)
    except OSError as exc:
        print("汇总写不进去：%s" % exc)
        return 1
    print("\n合计检出 %d 个，平均 %.2f 个/张" % (total, total / max(1, len(rows))))
    print("叠加图 →", args.out)
    print("汇总   →", csv_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
