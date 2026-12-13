# -*- coding: utf-8 -*-
"""密集目标漏检根因实验：同一张图在不同 conf/iou 下的检出数对比
用法: py -3.10 scripts/bench_thresholds.py "<onnx>" "<图片>" [model_key] [--conf 0.25 0.10 0.05] [--iou 0.45 0.30 0.20]
"""
import sys
import os

import numpy as np
import cv2
import onnxruntime as ort

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "inference"))
from yolo_postprocess import postprocess, _get_class_names


def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    shape = img.shape[:2]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw, dh = dw // 2, dh // 2
    img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (dw, dh)


def main():
    onnx_path = sys.argv[1]
    img_path = sys.argv[2]
    model_key = sys.argv[3] if len(sys.argv) > 3 else None

    confs = [0.25, 0.10, 0.05]
    if "--conf" in sys.argv:
        i = sys.argv.index("--conf")
        confs = [float(x) for x in sys.argv[i + 1: i + 4]]
    ious = [0.45, 0.30, 0.20]
    if "--iou" in sys.argv:
        i = sys.argv.index("--iou")
        ious = [float(x) for x in sys.argv[i + 1: i + 4]]

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    img0 = cv2.imread(img_path)
    if img0 is None:
        print(f"无法读取图片: {img_path}")
        return

    img, ratio, (dw, dh) = letterbox(img0)
    x = img[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    out = sess.run(None, {"images": np.expand_dims(x, 0)})[0]
    out = out.flatten()
    output_len = len(out)
    cn = _get_class_names(model_key=model_key, output_len=output_len)
    fmt = "端到端(1,300,6)" if output_len == 1800 else "传统(1,6,8400)"

    print(f"模型: {os.path.basename(onnx_path)}  图: {os.path.basename(img_path)}")
    print(f"输出: {fmt}" + (f"  model_key={model_key}" if model_key else ""))
    print(f"\n{'conf':>6} {'iou':>6} {'检出数':>6}   各类别计数")
    print("-" * 70)

    results = {}
    for conf in confs:
        for iou in ious:
            boxes, scores, clses = postprocess(out, img0.shape, ratio, dw, dh,
                                               conf_thres=conf, iou_thres=iou,
                                               model_key=model_key)
            count = {}
            for c in clses:
                name = cn[c] if 0 <= c < len(cn) else f"cls{c}"
                count[name] = count.get(name, 0) + 1
            count_str = "  ".join(f"{k}={v}" for k, v in count.items()) or "(0)"
            print(f"{conf:>6.2f} {iou:>6.2f} {len(boxes):>6}   {count_str}")
            results[(conf, iou)] = len(boxes)

    print("\n=== 分析 ===")
    base = results.get((0.25, 0.45), 0)
    min_conf = min(confs)
    min_iou = min(ious)
    max_det = results.get((min_conf, min_iou), 0)
    print(f"基线(conf0.25/iou0.45): {base} 个")
    print(f"最大挖掘(conf{min_conf}/iou{min_iou}): {max_det} 个  (+{max_det - base})")
    if max_det > base * 1.5:
        print("检出数随阈值显著上升 = 置信度阈值过滤过多，调低 conf/iou 即可提升召回")
    else:
        print("检出数几乎不变 = 模型预测本身漏检，后处理调参救不了，需 tile 切分或训练侧改进")


if __name__ == "__main__":
    main()