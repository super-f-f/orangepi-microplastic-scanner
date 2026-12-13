# -*- coding: utf-8 -*-
"""本地调参：指定模型/图片，多组 iou 生成带框图
用法: py -3.10 scripts/tune_iou.py "<onnx>" "<图片>" <model_key> --iou 0.45 0.7 0.8 0.9 [--conf 0.25]
"""
import sys
import os

import numpy as np
import cv2
import onnxruntime as ort

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "inference"))
from yolo_postprocess import postprocess, draw_detections, _get_class_names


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
    model_key = sys.argv[3]

    ious = [0.45, 0.7, 0.8, 0.9]
    if "--iou" in sys.argv:
        i = sys.argv.index("--iou")
        ious = [float(x) for x in sys.argv[i + 1: i + 5]]
    conf = 0.25
    if "--conf" in sys.argv:
        conf = float(sys.argv[sys.argv.index("--conf") + 1])

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    img0 = cv2.imread(img_path)
    if img0 is None:
        print(f"无法读取: {img_path}")
        return
    img, ratio, (dw, dh) = letterbox(img0)
    x = img[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    out = sess.run(None, {"images": np.expand_dims(x, 0)})[0]
    out = out.flatten()
    cn = _get_class_names(model_key=model_key, output_len=len(out))

    os.makedirs("out_new", exist_ok=True)
    tag = model_key.replace("model_", "m")
    print(f"模型: {os.path.basename(onnx_path)}  图: {os.path.basename(img_path)}  conf={conf}")
    for iou in ious:
        boxes, scores, clses = postprocess(out, img0.shape, ratio, dw, dh,
                                           conf_thres=conf, iou_thres=iou)
        vis = draw_detections(img0.copy(), boxes, scores, clses, cn)
        out_path = os.path.join("out_new", f"{tag}_iou{int(iou*100)}.jpg")
        cv2.imwrite(out_path, vis)
        # 统计
        cnt = {}
        for c in clses:
            name = cn[c] if 0 <= c < len(cn) else f"cls{c}"
            cnt[name] = cnt.get(name, 0) + 1
        print(f"  iou={iou:.2f} → {len(boxes)} 个 {cnt} → {out_path}")


if __name__ == "__main__":
    main()