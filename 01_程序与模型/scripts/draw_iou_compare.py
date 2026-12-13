# -*- coding: utf-8 -*-
"""生成 model_3 荧光图在 iou=0.45 vs iou=0.7 的对比带框图
用法: py -3.10 scripts/draw_iou_compare.py
"""
import sys
import os

import numpy as np
import cv2
import onnxruntime as ort

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "inference"))
from yolo_postprocess import postprocess, draw_detections, _get_class_names

ONNX = r"model_3_Fluorescence\Fluorescence_model.onnx"
IMG = r"model_3_Fluorescence\Fluorescence\WIN_20260706_19_48_54_Pro.jpg"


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
    sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
    img0 = cv2.imread(IMG)
    img, ratio, (dw, dh) = letterbox(img0)
    x = img[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    out = sess.run(None, {"images": np.expand_dims(x, 0)})[0]
    out = out.flatten()
    cn = _get_class_names(model_key="model_3", output_len=len(out))

    os.makedirs("out_new", exist_ok=True)
    for iou, tag in [(0.45, "iou045"), (0.7, "iou07")]:
        boxes, scores, clses = postprocess(out, img0.shape, ratio, dw, dh,
                                           conf_thres=0.25, iou_thres=iou)
        vis = draw_detections(img0.copy(), boxes, scores, clses, cn)
        out_path = os.path.join("out_new", f"m3_fluo_{tag}.jpg")
        cv2.imwrite(out_path, vis)
        print(f"[{tag}] 检出 {len(boxes)} 个 → {out_path}")


if __name__ == "__main__":
    main()