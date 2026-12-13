# -*- coding: utf-8 -*-
"""PC 端验证两模型 onnx 后处理（onnxruntime + 新 yolo_postprocess）
用法: py -3.10 scripts/verify_pc_onnx.py "<onnx>" "<图片目录>" "<输出目录>" [model_key] [--conf 0.25]
"""
import sys
import os
import glob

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
    img_dir = sys.argv[2]
    out_dir = sys.argv[3]
    model_key = sys.argv[4] if len(sys.argv) > 4 else None
    conf_thres = 0.25
    if "--conf" in sys.argv:
        conf_thres = float(sys.argv[sys.argv.index("--conf") + 1])

    os.makedirs(out_dir, exist_ok=True)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    imgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    print(f"模型: {os.path.basename(onnx_path)}  图片数: {len(imgs)}  conf={conf_thres}")

    total_det = 0
    for ip in imgs[:5]:  # 每模型先验 5 张
        img0 = cv2.imread(ip)
        if img0 is None:
            print(f"  跳过无法读取: {ip}")
            continue
        img, ratio, (dw, dh) = letterbox(img0)
        x = img[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        out = sess.run(None, {"images": np.expand_dims(x, 0)})[0]
        out = out.flatten()
        try:
            boxes, scores, clses = postprocess(out, img0.shape, ratio, dw, dh,
                                               conf_thres=conf_thres, model_key=model_key)
        except ValueError as e:
            print(f"  [{os.path.basename(ip)}] 后处理错误: {e}")
            continue
        cn = _get_class_names(model_key=model_key, output_len=len(out))
        draw_detections(img0, boxes, scores, clses, cn)
        base = os.path.splitext(os.path.basename(ip))[0]
        outp = os.path.join(out_dir, f"{base}_pc.jpg")
        cv2.imwrite(outp, img0)
        total_det += len(boxes)
        print(f"  [{base}] 检出 {len(boxes)} 个:")
        for (x1, y1, x2, y2), conf, c in zip(boxes, scores, clses):
            name = cn[c] if 0 <= c < len(cn) else f"cls{c}"
            print(f"      {name} conf={conf:.2f} box=({x1:.0f},{y1:.0f})-({x2:.0f},{y2:.0f})")
    print(f"总检出: {total_det}  → 结果已存 {out_dir}")


if __name__ == "__main__":
    main()