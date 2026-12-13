# -*- coding: utf-8 -*-
"""本地完整测试集批量推理 + 统计报告
用法: py -3.10 scripts/batch_test_local.py "<onnx>" "<图片目录>" <model_key> [--iou 默认自动] [--out 输出目录]
"""
import sys
import os
import glob
import time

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
    model_key = sys.argv[3]

    # 按模型自动选 iou（与 infer_batch.py 一致）
    iou = 0.45 if model_key in ("model_1", "model_2") else 0.9
    if "--iou" in sys.argv:
        iou = float(sys.argv[sys.argv.index("--iou") + 1])
    conf = 0.25
    if "--conf" in sys.argv:
        conf = float(sys.argv[sys.argv.index("--conf") + 1])
    out_dir = "out_batch"
    if "--out" in sys.argv:
        out_dir = sys.argv[sys.argv.index("--out") + 1]

    os.makedirs(out_dir, exist_ok=True)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    imgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    cn = _get_class_names(model_key=model_key)

    print(f"模型: {os.path.basename(onnx_path)}  测试集: {img_dir}  共 {len(imgs)} 张")
    print(f"参数: conf={conf} iou={iou}")
    print("=" * 70)

    total_imgs = 0
    total_det = 0
    total_time = 0.0
    cls_count = {}
    per_img_stats = []  # (文件名, 检出数)

    for ip in imgs:
        img0 = cv2.imread(ip)
        if img0 is None:
            print(f"  跳过无法读取: {ip}")
            continue
        img, ratio, (dw, dh) = letterbox(img0)
        x = img[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        t0 = time.time()
        out = sess.run(None, {"images": np.expand_dims(x, 0)})[0]
        out = out.flatten()
        boxes, scores, clses = postprocess(out, img0.shape, ratio, dw, dh,
                                           conf_thres=conf, iou_thres=iou,
                                           model_key=model_key)
        dt = (time.time() - t0) * 1000
        total_imgs += 1
        total_det += len(boxes)
        total_time += dt
        for c in clses:
            name = cn[c] if 0 <= c < len(cn) else f"cls{c}"
            cls_count[name] = cls_count.get(name, 0) + 1
        base = os.path.basename(ip)
        per_img_stats.append((base, len(boxes)))
        # 保存带框图
        draw_detections(img0, boxes, scores, clses, cn)
        cv2.imwrite(os.path.join(out_dir, f"{os.path.splitext(base)[0]}_out.jpg"), img0)

    print("\n=== 统计报告 ===")
    print(f"有效图片: {total_imgs} 张")
    print(f"总检出: {total_det} 个目标")
    print(f"平均每图: {total_det / total_imgs if total_imgs else 0:.1f} 个")
    print(f"平均耗时: {total_time / total_imgs if total_imgs else 0:.0f} ms/张 (CPU)")
    print("各类别计数:")
    for k, v in sorted(cls_count.items()):
        print(f"  {k}: {v} (+{v / total_imgs if total_imgs else 0:.1f} 个/图)")
    # 检出数分布
    dets = [n for _, n in per_img_stats]
    dets.sort()
    print(f"单图检出范围: {dets[0] if dets else 0} ~ {dets[-1] if dets else 0}")
    print(f"\n结果带框图已保存至: {out_dir}/ (共 {len(per_img_stats)} 张)")


if __name__ == "__main__":
    main()