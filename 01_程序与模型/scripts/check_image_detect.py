# -*- coding: utf-8 -*-
"""验证单张图能检出多少目标（判断测试图是否够用）
优先用 ultralytics(best.pt)，否则用 onnxruntime(best.onnx) 兜底。
用法: py -3.10 scripts/check_image_detect.py [图片路径]
"""
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
img = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "sample_data", "microplastic.jpg")

print(f"测试图: {img}")
print(f"文件大小: {os.path.getsize(img)} bytes")

confs_all = []

# ---------- 方案 1: ultralytics best.pt ----------
try:
    from ultralytics import YOLO

    model = YOLO(os.path.join(ROOT, "model_1", "best.pt"))
    r = model(img, conf=0.01, verbose=False)[0]
    boxes = r.boxes
    n = len(boxes)
    print(f"\n[ultralytics best.pt] 检出框数(conf>=0.01): {n}")
    if n:
        confs = boxes.conf.cpu().numpy()
        names = r.names
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        print(f"  最高 conf: {confs.max():.3f}")
        print(f"  conf>=默认阈值0.25 的框数: {(confs > 0.25).sum()}")
        print(f"  框分布: " + ", ".join(f"{names[c]}:{cc:.2f}" for c, cc in zip(cls_ids, confs)))
        confs_all = confs.tolist()
    else:
        print("  连 conf=0.01 都没有检出目标！")
except ImportError as e:
    print(f"\n[ultralytics 未安装: {e}]")

# ---------- 方案 2: onnxruntime best.onnx ----------
if not confs_all:
    try:
        import cv2
        import numpy as np
        import onnxruntime as ort

        sess = ort.InferenceSession(
            os.path.join(ROOT, "model_1", "best.onnx"), providers=["CPUExecutionProvider"]
        )
        img0 = cv2.imread(img)
        h, w = img0.shape[:2]
        # letterbox 640
        r = min(640 / h, 640 / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        img = cv2.resize(img0, (nw, nh))
        dh, dw = (640 - nh) // 2, (640 - nw) // 2
        img = cv2.copyMakeBorder(img, dh, dh + (640 - nh) % 2, dw, dw + (640 - nw) % 2, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        tensor = img[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = sess.run(None, {sess.get_inputs()[0].name: tensor})[0]  # (1,300,6)
        pred = out.reshape(-1, 6)
        valid = pred[pred[:, 4] > 0.01]
        print(f"\n[onnxruntime best.onnx] conf>=0.01 候选: {len(valid)}")
        if len(valid):
            print(f"  最高 conf: {valid[:, 4].max():.3f}")
            print(f"  conf>=默认阈值0.25 的框数: {(valid[:, 4] > 0.25).sum()}")
        else:
            print("  连 conf=0.01 都没有候选！")
    except ImportError as e2:
        print(f"\n[onnxruntime 也未安装: {e2}]")
        print("本机无法直接验证，稍后走板端实测")

print("\n=== 结论参考 ===")
if confs_all:
    top = max(confs_all)
    if top >= 0.25:
        print("这张图能检出目标(≥0.25)，适合验证后处理画框/NMS/类别名效果。")
    else:
        print(f"这张图最高 conf 仅 {top:.3f} < 0.25，默认阈值下检不出目标。")
        print("→ 用它只能验证'流程跑通'，无法验证画框/NMS/类别名效果——不够用。")
else:
    print("本机无推理库无法实测；但历史记录显示本图最高 conf 仅 0.363，大概率检不出目标。")