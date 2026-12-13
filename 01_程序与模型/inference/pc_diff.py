# -*- coding: utf-8 -*-
"""PC 侧对照：best.pt vs best.onnx 跑 microplastic.jpg，定位效果差的环节"""
import os
import numpy as np
import cv2
from ultralytics import YOLO

BASE = 'C:/Desktop/gongke/orangepi_2026_0803/01_程序与模型'
IMG = os.path.join(BASE, "sample_data", "microplastic.jpg")

# 1) best.pt 直接推理（ultralytics 官方链路，golden reference）
print("=" * 50)
print("[1] best.pt (ultralytics 原生)")
print("=" * 50)
model = YOLO(os.path.join(BASE, "best.pt"))
res = model.predict(IMG, imgsz=640, conf=0.25, verbose=False)
r = res[0]
names = r.names
boxes = r.boxes
print(f"类别名表 names: {names}")
if boxes is None or len(boxes) == 0:
    print(">>> best.pt 检出 0 个目标")
else:
    for b in boxes:
        xyxy = b.xyxy[0].cpu().numpy()
        conf = float(b.conf[0])
        cls = int(b.cls[0])
        print(f"  box=({xyxy[0]:.0f},{xyxy[1]:.0f})-({xyxy[2]:.0f},{xyxy[3]:.0f}) "
              f"conf={conf:.3f} cls={cls}({names[cls]})")
    # 保存 pt 结果图
    out_pt = os.path.join(BASE, "sample_data", "out_pc_pt.jpg")
    r.save(filename=out_pt)
    print(f"已保存: {out_pt}")
    print(f">>> best.pt 检出 {len(boxes)} 个目标")

# 2) best.onnx 推理（onnxruntime + 与板端相同的预处理/后处理）
print("=" * 50)
print("[2] best.onnx (onnxruntime, 用普通 cv2 预处理)")
print("=" * 50)
try:
    import onnxruntime as ort
except ImportError:
    print("无 onnxruntime，跳过 [2]")
    raise SystemExit

def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    shape = img.shape[:2]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw, dh = dw // 2, dh // 2
    img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=color)
    return img, r, (dw, dh)

img0 = cv2.imread(IMG)
img, ratio, (dw, dh) = letterbox(img0, (640, 640))
img_rgb = img[:, :, ::-1].transpose(2, 0, 1)
tensor = np.ascontiguousarray(img_rgb).astype(np.float32) / 255.0
tensor = np.expand_dims(tensor, 0)

sess = ort.InferenceSession(os.path.join(BASE, "best.onnx"), providers=["CPUExecutionProvider"])
inp_name = sess.get_inputs()[0].name
out_name = sess.get_outputs()[0].name
out = sess.run([out_name], {inp_name: tensor})[0]
print(f"onnx 输出 shape: {out.shape}")
flat = out.reshape(-1, out.shape[-1])
print(f"输出维度: {flat.shape[1]} (6=xywh+conf+cls, 或 (4+n)+conf+cls 格式取决于导出)")

# 尝试两种解包：假设 [x,y,w,h,conf,cls]（端到端） 或 [x,y,w,h,obj,classes...]
boxes, scores, clses = [], [], []
n_cols = flat.shape[1]
if n_cols == 6:
    for row in flat:
        xc, yc, w, h, conf, cls_id = row
        if conf <= 0.25:
            continue
        x1, y1 = (xc - w / 2 - dw) / ratio, (yc - h / 2 - dh) / ratio
        x2, y2 = (xc + w / 2 - dw) / ratio, (yc + h / 2 - dh) / ratio
        boxes.append([x1, y1, x2, y2]); scores.append(float(conf)); clses.append(int(cls_id))
    indices = cv2.dnn.NMSBoxes(boxes, scores, 0.25, 0.45)
    if len(indices) > 0:
        indices = indices.flatten()
        boxes = [boxes[i] for i in indices]; scores = [scores[i] for i in indices]; clses = [clses[i] for i in indices]
    print(f">>> best.onnx(6列端到端) 检出 {len(boxes)} 个目标")
    for (x1,y1,x2,y2), conf, c in zip(boxes, scores, clses):
        print(f"  box=({x1:.0f},{y1:.0f})-({x2:.0f},{y2:.0f}) conf={conf:.3f} cls={c}({names.get(c,'?')})")
else:
    print(f">>> 输出不是6列(是{n_cols}列)，需要按 [x,y,w,h,obj,cls0..] 解析 —— 本脚本暂不处理，请检查导出格式")