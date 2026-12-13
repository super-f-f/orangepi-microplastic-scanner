# -*- coding: utf-8 -*-
"""诊断：同一模型在不同输入尺度/切片方式下的检出数量对比。"""
import os, sys, time
import cv2, numpy as np
from ultralytics import YOLO

MODEL = "model_0825/Visible light.pt"
PANO = 'C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-21_扫描与拼接/第一组/线条高亮_第一步/四图去重拼接/四行总拼接_去重.png'
FRAME = 'C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-21_扫描与拼接/第一组/grids/grid_r01_c01.jpg'

def imread_u(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)

def count(model, img, imgsz, conf=0.35, tag=""):
    t = time.time()
    r = model.predict(source=img, imgsz=imgsz, conf=conf, iou=0.6, device="cpu", save=False, verbose=False)[0]
    n = 0 if r.boxes is None else len(r.boxes)
    print("%-42s imgsz=%-5d 检出=%3d  用时=%.1fs  输入尺寸=%s" % (tag, imgsz, n, time.time()-t, img.shape[:2]))
    return n

model = YOLO(MODEL)
print("模型类别:", model.names)
print("模型推理尺寸默认(未传 imgsz):", model.overrides.get("imgsz"))

pano = imread_u(PANO)
frame = imread_u(FRAME)
print("\n[1] 单张原始扫描帧（1280x720）")
for s in (640, 1280):
    count(model, frame, s, tag="原始帧")

print("\n[2] 整幅总拼图（%dx%d）" % (pano.shape[1], pano.shape[0]))
for s in (640, 1280, 1920):
    count(model, pano, s, tag="整幅拼图")

print("\n[3] 整幅拼图切块到接近原始帧尺度（1230x720，重叠 100px）")
th, tw = 720, 1230
tot = 0
t0 = time.time()
for y in range(0, pano.shape[0], th-100):
    for x in range(0, pano.shape[1], tw-100):
        crop = pano[y:y+th, x:x+tw]
        if crop.shape[0] < 200 or crop.shape[1] < 200: continue
        r = model.predict(source=crop, imgsz=1280, conf=0.35, iou=0.6, device="cpu", save=False, verbose=False)[0]
        tot += 0 if r.boxes is None else len(r.boxes)
print("%-42s 检出=%3d（含重叠重复）  用时=%.1fs" % ("切块扫描合计", tot, time.time()-t0))
