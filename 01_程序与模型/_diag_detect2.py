# -*- coding: utf-8 -*-
import os, glob, time
import cv2, numpy as np
from ultralytics import YOLO

def imread_u(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)

model = YOLO("model_0825/Visible light.pt")

def probe(path, imgsz=None, conf=0.35):
    img = imread_u(path)
    if img is None:
        print("读不了", path); return
    kw = dict(conf=conf, iou=0.6, device="cpu", save=False, verbose=False)
    if imgsz: kw["imgsz"] = imgsz
    r = model.predict(source=img, **kw)[0]
    n = 0 if r.boxes is None else len(r.boxes)
    used = getattr(r, "speed", {})
    print("%-58s %sx%s imgsz=%-6s 检出=%3d" % (os.path.basename(path)[:56], img.shape[1], img.shape[0], imgsz or "默认", n))

print("=== 用户说识别很好的样本图（testset_annotated_20260825） ===")
for p in sorted(glob.glob("model_0825/testset_annotated_20260825/*.jpg"))[:6]:
    probe(p)                       # 默认
    probe(p, 1024)

print("\n=== 我们产出的图 ===")
probe('C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-21_扫描与拼接/第一组/线条高亮_第一步/四图去重拼接/四行总拼接_去重.png')          # 高亮版拼图
probe('C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-21_扫描与拼接/第一组/线条高亮_第一步/四图去重拼接/四行总拼接_去重.png', 1920)
probe('C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/日期待核实_拼接对照/gpt-6-aster拼接/拼接去重.png')                                        # 原始版拼图
probe('C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/日期待核实_拼接对照/gpt-6-aster拼接/拼接去重.png', 1920)
probe('C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-21_扫描与拼接/第一组/grids/grid_r01_c01.jpg')                                   # 原始单帧
probe('C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-21_扫描与拼接/第一组/线条高亮_第一步/grid_r01_c01.jpg')                          # 高亮单帧
