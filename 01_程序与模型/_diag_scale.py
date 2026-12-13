# -*- coding: utf-8 -*-
"""诊断B/D：尺度放大与颜色分割，对比对单帧真实颗粒的检出能力。"""
import cv2, numpy as np, os
from ultralytics import YOLO

def imread_u(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)

def imwrite_u(p, img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95]); buf.tofile(p)

frame = imread_u('C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-21_扫描与拼接/第一组/grids/grid_r01_c01.jpg')
model = YOLO("model_0825/Visible light.pt")

def det(img, imgsz):
    r = model.predict(source=img, imgsz=imgsz, conf=0.35, iou=0.6, device="cpu", save=False, verbose=False)[0]
    return 0 if r.boxes is None else len(r.boxes)

print("=== D: 放大后再送模型（单帧 1280x720） ===")
for k in (1, 2, 3):
    up = frame if k == 1 else cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    for s in (1024, 1280, 1920):
        print("  放大 %dx  输入 %dx%-5d imgsz=%-5d 检出=%d" % (
            k, up.shape[1], up.shape[0], s, det(up, s)))

print("\n=== B: 颜色分割基线（绿色颗粒） ===")
hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
h, s, v = cv2.split(hsv)
# 亮背景：V 高、S 低；绿颗粒：H 在 30~100(OpenCV 0~179)、S 略高
mask = cv2.inRange(hsv, (25, 25, 20), (110, 255, 245))
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
areas = stats[1:, cv2.CC_STAT_AREA]
print("  连通域总数 %d；面积分位 10/50/90 = %s" % (n-1, np.percentile(areas, [10,50,90]).round(1).tolist() if len(areas) else "无"))
for lo in (8, 15, 30, 60):
    cnt = int(((areas >= lo) & (areas <= 6000)).sum())
    print("  面积 >= %-3d px 的候选颗粒数 = %d" % (lo, cnt))

vis = frame.copy()
vis[mask > 0] = (0, 0, 255)
sel = np.zeros_like(mask)
for i in range(1, n):
    if 15 <= stats[i, cv2.CC_STAT_AREA] <= 6000:
        sel[lab == i] = 255
vis2 = frame.copy()
vis2[sel > 0] = (0, 0, 255)
imwrite_u("_diag_颜色分割_全候选.jpg", vis)
imwrite_u("_diag_颜色分割_已筛选.jpg", vis2)
print("  已输出 _diag_颜色分割_全候选.jpg / _diag_颜色分割_已筛选.jpg")
