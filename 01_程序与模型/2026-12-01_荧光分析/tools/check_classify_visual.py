# -*- coding: utf-8 -*-
"""目视核对：把 fill 最低的几个「纤维」和 fill 最高的几个「颗粒」裁出来拼一张图。"""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import csv
import cv2
import numpy as np
from rebuild_masks import imread_u, imwrite_u

img = imread_u(os.path.join(HERE, '..', '..', 'C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-29_荧光扫描', '第二组', '04_拼接', '总拼接_去重.png'))
if img is None:
    sys.exit('读不到总拼接图')

rows = []
try:
    with open(os.path.join(HERE, '..', '04_表格', '重建_目标表.csv'), encoding='utf-8-sig', newline='') as fp:
        rows = list(csv.DictReader(fp))
except OSError as e:
    sys.exit('读不到目标表: %s' % e)

fib = sorted([r for r in rows if r['cat'] == '纤维'], key=lambda d: float(d['fill']))
par = sorted([r for r in rows if r['cat'] == '颗粒'], key=lambda d: -float(d['fill']))

picks = [('纤维', r) for r in fib[:4]] + [('颗粒', r) for r in par[:4]]

TILE = 460
tiles = []
for cat, r in picks:
    x, y = int(r['x_px']), int(r['y_px'])
    w, h = int(r['w_px']), int(r['h_px'])
    cx, cy = x + w // 2, y + h // 2
    x0 = max(0, min(img.shape[1] - TILE, cx - TILE // 2))
    y0 = max(0, min(img.shape[0] - TILE, cy - TILE // 2))
    sub = img[y0:y0 + TILE, x0:x0 + TILE].copy()
    cv2.rectangle(sub, (x - x0, y - y0), (x - x0 + w, y - y0 + h), (0, 0, 255), 2)
    label = '{}_{} fill={} asp={}'.format(cat, r['code'], round(float(r['fill']), 2),
                                          round(float(r['aspect']), 2))
    cv2.putText(sub, 'fill={:.2f} asp={:.2f}'.format(float(r['fill']), float(r['aspect'])),
                (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(sub, r['code'], (6, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    tiles.append(sub)
    print('%s %s fill=%.2f aspect=%.2f bbox=%s,%s %sx%s 板端框=%s'
          % (cat, r['code'], float(r['fill']), float(r['aspect']), x, y, w, h, r['n_boxes']))

gap = np.full((TILE, 12, 3), 50, np.uint8)
row1 = np.hstack([tiles[0], gap, tiles[1], gap, tiles[2], gap, tiles[3]])
row2 = np.hstack([tiles[4], gap, tiles[5], gap, tiles[6], gap, tiles[7]])
gp = np.full((12, row1.shape[1], 3), 50, np.uint8)
out = np.vstack([row1, gp, row2])
imwrite_u(os.path.join(HERE, '..', '06_核对图', 'check_fiber_vs_particle.jpg'), out)
print('已输出 _核对临时/check_fiber_vs_particle.jpg（上排4个fill最低的「纤维」，下排4个fill最高的「颗粒」）')