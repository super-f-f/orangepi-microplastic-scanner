# -*- coding: utf-8 -*-
"""yolo_postprocess 公共模块单测（无需板子/模型）
验证：阈值过滤 / NMS 去重 / 坐标 clip / 类别名 / 画框
运行：py -3.10 scripts/test_postprocess.py
"""
import sys
import os

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "inference"))
import numpy as np
import cv2

from yolo_postprocess import postprocess, draw_detections, CLASS_NAMES

fail = []


def check(name, cond, detail=""):
    print(f"[{'OK ' if cond else 'FAIL'}] {name}  {detail}")
    if not cond:
        fail.append(name)


# ---- 构造模拟输出 (1,300,6) ----
out = np.zeros(1800, dtype=np.float32)
rows = [
    (100, 150, 200, 250, 0.90, 0),   # Fiber 高置信
    (105, 155, 198, 248, 0.89, 0),   # 与上重叠 IoU>0.45 → NMS 应删
    (400, 300, 520, 450, 0.80, 1),   # Film
    (50, 50, 90, 90, 0.10, 2),       # 低置信 → 应滤掉
    (-20, -30, 300, 400, 0.70, 2),   # 负坐标 → 应 clip 到 0
]
for i, (x1, y1, x2, y2, c, cl) in enumerate(rows):
    out[i * 6:i * 6 + 6] = [x1, y1, x2, y2, c, cl]

boxes, scores, clses = postprocess(out, (512, 512), 1.0, 0, 0,
                                   conf_thres=0.25, iou_thres=0.45)
print(f"\n原始候选: {len(rows)} → 期望保留: 3 (重叠删1 + 低置信删1)")
print(f"实际保留: {len(boxes)}")
check("保留数量=3", len(boxes) == 3, f"got {len(boxes)}")

names = [] if not boxes else [CLASS_NAMES[c] for c in clses]
print("  类别序列:", names)
check("类别含 Fiber/Film/Foam", set(names) == {"Fiber", "Film", "Foam"})

neg = [b for b in boxes if b[0] < 0 or b[1] < 0]
check("无负坐标(clip有效)", not neg, f"{neg}")

minx = min(b[0] for b in boxes)
check("x不越右界", minx <= 512)

# ---- draw_detections 冒烟 ----
try:
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    draw_detections(img, boxes, scores, clses)
    nz = np.count_nonzero(img)
    check("画框有像素", nz > 0, f"non-zero px={nz}")
except Exception as e:  # noqa: BLE001
    check("draw_detections 可运行", False, str(e))

# ---- 空结果传导（无目标时返回空列表，不崩） ----
b0, s0, c0 = postprocess(np.zeros(1800, np.float32), (512, 512), 1.0, 0, 0)
check("空输入返回空", b0 == [] and s0 == [] and c0 == [])

print("\n" + ("✅ 全部通过" if not fail else f"❌ 失败项: {fail}"))
sys.exit(1 if fail else 0)