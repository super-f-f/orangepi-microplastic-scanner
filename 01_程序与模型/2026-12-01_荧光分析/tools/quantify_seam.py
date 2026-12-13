"""量化拼接图的缝线亮度跳变 —— 用来客观比较不同融合方案，而不是靠肉眼。

Voronoi 硬缝的缝线位置 = 相邻两帧中心连线的中垂线：
  竖向缝（相邻列之间）在 x = k * step_x + step_x/2
  横向缝（相邻行之间）在 y = k * step_y + step_y/2
在每条缝两侧各取 STRIP 像素宽的条带求均值，差值就是跳变幅度。
同时给出「方块内部」的亮度标准差作对照：跳变应当明显小于方块内起伏才算好。
"""
import json
import os
import sys

import cv2
import numpy as np

STEP_X = 389.4
STEP_Y = 390.7
STRIP = 6          # 缝线一侧取多宽
HALF_LEN = 120     # 沿缝线方向取多长（避开画布边缘）
FRAME_CX = 640.0   # 帧中心在画布上的起点：第 1 帧锚定在 (0,0)，所以中心是 (640,360)
FRAME_CY = 360.0


def imread_u(path):
    try:
        return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None


def seam_jumps(img, step_x=STEP_X, step_y=STEP_Y):
    """返回 (竖向缝跳变列表, 横向缝跳变列表)，单位是灰度级。"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = g.shape
    vx = []
    x = FRAME_CX - step_x / 2.0
    while x + STRIP + HALF_LEN < w:
        x0 = int(round(x))
        left = g[HALF_LEN:h - HALF_LEN, x0 - STRIP:x0]
        right = g[HALF_LEN:h - HALF_LEN, x0:x0 + STRIP]
        if left.size and right.size:
            vx.append(abs(float(left.mean()) - float(right.mean())))
        x += step_x
    vy = []
    y = FRAME_CY - step_y / 2.0
    while y + STRIP + HALF_LEN < h:
        y0 = int(round(y))
        top = g[y0 - STRIP:y0, HALF_LEN:w - HALF_LEN]
        bot = g[y0:y0 + STRIP, HALF_LEN:w - HALF_LEN]
        if top.size and bot.size:
            vy.append(abs(float(top.mean()) - float(bot.mean())))
        y += step_y
    return vx, vy


def block_std(img, step_x=STEP_X, step_y=STEP_Y):
    """一个 Voronoi 方块内部（取中心 200×200）的灰度标准差，作为“块内起伏”参照。"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = g.shape
    vals = []
    for r in range(2):
        for c in range(2):
            cx = int(step_x * (c + 1))
            cy = int(step_y * (r + 1))
            if cy + 100 < h and cx + 100 < w:
                vals.append(float(g[cy - 100:cy + 100, cx - 100:cx + 100].std()))
    return vals


SEAM_LAG = 30       # 缝线一侧拟合梯度时取的窗宽


def gradient_jump(img, step_x=STEP_X, step_y=STEP_Y):
    """量缝线处的**梯度突变**（V 形折转）—— 这才是人眼看到“棋格”的真正原因。

    亮度跳变实测只有 0.2~0.4 灰阶，肉眼看不到；但左块向右变暗、右块向右变亮时，
    缝线处形成一个折点，人眼对这种二阶不连续极敏感。
    对每条缝取两侧各 SEAM_LAG 像素的一维亮度剖面、各自线性拟合，
    斜率差（灰度每像素）就是折转幅度。
    """
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = g.shape
    vx, vy = [], []
    xx = np.arange(SEAM_LAG, dtype=np.float32)
    x = FRAME_CX - step_x / 2.0
    while x + SEAM_LAG + HALF_LEN < w:
        c = int(round(x))
        prof = g[HALF_LEN:h - HALF_LEN, c - SEAM_LAG:c + SEAM_LAG].mean(axis=0)
        if prof.size == 2 * SEAM_LAG:
            sl = np.polyfit(xx, prof[:SEAM_LAG], 1)[0]
            sr = np.polyfit(xx, prof[SEAM_LAG:], 1)[0]
            vx.append(abs(float(sl - sr)))
        x += step_x
    y = FRAME_CY - step_y / 2.0
    while y + SEAM_LAG + HALF_LEN < h:
        c = int(round(y))
        prof = g[c - SEAM_LAG:c + SEAM_LAG, HALF_LEN:w - HALF_LEN].mean(axis=1)
        if prof.size == 2 * SEAM_LAG:
            st = np.polyfit(xx, prof[:SEAM_LAG], 1)[0]
            sb = np.polyfit(xx, prof[SEAM_LAG:], 1)[0]
            vy.append(abs(float(st - sb)))
        y += step_y
    return vx, vy


def main():
    paths = sys.argv[1:]
    if not paths:
        print("用法: python tools/quantify_seam.py 图1 图2 ...")
        return 2
    print("{:<26} {:>8} {:>8} {:>8} {:>8}   {:>9} {:>9}".format(
        "图", "竖缝均値", "竖缝最大", "横缝均値", "横缝最大", "竖梯度差", "横梯度差"))
    for p in paths:
        img = imread_u(p)
        if img is None:
            print("{:<26} 读不了".format(os.path.basename(p)))
            continue
        vx, vy = seam_jumps(img)
        gx, gy = gradient_jump(img)
        print("{:<26} {:8.2f} {:8.2f} {:8.2f} {:8.2f}   {:9.4f} {:9.4f}".format(
            os.path.basename(p),
            np.mean(vx) if vx else float("nan"), max(vx) if vx else float("nan"),
            np.mean(vy) if vy else float("nan"), max(vy) if vy else float("nan"),
            np.mean(gx) if gx else float("nan"), np.mean(gy) if gy else float("nan")))

    # 对照：块内起伏
    img = imread_u(paths[0])
    if img is not None:
        print("\n参考：块内灰度标准差 =", np.round(block_std(img), 2))


if __name__ == "__main__":
    sys.exit(main())
