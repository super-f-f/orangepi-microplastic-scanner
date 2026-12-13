"""生成跨缝质检图：把缝线两侧各裁一块、放大 2 倍并排，用来肉眼确认
颗粒没被切断、缝线两侧没有亮度台阶。

用法: python tools/make_seam_check.py 拼接图 输出图
"""
import sys

import cv2
import numpy as np

# 缝线位置（与 quantify_seam.py 一致）：帧中心 - 半步距 + k*步距
STEP_X, STEP_Y = 389.4, 390.7
FRAME_CX, FRAME_CY = 640.0, 360.0

CROPS = [
    ("竖缝 x=445 颗粒区", int(FRAME_CX - STEP_X / 2), 380, 200, 150),
    ("竖缝 x=1224 空白区", int(FRAME_CX - STEP_X / 2 + 2 * STEP_X), 1300, 200, 150),
    ("横缝 y=555 板边线", 900, int(FRAME_CY + STEP_Y / 2), 200, 120),
    ("横缝 y=1727 空白区", 700, int(FRAME_CY + STEP_Y / 2 + 3 * STEP_Y), 200, 150),
]


def imread_u(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_u(path, img, quality=95):
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        buf.tofile(path)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else 'C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-21_扫描与拼接/第二组/panorama_v2.jpg'
    dst = sys.argv[2] if len(sys.argv) > 2 else 'C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-21_扫描与拼接/第二组/_check_seams.jpg'
    img = imread_u(src)
    if img is None:
        print("读不了:", src)
        return 2
    h, w = img.shape[:2]
    print("源图 {}x{}".format(w, h))

    tiles = []
    for name, cx, cy, cw, ch in CROPS:
        x0 = max(0, min(cx - cw // 2, w - cw))
        y0 = max(0, min(cy - ch // 2, h - ch))
        crop = img[y0:y0 + ch, x0:x0 + cw]
        big = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_NEAREST)
        cv2.putText(big, name, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        # 标出缝线在裁剪块里的位置
        sx = int(round((cx - x0) * 2))
        sy = int(round((cy - y0) * 2))
        if 0 <= sx < big.shape[1]:
            cv2.line(big, (sx, 0), (sx, big.shape[0]), (0, 0, 255), 1)
        if 0 <= sy < big.shape[0]:
            cv2.line(big, (0, sy), (big.shape[1], sy), (0, 0, 255), 1)
        tiles.append(big)

    hmin = min(t.shape[0] for t in tiles)
    hmax = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 0,
                                cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
    row1 = np.hstack(tiles[:2])
    row2 = np.hstack(tiles[2:])
    out = np.vstack([row1, row2])
    imwrite_u(dst, out)
    print("已输出:", dst, out.shape)
    return 0


if __name__ == "__main__":
    sys.exit(main())
