"""诊断：相邻帧重叠区的亮度比值到底差多少。

增益补偿解出 0.75~1.35 全撞边界，先看原始数据分布 ——
是光照真的差这么多，还是个别边（跨过板外过曝区）把方程组带跑偏了。
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else 'C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-21_扫描与拼接/第二组'


def imread_u(path):
    try:
        return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None


def main():
    with open(os.path.join(ROOT, "scan_session.json"), encoding="utf-8") as f:
        sess = json.load(f)
    frames = {}
    for key, cell in sess["cells"].items():
        name = cell.get("orig") or "grid_r{:02d}_c{:02d}.jpg".format(cell["row"], cell["col"])
        img = imread_u(os.path.join(ROOT, "grids", name))
        if img is not None:
            frames[(int(cell["row"]), int(cell["col"]))] = img
    rows, cols = int(sess["rows"]), int(sess["cols"])

    h, w = frames[(1, 1)].shape[:2]
    print("帧数 {}  尺寸 {}x{}".format(len(frames), w, h))

    # 每帧整幅均值 + 过曝像素比例（板外白区会让均值虚高）
    print("\n每帧整体均值 (B,G,R) 与过曝像素占比:")
    for r in range(1, rows + 1):
        line = []
        for c in range(1, cols + 1):
            img = frames.get((r, c))
            if img is None:
                line.append("  --  ")
                continue
            m = img.reshape(-1, 3).mean(axis=0)
            hot = float((img.max(axis=2) > 248).mean())
            line.append("r{}c{} {:5.1f}/{:4.1f}%".format(r, c, m.mean(), hot * 100))
        print("  " + "  ".join(line))

    # 相邻边重叠区均值比
    print("\n相邻边重叠区亮度比 ma/mb（应接近 1.00）:")
    for kind, pairs in (("H 水平", [("H", (r, c), (r, c + 1)) for r in range(1, rows + 1)
                                   for c in range(1, cols)]),
                        ("V 垂直", [("V", (r, c), (r + 1, c)) for r in range(1, rows)
                                   for c in range(1, cols + 1)])):
        print(" " + kind)
        for k, ka, kb in pairs:
            a, b = frames.get(ka), frames.get(kb)
            if a is None or b is None:
                continue
            # 用名义步距 389/391（实测标定值）
            ix, iy = (389, 0) if k == "H" else (0, 391)
            x0, x1 = max(0, ix), min(w, ix + w)
            y0, y1 = max(0, iy), min(h, iy + h)
            ra = a[y0:y1, x0:x1].reshape(-1, 3).mean(axis=0)
            rb = b[y0 - iy:y1 - iy, x0 - ix:x1 - ix].reshape(-1, 3).mean(axis=0)
            ratio = ra / np.maximum(rb, 1.0)
            print("   {} {}->{}  B{:.3f} G{:.3f} R{:.3f}".format(
                k, ka, kb, ratio[0], ratio[1], ratio[2]))


if __name__ == "__main__":
    main()
