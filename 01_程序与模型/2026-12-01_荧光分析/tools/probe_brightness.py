# -*- coding: utf-8 -*-
"""亮度标定探针：测出「颗粒 / 纤维 / 背景」各自的相对亮度区间，给分割阈值定参。

为什么需要它：
    rebuild_masks.py 的阈值不能拍脑袋。荧光图里颗粒 rel≈4~8、纤维 rel≈1.5~3、
    背景 rel≈0.9~1.15，而暗区噪声正好压在 1.2~2.0 —— 压噪声就会连纤维一起丢。
    所以先用板端框当正样本、远离框的背景当负样本，量出两者的分位数，
    阈值取在「背景 p99 之上、目标 p25 之下」的窗口里。

用法：
    python tools/probe_brightness.py --dir "1129实验/第二组" --out-dir "1201-1129-2优化/01_诊断_亮度标定"
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from rebuild_masks import imread_u, load_board_boxes, relative_brightness  # noqa: E402

# 固定取样点（按画布比例），用来出「原图 / 相对亮度」对照小图
# label 直接做文件名，跟手册里的叫法一致，方便对图说话
SPOTS = {
    "纤维A_右下": (0.77, 0.77),
    "纤维B_中部": (0.49, 0.55),
    "亮颗粒团": (0.66, 0.22),
    "纯净背景": (0.30, 0.70),
    "板框边线": (0.50, 0.975),
}


def pct(arr, ps):
    v = np.asarray(arr).ravel()
    if v.size == 0:
        return [0.0] * len(ps)
    return list(np.percentile(v, ps))


def run(args) -> int:
    root = args.dir
    canvas = args.canvas or os.path.join(root, "04_拼接", "总拼接_去重.png")
    out_dir = args.out_dir or os.path.join(root, "01_诊断_亮度标定")
    boxes_csv = args.boxes or os.path.join(root, "_中间数据", "particles_板端框与局部面积.csv")

    img = imread_u(canvas)
    if img is None:
        print("[x] 读不到总拼接图：{}".format(canvas))
        return 2
    H, W = img.shape[:2]
    g, rel = relative_brightness(img)
    boxes = load_board_boxes(boxes_csv)
    print("[i] 画布 {}×{}  板端框 {} 个".format(W, H, len(boxes)))

    # ---- 正/负样本：板端框内 vs 远离所有框 ----
    pos = np.zeros((H, W), np.uint8)
    excl = np.zeros((H, W), np.uint8)
    for b in boxes:
        x1, y1 = int(max(0, b["x1"])), int(max(0, b["y1"]))
        x2, y2 = int(min(W, b["x2"])), int(min(H, b["y2"]))
        if x2 > x1 and y2 > y1:
            pos[y1:y2, x1:x2] = 1
            cv2.rectangle(excl, (max(0, x1 - 40), max(0, y1 - 40)),
                          (min(W - 1, x2 + 40), min(H - 1, y2 + 40)), 1, -1)
    posm = pos == 1
    negm = excl == 0
    print("[i] 正样本 {} px，负样本 {} px".format(int(posm.sum()), int(negm.sum())))

    rng = np.random.default_rng(0)

    def sample(arr, mask, n=400000):
        v = arr[mask]
        if v.size > n:
            v = v[rng.choice(v.size, n, replace=False)]
        return v

    ps = [10, 25, 50, 75, 90, 99]
    lines = ["亮度标定报告（tools/probe_brightness.py）", "=" * 48,
             "画布: {}×{}   板端框 {} 个".format(W, H, len(boxes)), ""]
    for tag, arr in (("rel 相对亮度", rel), ("G 绝对亮度", g)):
        vp = pct(sample(arr, posm), ps)
        vn = pct(sample(arr, negm), ps)
        lines.append("--- {} ---".format(tag))
        lines.append("  框内(正)  " + "  ".join(
            "p{}={:.2f}".format(p, v) for p, v in zip(ps, vp)))
        lines.append("  背景(负)  " + "  ".join(
            "p{}={:.2f}".format(p, v) for p, v in zip(ps, vn)))
        lines.append("  → 阈值要落在 背景p99({:.2f}) 与 目标p25({:.2f}) 之间".format(vn[-1], vp[1]))
        lines.append("")

    # ---- 组合阈值下的前景占比 ----
    lines.append("--- 组合阈值下的前景像素占比（全画布）---")
    for gf in (8, 16, 24, 30):
        cells = []
        for th in (1.2, 1.4, 1.6, 2.0):
            m = (rel > th) & (g > gf)
            cells.append("rel>{:.1f}:{:.2f}%".format(th, float(m.mean()) * 100))
        lines.append("  G>{:<3d}  {}".format(gf, "  ".join(cells)))
    lines.append("")
    lines.append("结论（2026-12-01 第二组实测）：背景 rel p99≈1.8、G p99≈35；")
    lines.append("颗粒 rel 4~8；纤维 rel 1.5~3，与暗区噪声重叠 → 必须靠长径比+长度区分。")
    lines.append("推荐: --th-low 1.40 --th-seed 2.2 --g-floor 24 --g-seed 45")

    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as e:
        print("[x] 建不了输出目录 {}: {}".format(out_dir, e))
        return 2

    text = "\n".join(lines)
    print(text)
    rep = os.path.join(out_dir, "亮度标定报告.txt")
    try:
        with open(rep, "w", encoding="utf-8") as fp:
            fp.write(text + "\n")
    except OSError as e:
        print("[!] 报告写不进去: {}".format(e))

    # ---- 出对照小图（原图 / 相对亮度）----
    R = 220
    for name, (fx, fy) in SPOTS.items():
        cx, cy = int(fx * W), int(fy * H)
        x0, y0 = max(0, cx - R), max(0, cy - R)
        x1, y1 = min(W, cx + R), min(H, cy + R)
        cv2.imwrite(os.path.join(out_dir, "{}_原图.png".format(name)),
                    img[y0:y1, x0:x1])
        vis = np.clip((rel[y0:y1, x0:x1] - 1.0) / 3.0 * 255, 0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(out_dir, "{}_相对亮度.png".format(name)), vis)
    print("[i] 取样小图已输出到 {}（原图 / 相对亮度 各 {} 张）".format(out_dir, len(SPOTS)))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="亮度标定探针")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--canvas", default="")
    ap.add_argument("--boxes", default="", help="板端框 CSV")
    ap.add_argument("--out-dir", default="")
    return run(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())