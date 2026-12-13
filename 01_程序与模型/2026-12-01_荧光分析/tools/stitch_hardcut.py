# -*- coding: utf-8 -*-
"""硬切基底拼接（用户思路版）—— 每帧裁掉与下一帧重叠的右/下侧，只留唯一基底，
按实测格距平铺成行，再行拼全局。与羽化版互为对照。

流程（对应用户口述）：
    1. SIFT 配准实测 step_x/step_y（格线在相机侧不动，不能当锚点，必须用颗粒）
    2. 每帧亮度归一（中心区域均值对齐），消除帧间光照漂移
    3. 第 c 帧裁掉右侧 overlap_x 像素（与 c+1 帧重复部分）→ 基底；末列留全幅
       第 r 帧裁掉下侧 overlap_y 像素 → 末行留全幅
    4. 基底按 ((c-1)*step_x, (r-1)*step_y) 平铺 → 行长条 → 全局
    5. --flip180：按用户方位（r1c1=右下、r4c4=左上）翻转输出

用法：
    python tools/stitch_hardcut.py --dir 1121-26/grids_flat --out 1121-26/panorama_hardcut.jpg --flip180
"""

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stitch_dedup import load_frames, measure_steps  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):
    pass


def main():
    ap = argparse.ArgumentParser(description="硬切基底拼接")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", default="panorama_hardcut.jpg")
    ap.add_argument("--step-x", type=float, default=None)
    ap.add_argument("--step-y", type=float, default=None)
    ap.add_argument("--flip180", action="store_true", help="r1c1 放右下、r4c4 放左上")
    ap.add_argument("--no-norm", action="store_true", help="不做帧间亮度归一")
    ap.add_argument("--quality", type=int, default=92)
    args = ap.parse_args()

    frames = load_frames(args.dir)
    if not frames:
        sys.exit("目录里没有 grid_rXX_cYY.jpg")
    th, tw = next(iter(frames.values())).shape[:2]
    rows = max(r for r, c in frames)
    cols = max(c for r, c in frames)

    if args.step_x is None or args.step_y is None:
        sx, sy, log = measure_steps(frames, th, tw)
        step_x = args.step_x or sx
        step_y = args.step_y or sy
    else:
        step_x, step_y = args.step_x, args.step_y
        log = []
    keep_w = int(round(step_x))
    keep_h = int(round(step_y))
    print("实测格距 step_x=%.1f step_y=%.1f → 基底 %dx%d px" % (step_x, step_y, keep_w, keep_h))
    print("裁掉重叠: 右 %d px / 下 %d px" % (tw - keep_w, th - keep_h))

    # 帧间亮度归一：中心区域均值对齐到中位数
    if not args.no_norm:
        means = {
            k: f[th // 4 : th * 3 // 4, tw // 4 : tw * 3 // 4].mean() for k, f in frames.items()
        }
        gm = float(np.median(list(means.values())))
        frames = {
            k: np.clip(f * (gm / m), 0, 255)
            for k, (f, m) in ((k, (f, means[k])) for k, f in frames.items())
        }
        print(
            "亮度归一目标 %.1f（各帧 %.1f~%.1f）" % (gm, min(means.values()), max(means.values()))
        )

    cw = (cols - 1) * keep_w + tw
    ch = (rows - 1) * keep_h + th
    canvas = np.zeros((ch, cw, 3), np.uint8)
    for (r, c), img in frames.items():
        kw = tw if c == cols else keep_w
        kh = th if r == rows else keep_h
        x0 = (c - 1) * keep_w
        y0 = (r - 1) * keep_h
        canvas[y0 : y0 + kh, x0 : x0 + kw] = img[:kh, :kw].astype(np.uint8)

    if args.flip180:
        canvas = canvas[::-1, ::-1]
        print("方位翻转 180°：r1c1→右下，r4c4→左上")

    cv2.imwrite(args.out, canvas, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
    print("已写 {} ({}x{})".format(args.out, canvas.shape[1], canvas.shape[0]))

    base = os.path.splitext(args.out)[0]
    report = [
        "硬切基底拼接报告",
        "帧数 {}  帧尺寸 {}x{}".format(len(frames), tw, th),
        "实测格距 step_x=%.1f step_y=%.1f" % (step_x, step_y),
        "基底 {}x{} px，裁掉右侧重复 {} px / 下侧重复 {} px".format(
            keep_w, keep_h, tw - keep_w, th - keep_h
        ),
        "亮度归一: {}".format("关" if args.no_norm else "开"),
        "方位: {}".format("r1c1右下/r4c4左上" if args.flip180 else "r1c1左上"),
        "画布 {}x{}".format(canvas.shape[1], canvas.shape[0]),
        "",
        "配准明细:",
    ] + log
    try:
        with open(base + "_report.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(report) + "\n")
    except OSError as exc:
        print("报告写不进去（{}）".format(exc))


if __name__ == "__main__":
    main()
