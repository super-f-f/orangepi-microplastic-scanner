# -*- coding: utf-8 -*-
"""把 particles.csv 的框画到已拼好的总图上，并给每个掩膜编上号。

用途：04_拼接 里的
    总拼接_识别框.png            只画框 + 编号（无损 PNG）
    总拼接_识别框_掩膜编号.png   框 + 黄色掩膜轮廓 + 编号（编号即 particles.csv 的 id）
    局部放大_掩膜编号.jpg        自动挑颗粒最密的一块放大，用来核对编号是否对得上

编号口径：编号 == particles.csv 的 id 列，一一对应，不重新编号。
    颜色：绿=正常（suspect=0）  橙=尺寸可疑（suspect=1）  灰=掩膜为空/噪声（suspect=2）

前提：总图与 CSV 必须是同一套步距/位置（board_results.py 用 04_拼接/逐帧位置.json
      钉成与 stitch_points.py 一致，否则靠右/靠下会偏几十像素）。

用法：
    python tools/mark_boxes.py --dir "1129实验/第四组"
    python tools/mark_boxes.py --dir <批次> --panorama <总图.png> --csv <particles.csv>
"""

from __future__ import annotations

import argparse
import csv
import os

import cv2
import numpy as np

COLOR_OK = (0, 255, 0)  # 正常：绿
COLOR_SUSPECT = (0, 140, 255)  # 尺寸可疑（成片荧光）：橙
COLOR_EMPTY = (90, 90, 90)  # 掩膜为空（框住亮线/背景）：灰
COLOR_LABEL = (255, 255, 255)  # 编号：白字 + 黑描边，任何底色都读得清
MASK_COLOR = (0, 215, 255)  # 掩膜轮廓：黄


def imread_u(path):
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None


def imwrite_u(path, img):
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".png", img)
    if not ok:
        return False
    buf.tofile(path)
    return True


def draw_number(img, text, x, y, scale, thickness=1):
    """黑描边 + 白字，放大后仍然锐利（不用旋转，编号统一水平读）。"""
    cv2.putText(
        img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA
    )
    cv2.putText(
        img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, COLOR_LABEL, thickness, cv2.LINE_AA
    )


def load_rows(csv_path):
    rows = []
    with open(csv_path, encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            try:
                bb = tuple(int(float(row[k])) for k in ("x1", "y1", "x2", "y2"))
                pid = int(row.get("id") or len(rows) + 1)
                suspect = int(float(row.get("suspect") or 0))
            except (KeyError, ValueError, TypeError):
                continue
            rows.append((pid, bb, suspect))
    return rows


def pick_dense_window(rows, w, h, win_w, win_h):
    """挑一个颗粒最密的窗口（只看正常框），给局部放大图定位。"""
    pts = np.array([[r[1][0], r[1][1]] for r in rows if r[2] == 0], dtype=np.float64)
    if len(pts) == 0:
        pts = np.array([[r[1][0], r[1][1]] for r in rows], dtype=np.float64)
    if len(pts) == 0:
        return 0, 0
    # 用网格直方图代替两两距离，几千个框也不慢
    nx = max(1, w // win_w)
    ny = max(1, h // win_h)
    gx = np.clip(pts[:, 0] // win_w, 0, nx - 1).astype(np.int64)
    gy = np.clip(pts[:, 1] // win_h, 0, ny - 1).astype(np.int64)
    acc: dict[tuple[int, int], int] = {}
    for a, b in zip(gx.tolist(), gy.tolist()):
        acc[(int(a), int(b))] = acc.get((int(a), int(b)), 0) + 1
    best = max(acc.items(), key=lambda kv: kv[1])[0]
    x0 = int(min(max(0, best[0] * win_w + win_w // 4), max(0, w - win_w)))
    y0 = int(min(max(0, best[1] * win_h + win_h // 4), max(0, h - win_h)))
    return x0, y0


def main() -> int:
    ap = argparse.ArgumentParser(description="在总图上画检出框 + 掩膜编号")
    ap.add_argument("--dir", required=True, help="批次目录")
    ap.add_argument("--panorama", default="", help="总图，默认 <批次>/04_拼接/总拼接_去重.png")
    ap.add_argument(
        "--mask", default="", help="带掩膜的图，默认 <批次>/04_拼接/总拼接_识别框_黄色掩膜.png"
    )
    ap.add_argument("--csv", default="", help="颗粒表，默认 <批次>/05_结果表/particles.csv")
    ap.add_argument("--out", default="", help="只画框+编号的输出，默认 04_拼接/总拼接_识别框.png")
    ap.add_argument(
        "--out-mask", default="", help="框+掩膜+编号，默认 04_拼接/总拼接_识别框_掩膜编号.png"
    )
    ap.add_argument("--thickness", type=int, default=2)
    ap.add_argument("--font-scale", type=float, default=0.0, help="编号字号，0=按图宽自适应")
    ap.add_argument("--no-label", action="store_true", help="不标编号（退回纯框版）")
    args = ap.parse_args()

    pano_path = args.panorama or os.path.join(args.dir, "04_拼接", "总拼接_去重.png")
    csv_path = args.csv or os.path.join(args.dir, "05_结果表", "particles.csv")
    mask_path = args.mask or os.path.join(args.dir, "04_拼接", "总拼接_识别框_黄色掩膜.png")
    out_path = args.out or os.path.join(args.dir, "04_拼接", "总拼接_识别框.png")
    out_mask_path = args.out_mask or os.path.join(args.dir, "04_拼接", "总拼接_识别框_掩膜编号.png")

    canvas = imread_u(pano_path)
    if canvas is None:
        print("总图读不到:", pano_path)
        return 2
    try:
        rows = load_rows(csv_path)
    except OSError as exc:
        print("颗粒表读不到 {}：{}".format(csv_path, exc))
        return 4
    if not rows:
        print("颗粒表里没有可用框:", csv_path)
        return 4

    h, w = canvas.shape[:2]
    scale = args.font_scale if args.font_scale > 0 else max(0.7, w / 9000.0)
    thick = max(1, int(round(scale * 1.6)))

    def paint(img):
        n = 0
        for pid, (x1, y1, x2, y2), suspect in rows:
            color = COLOR_EMPTY if suspect == 2 else (COLOR_SUSPECT if suspect == 1 else COLOR_OK)
            x1, y1 = max(0, min(x1, w - 1)), max(0, min(y1, h - 1))
            x2, y2 = max(0, min(x2, w - 1)), max(0, min(y2, h - 1))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            cv2.rectangle(img, (x1, y1), (x2, y2), color, args.thickness)
            if not args.no_label:
                # 编号贴在框左上角（框太靠上就挪到框内），不压颗粒主体
                tx = x1 + max(4, int((x2 - x1) * 0.05))
                ty = y1 - max(6, int(10 * scale))
                if ty < int(24 * scale):
                    ty = min(y2 - 4, y1 + int(26 * scale))
                draw_number(img, str(pid), tx, ty, scale, thick)
            n += 1
        return n

    base = canvas.copy()
    n_draw = paint(base)
    if not imwrite_u(out_path, base):
        print("写不出去:", out_path)
        return 3
    print("已画 {} 个框（带编号）→ {}  ({}x{})".format(n_draw, out_path, w, h))

    # 框 + 掩膜 + 编号：在 board_results 出的掩膜图上重新叠编号，保持掩膜轮廓原样
    mask_img = imread_u(mask_path)
    if mask_img is not None and mask_img.shape[:2] == (h, w):
        top = mask_img.copy()
        paint(top)
        if imwrite_u(out_mask_path, top):
            print("已画 {} 个框（掩膜+编号）→ {}".format(n_draw, out_mask_path))
            # 局部放大：挑最密的一块，方便核对编号与颗粒对不对得上
            win_w, win_h = 1400, 1000
            x0, y0 = pick_dense_window(rows, w, h, win_w, win_h)
            crop = top[y0 : y0 + win_h, x0 : x0 + win_w]
            if crop.size:
                zoom = os.path.join(args.dir, "04_拼接", "局部放大_掩膜编号.jpg")
                ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                if ok:
                    buf.tofile(zoom)
                    print("局部放大 → {}（左上角 {},{}）".format(zoom, x0, y0))
        else:
            print("掩膜编号图写不出去:", out_mask_path)
    else:
        print("没有可用的掩膜图（{}），只出纯框+编号版".format(mask_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
