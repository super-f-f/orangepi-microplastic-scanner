"""逐帧原生尺度跑模型，再把框/掩膜映射回总图（Voronoi 同规则去重）。

为什么这样做：把总图切块推理会把目标缩小 3 倍以上，模型直接失效；
在原帧 1280×720 上跑，目标尺寸才落在模型能识别的范围。
重叠区按「离帧中心最近的那一帧保留」去重，与拼接的 Voronoi 硬缝一致。

用法:
    py 流程验证/tools/detect_frames_to_canvas.py --dir 1201实拍/可见光-1 \
        --model vis --preproc bgr --conf 0.10
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_ROOT, 'C:/Desktop/gongke/orangepi_2026_0803/01_程序与模型/2026-12-01_荧光分析', "tools"))
import detect_offline as off  # noqa: E402
from detect_grid import detect_board_lines  # noqa: E402

NAMES = {0: "颗粒", 1: "碎片", 2: "纤维"}
COLORS = {0: (255, 176, 96), 1: (120, 200, 120), 2: (160, 140, 240)}


def imread_u(path):
    buf = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None


def safe_int(v, default=0):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def key_of(name):
    body = os.path.splitext(os.path.basename(name))[0]
    try:
        return (safe_int(body.split("_r")[1].split("_")[0], -1),
                safe_int(body.split("_c")[1].split("_")[0], -1))
    except IndexError:
        return (-1, -1)


def imwrite_u(path, img):
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".png", img)
    if ok:
        buf.tofile(path)
    return bool(ok)


def main() -> int:
    ap = argparse.ArgumentParser(description="逐帧模型识别 + 映射回总图")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--src", default="01_原图")
    ap.add_argument("--canvas", default="", help="总图；默认 04_拼接/总图/总拼接_去重.png")
    ap.add_argument("--pos", default="", help="逐帧位置.json")
    ap.add_argument("--out", default="", help="输出目录 06_模型识别")
    ap.add_argument("--model", default="vis", choices=sorted(off.MODELS))
    ap.add_argument("--preproc", default="bgr",
                    choices=["auto", "rgb", "bgr", "gray", "g3", "clahe"])
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--min-mask-px", type=int, default=800, help="掩膜小于此面积丢弃")
    ap.add_argument("--min-fill", type=float, default=0.08,
                    help="掩膜面积/框面积 低于此值丢弃（板框细线的填充率极低）")
    ap.add_argument("--margin-x", type=float, default=0.08,
                    help="左右外圈占比（拼接多出来的留白，板框外无样品）")
    ap.add_argument("--margin-y", type=float, default=0.015,
                    help="上下外圈占比（Y 方向几乎无留白，只能很小）")
    a = ap.parse_args()

    src = os.path.join(a.dir, a.src)
    canvas_p = a.canvas or os.path.join(a.dir, "04_拼接", "总图", "总拼接_去重.png")
    pos_p = a.pos or os.path.join(a.dir, "04_拼接", "逐帧位置.json")
    out = a.out or os.path.join(a.dir, "06_模型识别")
    pano = imread_u(canvas_p)
    if pano is None:
        print("[x] 读不到总图:", canvas_p)
        return 2
    try:
        with open(pos_p, encoding="utf-8") as fp:
            meta = json.load(fp)
    except (OSError, ValueError) as exc:
        print("[x] 读不到逐帧位置:", exc)
        return 2
    pos = {tuple(safe_int(x) for x in k[1:].replace("c", " ").split()): tuple(v)
           for k, v in meta["pos"].items()}
    ox = min(v[0] for v in pos.values())
    oy = min(v[1] for v in pos.values())
    fw2 = meta["frame_size"][0] / 2.0
    fh2 = meta["frame_size"][1] / 2.0

    def frame_center(k):
        """该帧在总图坐标系里的中心点（Voronoi 去重的依据）。"""
        px, py = pos[k]
        return (px - ox + fw2, py - oy + fh2)

    try:
        os.makedirs(out, exist_ok=True)
    except OSError as exc:
        print("[x] 建不了输出目录:", exc)
        return 2

    files = sorted(glob.glob(os.path.join(src, "grid_r??_c??.jpg")))
    if not files:
        print("[x] 没有原图:", src)
        return 2
    sess = ort.InferenceSession(off.MODELS[a.model], providers=["CPUExecutionProvider"])
    print("[i] 模型 {}  预处理 {}  conf={}  共 {} 帧".format(
        os.path.basename(off.MODELS[a.model]), a.preproc, a.conf, len(files)))

    H, W = pano.shape[:2]
    # 板框位置：落在框线附近的检出基本是亮线伪目标，直接剔除
    _rb, _cb, bdiag = detect_board_lines(pano)
    band = 0.0
    brect = None
    row_bands = bdiag.get("row_bands", [])
    col_bands = bdiag.get("col_bands", [])
    if len(row_bands) >= 2 and len(col_bands) >= 2:
        brect = (float(col_bands[0][0]), float(row_bands[0][0]),
                 float(col_bands[-1][1]), float(row_bands[-1][1]))
        band = 0.015 * max(brect[2] - brect[0], brect[3] - brect[1])
        print("[i] 板框 {}  框线剔除带 ±{:.0f}px".format(
            tuple(int(v) for v in brect), band))

    def hits_frame(x1, y1, x2, y2):
        """框是否压在板框线上。"""
        if not brect:
            return False
        for line in (brect[0], brect[2]):
            if x1 < line + band and x2 > line - band:
                return True
        for line in (brect[1], brect[3]):
            if y1 < line + band and y2 > line - band:
                return True
        return False

    mask_png = np.zeros((H, W), np.uint8)
    keep = []
    dropped_frame = dropped_margin = 0
    for f in files:
        body = os.path.splitext(os.path.basename(f))[0]
        r, c = key_of(body)
        if (r, c) not in pos:
            print("  [!] 位置缺失，跳过", body)
            continue
        img = imread_u(f)
        if img is None:
            continue
        dets = off.run(img, sess, a.conf, a.iou, a.preproc)
        fx, fy = pos[(r, c)]
        n_kept = 0
        for cls, sc, bx, mk in dets:
            area = int(mk.sum())
            if area < a.min_mask_px:
                continue
            box_area = max(1.0, (bx[2] - bx[0]) * (bx[3] - bx[1]))
            if area / box_area < a.min_fill:
                continue
            cx_f, cy_f = (bx[0] + bx[2]) / 2.0, (bx[1] + bx[3]) / 2.0
            cx_c, cy_c = cx_f + fx - ox, cy_f + fy - oy
            # Voronoi 去重：该像素只归“中心最近”的那一帧（与拼接硬缝同规则）
            owner = min(pos, key=lambda k: (cx_c - frame_center(k)[0]) ** 2
                        + (cy_c - frame_center(k)[1]) ** 2)
            if owner != (r, c):
                continue
            if hits_frame(bx[0] + fx - ox, bx[1] + fy - oy, bx[2] + fx - ox, bx[3] + fy - oy):
                dropped_frame += 1
                continue
            x1c, y1c = bx[0] + fx - ox, bx[1] + fy - oy
            x2c, y2c = bx[2] + fx - ox, bx[3] + fy - oy
            if (x1c < W * a.margin_x or x2c > W * (1 - a.margin_x)
                    or y1c < H * a.margin_y or y2c > H * (1 - a.margin_y)):
                dropped_margin += 1
                continue
            keep.append((r, c, cls, float(sc), bx, (fx, fy), area, mk))
            n_kept += 1
        print("  {:<13} 检出 {:2d} 保留 {}".format(body, len(dets), n_kept))

    print("[i] 去重后保留 {} 个（板框线剔 {}、外圈剔 {}）".format(
        len(keep), dropped_frame, dropped_margin))
    if not keep:
        print("[!] 没有保留任何目标")
        return 0

    overlay = pano.copy()
    tint = np.zeros_like(pano)
    # 每像素归属哪一帧（与拼接 Voronoi 硬缝一致），用来裁掉重叠区里非本帧的掩膜
    owner = np.zeros((H, W), np.int16)
    best_d = np.full((H, W), np.inf, np.float32)
    keys = list(pos)
    for idx, k in enumerate(keys):
        fcx, fcy = frame_center(k)
        yy = np.arange(H, dtype=np.float32)[:, None] - fcy
        xx = np.arange(W, dtype=np.float32)[None, :] - fcx
        d = xx * xx + yy * yy
        m = d < best_d
        best_d[m] = d[m]
        owner[m] = idx
    idx_of = {k: i for i, k in enumerate(keys)}
    for r, c, cls, sc, bx, (fx, fy), area, mk in keep:
        # mk 是整帧尺寸的掩膜，必须按帧原点贴，不能按框角贴
        y0, x0 = int(round(fy - oy)), int(round(fx - ox))
        mh, mw = mk.shape[:2]
        ys, xs = max(0, y0), max(0, x0)
        ye, xe = min(H, y0 + mh), min(W, x0 + mw)
        if ye <= ys or xe <= xs:
            continue
        sub = mk[ys - y0:ye - y0, xs - x0:xe - x0]
        mine = owner[ys:ye, xs:xe] == idx_of[(r, c)]
        m2 = sub & mine
        mask_png[ys:ye, xs:xe][m2] = 255
        t = tint[ys:ye, xs:xe]
        t[m2] = COLORS.get(cls, (255, 255, 255))
    overlay = cv2.addWeighted(tint, 0.55, overlay, 0.45, 0)
    rows = []
    for i, (r, c, cls, sc, bx, (fx, fy), area, _mk) in enumerate(keep, 1):
        x1, y1 = int(round(bx[0] + fx - ox)), int(round(bx[1] + fy - oy))
        x2, y2 = int(round(bx[2] + fx - ox)), int(round(bx[3] + fy - oy))
        col = COLORS.get(cls, (255, 255, 255))
        cv2.rectangle(overlay, (x1, y1), (x2, y2), col, 3)
        cv2.putText(overlay, "{} {:.2f}".format(NAMES.get(cls, cls), sc),
                    (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
        rows.append([i, NAMES.get(cls, cls), round(sc, 3), "r{:02d}c{:02d}".format(r, c),
                     x1, y1, x2, y2, x2 - x1, y2 - y1, area])
    cv2.putText(overlay, "n=%d" % len(keep), (12, 34), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (255, 255, 255), 2, cv2.LINE_AA)
    imwrite_u(os.path.join(out, "总图_模型框.png"), overlay)
    imwrite_u(os.path.join(out, "总图_模型掩膜.png"), mask_png)
    imwrite_u(os.path.join(out, "总图_模型框_掩膜区.png"), mask_png)
    try:
        with open(os.path.join(out, "总图_模型框.csv"), "w", newline="", encoding="utf-8-sig") as fp:
            wr = csv.writer(fp)
            wr.writerow(["id", "类别", "置信度", "来源帧", "x1", "y1", "x2", "y2",
                         "宽", "高", "掩膜面积px"])
            wr.writerows(rows)
    except OSError as exc:
        print("[!] CSV 写失败:", exc)
    cnt = {v: sum(1 for k in rows if k[1] == v) for v in NAMES.values()}
    print("[i] 分类: " + "  ".join("{} {}".format(k, v) for k, v in cnt.items()))
    print("[i] 输出 →", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())