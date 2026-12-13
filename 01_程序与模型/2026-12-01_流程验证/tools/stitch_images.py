"""只用原图拼接（不依赖任何识别 JSON），输出总图 + 逐帧位置.json。

为什么单独一个：现有 stitch_points.py 先读 grid_r*.json 才能取点集；
当批次没有（或不可信的）识别结果时，直接走 GridStitcher 的 SIFT 全局平差。

用法:
    py 流程验证/tools/stitch_images.py --dir 1201实拍/可见光-1
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_ROOT, 'C:/Desktop/gongke/orangepi_2026_0803/01_程序与模型/2026-12-01_荧光分析', "tools"))
from stitch_v2 import GridStitcher  # noqa: E402
from stitch_points import compose_with_pos, draw_overlay  # noqa: E402


def imread_u(path):
    buf = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None


def imwrite_u(path, img):
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".png", img)
    if ok:
        buf.tofile(path)
    return bool(ok)


def key_of(path):
    body = os.path.splitext(os.path.basename(path))[0]
    return int(body.split("_r")[1].split("_")[0]), int(body.split("_c")[1].split("_")[0])


def main() -> int:
    ap = argparse.ArgumentParser(description="纯原图 SIFT 拼接")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--src", default="01_原图", help="原图子目录")
    ap.add_argument("--session", default="", help="scan_session.json 路径（取步距）")
    ap.add_argument("--pitch", type=float, default=5.0)
    ap.add_argument("--blend", default="voronoi", choices=["voronoi", "soft", "weighted"])
    a = ap.parse_args()

    src = os.path.join(a.dir, a.src)
    files = sorted(glob.glob(os.path.join(src, "grid_r??_c??.jpg")))
    if not files:
        print("[x] 没找到原图:", src)
        return 2
    frames = {}
    for f in files:
        img = imread_u(f)
        if img is None:
            print("[!] 读不出", os.path.basename(f))
            continue
        frames[key_of(f)] = img
    rows = max(k[0] for k in frames)
    cols = max(k[1] for k in frames)
    h, w = next(iter(frames.values())).shape[:2]

    sess_p = a.session or os.path.join(src, "scan_session.json")
    pitch = a.pitch
    if os.path.isfile(sess_p):
        try:
            with open(sess_p, encoding="utf-8") as fp:
                pitch = float(json.load(fp).get("pitch_mm", pitch))
        except (OSError, ValueError):
            pass
    print("[i] {} 帧 {}×{} 单帧 {}×{} 步距 {:g}mm".format(len(frames), rows, cols, w, h, pitch))

    st = GridStitcher(frames, pitch, cols, rows)
    st.build_edges()
    n_sift = sum(1 for e in st.edges if e[6] == "SIFT")
    st.solve()
    print("[i] SIFT 采信边 {}/{}  RMS {}px".format(
        n_sift, len(st.edges), "-" if st.rms != st.rms else round(st.rms, 2)))
    for e in st.edges:
        print("   {} {}→{} dx={:8.1f} dy={:8.1f} 内点{:3d} {}".format(
            e[0], e[1], e[2], e[3], e[4], e[5], e[6]))

    canvas = st.compose(mode=a.blend)
    out_dir = os.path.join(a.dir, "04_拼接")
    tot = os.path.join(out_dir, "总图")
    row_dir = os.path.join(out_dir, "逐行")
    for d in (tot, row_dir):
        try:
            os.makedirs(d, exist_ok=True)
        except OSError as exc:
            print("[x] 建不了输出目录 {}: {}".format(d, exc))
            return 2
    imwrite_u(os.path.join(tot, "总拼接_去重.png"), canvas)
    xs = [st.pos[k][0] for k in st.keys]
    ys = [st.pos[k][1] for k in st.keys]
    ux = float(np.median([st.pos[(r, c + 1)][0] - st.pos[(r, c)][0]
                          for r in range(1, rows + 1) for c in range(1, cols)]))
    vy = float(np.median([st.pos[(r + 1, c)][1] - st.pos[(r, c)][1]
                          for r in range(1, rows) for c in range(1, cols + 1)]))
    meta = {
        "method": "sift-images-only",
        "lattice": {"ux": ux, "uy": float(np.median([st.pos[(r, c + 1)][1] - st.pos[(r, c)][1]
                                                    for r in range(1, rows + 1) for c in range(1, cols)])),
                    "vx": float(np.median([st.pos[(r + 1, c)][0] - st.pos[(r, c)][0]
                                           for r in range(1, rows) for c in range(1, cols + 1)])),
                    "vy": vy},
        "pitch_mm": pitch, "deskew_deg": 0.0,
        "rows": rows, "cols": cols, "frame_size": [w, h],
        "pos": {"r{:02d}c{:02d}".format(k[0], k[1]): list(v) for k, v in st.pos.items()},
        "canvas": [canvas.shape[1], canvas.shape[0]],
        "origin": [min(xs), min(ys)],
    }
    try:
        with open(os.path.join(out_dir, "逐帧位置.json"), "w", encoding="utf-8") as fp:
            json.dump(meta, fp, ensure_ascii=False, indent=1)
    except OSError as exc:
        print("[!] 逐帧位置写失败: {}".format(exc))
        return 2
    print("[i] 总图 {}×{} → {}".format(canvas.shape[1], canvas.shape[0],
                                     os.path.join(tot, "总拼接_去重.png")))

    # ---- 逐行拼接（先一行一行拼成条，再合总图）----
    pxmm = ((ux + vy) / 2.0) / pitch
    for r in range(1, rows + 1):
        sub = {k: frames[k] for k in frames if k[0] == r}
        if not sub:
            continue
        sub_pos = {k: st.pos[k] for k in sub}
        _st, row_canvas = compose_with_pos(sub, sub_pos, cols, 1, (pxmm, pxmm))
        imwrite_u(os.path.join(row_dir, "r{:02d}_逐行_去重.png".format(r)), row_canvas)
        imwrite_u(os.path.join(row_dir, "r{:02d}_逐行_坐标.png".format(r)),
                  draw_overlay(row_canvas, sub, sub_pos))
        print("[i] 逐行 r{:02d}: {}×{}".format(r, row_canvas.shape[1], row_canvas.shape[0]))
    imwrite_u(os.path.join(tot, "总拼接_坐标.png"), draw_overlay(canvas, frames, st.pos))
    print("[i] 步距 ux={:.1f} vy={:.1f}；逐帧位置.json 已写".format(ux, vy))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())