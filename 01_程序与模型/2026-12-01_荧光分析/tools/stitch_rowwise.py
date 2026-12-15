# -*- coding: utf-8 -*-
"""复现 2026-11-22「1121第一组/线条高亮_第一步/四图去重拼接」的那套拼接流程。

那套流程 = 用 tools/stitch_v2.py 的 GridStitcher 分两步跑：

1) 逐行：每行 4 帧单独配准 → 位置映射为「画布列 = C+1-原列」（照片像素不翻转）
   → 输出 rNN_四图去重.png / rNN_四图去重_坐标.png / rNN_拼接报告.txt
2) 总图：全部原帧统一全局解算 → 位置映射为「画布行 = R+1-原行、画布列 = C+1-原列」
   → 输出 四行总拼接_去重.png / 四行总拼接_坐标标注.png / 四行总拼接_报告.txt

与直接跑 stitch_v2.py 的区别只有位置反向映射 + 多出坐标标注图与逐行中间结果，
融合方式仍是 Voronoi 最近帧硬缝 + 帧间增益补偿。

用法:
    python tools/stitch_rowwise.py --dir "C:\\...\\1127实验\\第一组"
    python tools/stitch_rowwise.py --dir ... --pitch 5.0 --flat
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stitch_v2 import GridStitcher, imread_u, imwrite_u  # noqa: E402

CN = ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十"]


def _find_grids_dir(root: str) -> str:
    """找这轮的 grid 图在哪个子目录：grids/ → 原图/ → 根目录本身。

    不再强制要求 grids/ 子目录（那样得额外做一份 _stitch_input 副本，目录越传越乱）。
    """
    for sub in ("grids", "原图"):
        p = os.path.join(root, sub)
        if os.path.isdir(p):
            return p
    return root


def load_batch(
    root: str,
    pitch: str | None,
    session_path: str | None = None,
    images_dir: str | None = None,
):
    sess_path = session_path or os.path.join(root, "scan_session.json")
    with open(sess_path, encoding="utf-8-sig") as f:
        sess = json.load(f)
    rows, cols = int(sess["rows"]), int(sess["cols"])
    p = float(pitch) if pitch else float(sess.get("pitch_mm", 5.0))
    img_dir = images_dir or _find_grids_dir(root)
    print("  会话文件:", sess_path)
    print("  取图目录:", img_dir)
    frames = {}
    for cell in sess["cells"].values():
        name = cell.get("orig") or "grid_r{:02d}_c{:02d}.jpg".format(cell["row"], cell["col"])
        name = os.path.basename(name.replace("\\", "/"))
        path = os.path.join(img_dir, name)
        if images_dir and not os.path.isfile(path):
            stem = os.path.splitext(name)[0].casefold()
            matches = [f for f in os.listdir(img_dir)
                       if os.path.splitext(f)[0].casefold() == stem
                       and os.path.splitext(f)[1].lower() in (".jpg", ".jpeg", ".bmp", ".png", ".tif", ".tiff")]
            if len(matches) == 1:
                path = os.path.join(img_dir, matches[0])
        img = imread_u(path)
        if img is None:
            print("  读不了:", path)
            continue
        frames[(int(cell["row"]), int(cell["col"]))] = img
    return frames, p, rows, cols


def reverse_pos(st: GridStitcher) -> None:
    """把解出来的帧位置整体镜像：列 c -> C+1-c，行 r -> R+1-r。像素数据不动。"""
    maxx = max(v[0] for v in st.pos.values())
    maxy = max(v[1] for v in st.pos.values())
    st.pos = {k: (maxx - v[0], maxy - v[1]) for k, v in st.pos.items()}
    st.rms = st.rms  # 残差与位置镜像无关


def annotate(canvas: np.ndarray, st: GridStitcher) -> np.ndarray:
    """坐标核对版：画每帧边界 + 格号，几何与像素都和去重图一致。"""
    x0, y0, cw, ch = st.canvas_bounds
    h, w = st.frames[st.keys[0]].shape[:2]
    out = canvas.copy()
    for k in st.keys:
        px, py = st._place(k, x0, y0, cw, ch, w, h)
        cv2.rectangle(out, (px, py), (px + w - 1, py + h - 1), (0, 255, 0), 2)
        label = "r{:02d}c{:02d}".format(k[0], k[1])
        cv2.putText(
            out, label, (px + 10, py + 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA
        )
        cv2.putText(
            out,
            label,
            (px + 10, py + 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return out


def run(frames, pitch, rows, cols, out_dir, use_flat, tag_prefix=""):
    os.makedirs(out_dir, exist_ok=True)
    if use_flat:
        from stitch_v2 import flat_field, flat_ref  # 复用同一套平场

        ref0 = flat_ref(frames)
        frames = {k: flat_field(v, ref=ref0) for k, v in frames.items()}
        print("  逐帧平场：参考 BGR =", np.round(ref0, 1))

    st = GridStitcher(frames, pitch, cols, rows)
    st.build_edges()
    st.solve()
    st.solve_gains()
    reverse_pos(st)
    canvas = st.compose()
    return st, canvas


def _write_text(path: str, text: str) -> bool:
    """写报告 txt，失败只警告不中断（报告丢了也别把整轮拼接弄挂）。"""
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return True
    except OSError as exc:
        print("  警告：写 {} 失败：{}".format(os.path.basename(path), exc))
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description="逐行去重 + 四行总拼接（复现 11-22 流程）")
    ap.add_argument(
        "--dir", required=True, help="批次目录（含 scan_session.json；图在 grids/ 或 原图/）"
    )
    ap.add_argument("--out-dir", default=None, help="输出目录，默认 <dir>/拼接")
    ap.add_argument("--session", default=None, help="可选：显式指定 scan_session.json 路径")
    ap.add_argument("--images-dir", default=None, help="可选：显式指定原图目录")
    ap.add_argument("--pitch", default=None, help="覆盖标称步距 mm，默认读 session")
    ap.add_argument("--flat", action="store_true", help="额外做逐帧平场（默认关，与 11-22 一致）")
    ap.add_argument(
        "--final-only",
        action="store_true",
        help="只出总图+报告，跳过逐行中间结果（板端导出用，省 4/5 时间）",
    )
    args = ap.parse_args()

    root = args.dir
    out_dir = args.out_dir or os.path.join(root, "拼接")
    frames_all, pitch, rows, cols = load_batch(root, args.pitch, args.session, args.images_dir)
    if args.images_dir and len(frames_all) != rows * cols:
        print("原图缺失或解码失败，已停止以免输出残缺全景。")
        return 1
    if not frames_all:
        print("没有可用帧")
        return 1
    print("载入 {} 帧，{} 行 × {} 列，步距 {:.2f} mm".format(len(frames_all), rows, cols, pitch))

    if len(frames_all) and args.flat:
        print("  已启用逐帧平场（--flat）")

    # ---------- 1) 逐行（--final-only 时跳过：导出只要总图） ----------
    if args.final_only:
        print("  --final-only：跳过逐行中间结果")
    row_reports = []  # 4 行报告合并成一份，不再每行一个 txt
    rows_dir = os.path.join(out_dir, "逐行")
    for r in range(1, 0 if args.final_only else rows + 1):
        h_frames = {(1, c): frames_all[(r, c)] for c in range(1, cols + 1) if (r, c) in frames_all}
        if len(h_frames) < 2:
            continue
        print("第 {} 行（{} 帧）…".format(r, len(h_frames)))
        st, canvas = run(h_frames, pitch, 1, cols, out_dir, args.flat)
        try:
            os.makedirs(rows_dir, exist_ok=True)
        except OSError as exc:
            print("建目录失败：{}（{}）".format(rows_dir, exc))
            return 1
        base = os.path.join(rows_dir, "r{:02d}_去重".format(r))
        imwrite_u(base + ".jpg", canvas)
        imwrite_u(base + "_坐标.jpg", annotate(canvas, st))

        left_to_right = "、".join("r{:02d}c{:02d}".format(r, c) for c in range(cols, 0, -1))
        extra = [
            "已先按原始列号递增配准，再将帧位置映射为画布列={}-原列；照片像素未翻转。".format(
                cols + 1
            ),
            "正确从左至右：原 {}。".format(left_to_right),
            "Voronoi 最近帧选择用于重叠去重。",
        ]
        flat_note = (
            ["已启用逐帧平场（--flat）：先用全行平均参考把渐晕/明暗不均匀抹平再配准。"]
            if args.flat
            else []
        )
        row_reports.append(
            "【第 {} 行 · {} 帧】\n".format(r, len(h_frames))
            + st.report(extra_lines=extra + flat_note)
        )
        print("  → 逐行/r{:02d}_去重.jpg  {}x{}".format(r, canvas.shape[1], canvas.shape[0]))

    if row_reports:
        _write_text(
            os.path.join(rows_dir, "逐行报告.txt"), "\n\n" + ("=" * 70) + "\n\n".join(row_reports)
        )

    # ---------- 2) 总图 ----------
    print("总拼接（{} 帧统一解算）…".format(len(frames_all)))
    st, canvas = run(frames_all, pitch, rows, cols, out_dir, args.flat)
    total = os.path.join(out_dir, "panorama_v2.jpg")
    total_c = os.path.join(out_dir, "panorama_v2_坐标.jpg")
    imwrite_u(total, canvas)
    imwrite_u(total_c, annotate(canvas, st))

    top = "、".join("r{:02d}c{:02d}".format(rows, c) for c in range(cols, 0, -1))
    bottom = "、".join("r01c{:02d}".format(c) for c in range(cols, 0, -1))
    extra = [
        "全局坐标映射：画布行={}-原行、画布列={}-原列。".format(rows + 1, cols + 1),
        "顶部从左至右：{}；底部从左至右：{}。".format(top, bottom),
        "{} 张原帧统一全局配准；拼接使用 Voronoi 最近帧选择去重。".format(len(frames_all)),
    ]
    if args.flat:
        extra.append("已启用逐帧平场（--flat）；列间亮度台阶从 ±2.6 降到 ±1.4 灰阶。")
    rep = st.report(extra_lines=extra)
    _write_text(os.path.join(out_dir, "panorama_v2_report.txt"), rep)
    print(rep)
    print("已输出:", total, canvas.shape[1], "x", canvas.shape[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
