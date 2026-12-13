# -*- coding: utf-8 -*-
"""可见光总图的传统分割兜底：LAB 背景色差 dE → 连通域 → 掩膜 / 编号表。

为什么不能直接套 rebuild_masks.py：
    那条链路按 rel = G / blur(G) 判前景，是给荧光图设计的。
    可见光底图是灰绿台面（G≈131），目标与背景的亮度差不到 10%，
    2026-12-01 实测：目标区 rel 0.99~1.21，背景 0.99，两者重叠 → 靠亮度比必然失败。
    目标的区分度全在**颜色**（偏青的纤维、偏黄的碎片、偏绿的块），
    所以这里改用「与局部背景色的 LAB 色差 dE = ||Lab - blur(Lab)||」。

其余口径与 rebuild_masks.py 完全一致（不另造一套）：
    板框条带挖除、板外清零、接缝带排除、计数板网格线排除、笔直长线剔除、
    面积/长短径在全局掩膜上量、分类纤维/颗粒两类、00_/01_ 类别编号。

用法：
    py 流程验证/tools/segment_vis_lab.py --dir 1201实拍/可见光-1-优化 \
        --canvas <批次>/-01原图/标准原图.png \
        --pos <批次>/-04ai数据/逐帧位置.json --out-dir <批次>/-04ai数据/传统分割
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_ROOT, 'C:/Desktop/gongke/orangepi_2026_0803/01_程序与模型/2026-12-01_荧光分析', "tools"))
import rebuild_masks as rb  # noqa: E402
from detect_grid import detect_board_lines, imwrite_u  # noqa: E402


def _open_w(path):
    """写文本文件（UTF-8）；无权限/目录缺失时给可读错误而不是抛栈。"""
    try:
        return open(path, "w", newline="", encoding="utf-8")
    except OSError as exc:
        raise SystemExit("[x] 写不了 {}: {}".format(path, exc)) from exc


def _drop_small(mask, min_area):
    """去掉面积小于 min_area 的连通域（“面积开运算”）。"""
    n, lab, st, _cnt = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    if n > 1:
        keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_area
    return np.where(keep[lab], 255, 0).astype(np.uint8)


def fill_holes(mask, hole_max=8000):
    """填目标内部的小洞；大块封闭背景（被网格线/板框围住的整片区域）不填。

    2026-12-01 教训：直接泛洪填洞会把被网格线、接缝围起来的“整块背景”
    当成洞填满，掩膜反而变成一张底片。
    """
    h, w = mask.shape[:2]
    n, lab, st, _cnt = cv2.connectedComponentsWithStats(
        cv2.bitwise_not(mask), connectivity=4)
    out = mask.copy()
    for i in range(1, n):
        x, y, ww, hh, area = (st[i, cv2.CC_STAT_LEFT], st[i, cv2.CC_STAT_TOP],
                              st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT],
                              st[i, cv2.CC_STAT_AREA])
        if x == 0 or y == 0 or x + ww >= w or y + hh >= h:
            continue                      # 碰到画布边界 → 真背景
        if area > hole_max:
            continue                      # 大片封闭背景，不是洞
        out[lab == i] = 255
    return out


def _load_pos(path):
    """读逐帧位置；读不到就返回 None（不做帧级拉平）。"""
    try:
        with open(path, encoding="utf-8") as fp:
            return json.load(fp)
    except (OSError, ValueError) as exc:
        print("[!] 读不到逐帧位置，跳过帧级偏色拉平: {}".format(exc))
        return None


def frame_level_norm(lab, meta):
    """按 Voronoi 归属把每帧的偏色/亮度台阶拉平到全局中值。

    为什么要这一步：可见光拼图是 16 帧硬缝拼接，每帧的白平衡、片内亮度、
    暗角都不一样；直接用全图大尺度背景做色差，会把「整帧偏色」当成前景，
    掩膜上会出现整个帧矩形都被填满的情况（2026-12-01 实测）。
    按帧中值减法后，帧级偏移被吸收，剩下的才是真实目标色差。
    """
    H, W = lab.shape[:2]
    fw, fh = meta["frame_size"]
    pos = {tuple(int(x) for x in k[1:].replace("c", " ").split()): v
           for k, v in meta["pos"].items()}
    ox = min(v[0] for v in pos.values())
    oy = min(v[1] for v in pos.values())
    centers = [(k, v[0] - ox + fw / 2.0, v[1] - oy + fh / 2.0) for k, v in pos.items()]
    ys = np.arange(H, dtype=np.float32)[:, None]
    xs = np.arange(W, dtype=np.float32)[None, :]
    best = np.full((H, W), np.inf, np.float32)
    owner = np.zeros((H, W), np.int16)
    for i, (_k, cx, cy) in enumerate(centers):
        d = (xs - cx) ** 2 + (ys - cy) ** 2
        m = d < best
        best[m] = d[m]
        owner[m] = i
    glob = np.median(lab.reshape(-1, 3), axis=0)
    out = lab.copy()
    for i in range(len(centers)):
        sel = owner == i
        if int(sel.sum()) < 1000:
            continue
        out[sel] = lab[sel] - (np.median(lab[sel], axis=0) - glob)
    return out


def lab_delta(img, ds=4, sigma_small=25.0, meta=None):
    """返回 (L 通道, 与局部背景色的 LAB 色差 dE)。"""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    if meta:
        lab = frame_level_norm(lab, meta)
    h, w = lab.shape[:2]
    small = cv2.resize(lab, (max(1, w // ds), max(1, h // ds)), interpolation=cv2.INTER_AREA)
    bg_s = cv2.GaussianBlur(small, (0, 0), sigma_small)
    bg = cv2.resize(bg_s, (w, h), interpolation=cv2.INTER_LINEAR)
    return lab[:, :, 0], np.linalg.norm(lab - bg, axis=2)


def main() -> int:
    ap = argparse.ArgumentParser(description="可见光总图 LAB 色差分割")
    ap.add_argument("--dir", required=True, help="批次目录")
    ap.add_argument("--canvas", default="", help="总图（默认 -01原图/标准原图.png）")
    ap.add_argument("--pos", default="", help="逐帧位置.json（给了才做接缝排除）")
    ap.add_argument("--out-dir", default="", help="输出目录")
    ap.add_argument("--board-mm", type=float, default=20.0)
    ap.add_argument("--board-rect", default="",
                    help="手动指定板框 x0,y0,x1,y1（可见光下板框不是亮线条带，自动检测会失败）")
    ap.add_argument("--px-per-mm", type=float, default=0.0, help="手动指定标定（0=用板框实测）")
    ap.add_argument("--de-th", type=float, default=6.0, help="LAB 色差阈值")
    ap.add_argument("--open-k", type=int, default=3, help="开运算核（去噪）")
    ap.add_argument("--close-k", type=int, default=7, help="闭运算核（把同一目标的碎块连起来）")
    ap.add_argument("--seed-area", type=int, default=600,
                    help="闭运算前的碎斑先导门槛 px²（只留成块的色差区）")
    ap.add_argument("--hole-max", type=int, default=8000,
                    help="只填小于此面积的内部空洞 px²（大面积封闭背景不填）")
    ap.add_argument("--no-frame-norm", action="store_true",
                    help="关闭帧级偏色拉平（默认开启，需要 --pos）")
    ap.add_argument("--min-area", type=int, default=300, help="最小面积 px²")
    ap.add_argument("--max-area", type=int, default=0, help="最大面积 px²（0=不限）")
    ap.add_argument("--seam-pad", type=int, default=10)
    ap.add_argument("--board-grid-mm", type=float, default=0.0, help="计数板网格线周期 mm（0=不排除）")
    ap.add_argument("--grid-pad", type=int, default=5)
    ap.add_argument("--line-pad", type=int, default=6)
    ap.add_argument("--outside-margin", type=int, default=20)
    ap.add_argument("--edge-inset", type=float, default=11.0)
    ap.add_argument("--straight-len", type=int, default=300, help="笔直长线剔除长度 px")
    ap.add_argument("--frame-band", type=int, default=180)
    ap.add_argument("--frame-min-len", type=int, default=40)
    ap.add_argument("--classes", type=int, choices=[2, 4], default=2)
    ap.add_argument("--fiber-ar", type=float, default=3.0)
    ap.add_argument("--fiber-min-um", type=float, default=60.0)
    ap.add_argument("--fiber-fill", type=float, default=0.25)
    ap.add_argument("--fiber-fill-min-um", type=float, default=150.0)
    ap.add_argument("--frag-ar", type=float, default=1.8)
    ap.add_argument("--part-ar", type=float, default=1.2)
    a = ap.parse_args()

    root = a.dir
    canvas_p = a.canvas or os.path.join(root, "-01原图", "标准原图.png")
    pos_p = a.pos or os.path.join(root, "-04ai数据", "逐帧位置.json")
    out = a.out_dir or os.path.join(root, "-04ai数据", "传统分割")
    img = rb.imread_u(canvas_p)
    if img is None:
        print("[x] 读不到总图:", canvas_p)
        return 2
    try:
        os.makedirs(out, exist_ok=True)
    except OSError as exc:
        print("[x] 建不了输出目录 {}: {}".format(out, exc))
        return 2
    H, W = img.shape[:2]
    print("[i] 画布 {}×{}".format(W, H))

    # ---- 1. 标定（与 rebuild_masks 同一套板框检测）----
    rbc, cbc, diag = detect_board_lines(img)
    rbm = rb._drop_edge_bands(rb.merge_bands(rbc, 60), H)
    cbm = rb._drop_edge_bands(rb.merge_bands(cbc, 60), W)
    ppmm = rb.PX_PER_MM_FALLBACK
    board_rect = None
    if len(cbm) >= 2 and len(rbm) >= 2:
        x0, x1 = float(cbm[0][0]), float(cbm[-1][1])
        y0, y1 = float(rbm[0][0]), float(rbm[-1][1])
        if x1 - x0 > 200 and y1 - y0 > 200:
            board_rect = (x0, y0, x1, y1)
            ppmm = ((x1 - x0) + (y1 - y0)) / 2.0 / a.board_mm
    if a.board_rect:
        vals = [float(v) for v in a.board_rect.replace(" ", "").split(",")]
        if len(vals) != 4:
            print("[x] --board-rect 需要 4 个数 x0,y0,x1,y1")
            return 2
        board_rect = tuple(vals)
        ppmm = ((vals[2] - vals[0]) + (vals[3] - vals[1])) / 2.0 / a.board_mm
        print("[i] 板框采用手动指定")
    if a.px_per_mm > 0:
        ppmm = a.px_per_mm
        print("[i] 标定采用手动指定")
    print("[i] px/mm = {:.2f}（{}）  板框 {}".format(
        ppmm, "板框实测" if board_rect else "退回落值",
        tuple(int(v) for v in board_rect) if board_rect else None))

    # ---- 2. LAB 色差分割 ----
    lum, de = lab_delta(img, meta=_load_pos(pos_p) if not a.no_frame_norm else None)
    mask = (de > a.de_th).astype(np.uint8) * 255
    if a.open_k >= 3:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                          (a.open_k, a.open_k)))

    # ---- 3. 结构性剔除（必须先于闭运算/填洞）----
    # 2026-12-01 教训：先 fill_holes 再剔网格线，会把被网格线围住的整片背景
    # 当成「洞」填满，掩膜直接变成负片。
    if a.pos and os.path.exists(pos_p):
        nb = rb.exclude_seam_bands(mask, mask.copy(), pos_p, a.seam_pad)
        print("[i] 接缝带排除 ±{}px，共 {} 条".format(a.seam_pad, nb))
    if a.board_grid_mm > 0 and board_rect:
        rb.exclude_grid_lines(mask, mask.copy(), board_rect, ppmm,
                              a.board_grid_mm, a.grid_pad)
        print("[i] 计数板网格线排除 {}mm ±{}px".format(a.board_grid_mm, a.grid_pad))
    mask = cv2.bitwise_and(mask, cv2.bitwise_not(
        rb.board_line_mask(mask.shape, diag, a.line_pad)))
    mask = cv2.bitwise_and(mask, cv2.bitwise_not(
        rb.outside_board_mask(mask.shape, board_rect, a.outside_margin)))
    if a.straight_len >= 15:
        mask, _ = rb.remove_straight_lines(mask, a.straight_len)
    if a.frame_min_len >= 15:
        mask, _ = rb.remove_frame_lines(mask, board_rect, a.frame_band, a.frame_min_len)

    # ---- 4. 碎斑裁剪 + 闭运算连碎块 + 填目标内部小洞 ----
    if a.close_k >= 3:
        if a.seed_area > 0:
            mask = _drop_small(mask, a.seed_area)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                          (a.close_k, a.close_k)))
        mask = fill_holes(mask, a.hole_max)
        mask = _drop_small(mask, a.seed_area)
    print("[i] 色差 >{:.1f} 的前景占比 {:.2f}%".format(a.de_th, mask.mean() / 2.55))

    # ---- 4. 连通域量测 + 分类 ----
    n, labi, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    items, dropped = [], {"面积过小": 0, "面积过大": 0, "四边": 0}
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < a.min_area:
            dropped["面积过小"] += 1
            continue
        if a.max_area and area > a.max_area:
            dropped["面积过大"] += 1
            continue
        x, y = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
        w, h = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
        cx, cy = float(cents[i][0]), float(cents[i][1])
        if board_rect and a.edge_inset > 0:
            bx0, by0, bx1, by1 = board_rect
            if (cx < bx0 + a.edge_inset or cx > bx1 - a.edge_inset
                    or cy < by0 + a.edge_inset or cy > by1 - a.edge_inset):
                dropped["四边"] += 1
                continue
        f = rb.measure(stats[i], ppmm)
        f.update({"x_px": x, "y_px": y, "cx_px": cx, "cy_px": cy, "src": "LAB"})
        rb._finish_item(f, a, ppmm, board_rect, cx, cy)
        items.append(f)
    rb._assign_codes(items)
    print("[i] 目标 {} 个（剔除 {}）".format(len(items), dropped))

    # ---- 5. 出图 / 出表 / 出报告 ----
    mask_path = os.path.join(out, "分割_掩膜.png")
    imwrite_u(mask_path, mask)
    annot = rb.draw_red_annot(img, items, thickness=2, font_scale=0.9)
    imwrite_u(os.path.join(out, "分割_红框编号.png"), annot)
    overlay = img.copy()
    m3 = cv2.merge([mask, mask, mask])
    blend = cv2.addWeighted(img, 0.65, cv2.bitwise_and(np.full_like(img, 255), m3), 0.35, 0)
    imwrite_u(os.path.join(out, "分割_叠加.png"), blend)

    csv_p = os.path.join(out, "分割_目标表.csv")
    cols = ["id", "code", "cat", "src", "cx_px", "cy_px", "x_px", "y_px", "w_px", "h_px",
            "area_px", "eq_d_um", "long_um", "short_um", "aspect", "fill",
            "cell_row", "cell_col", "on_board"]
    with _open_w(csv_p) as fp:
        wr = csv.writer(fp)
        wr.writerow(cols)
        for k, it in enumerate(items, 1):
            wr.writerow([k] + [round(it[c], 4) if isinstance(it.get(c), float) else it.get(c, "")
                               for c in cols[1:]])

    cnt = {}
    for it in items:
        cnt[it["cat"]] = cnt.get(it["cat"], 0) + 1
    eqd = sorted(it["eq_d_um"] for it in items)
    rep = [
        "可见光总图传统分割报告（流程验证/tools/segment_vis_lab.py）",
        "=" * 56,
        "批次目录: {}".format(root),
        "输入画布: {}  ({}×{})".format(os.path.basename(canvas_p), W, H),
        "标定: {:.2f} px/mm（1px ≈ {:.2f} µm）{}".format(
            ppmm, 1000.0 / ppmm, "板框实测" if board_rect else "**回落值，勿引用**"),
        "",
        "一、为什么用 LAB 色差而不是 G/blur(G)",
        "  可见光底图是灰绿台面，目标与背景亮度差 <10%（目标区 rel 0.99~1.21，背景 0.99），",
        "  亮度比必然重叠；区分度全在颜色上，所以取 dE=||Lab-blur(Lab)||。",
        "",
        "二、分割参数",
        "  色差阈值 dE > {:.1f}   开运算 {}×{}   闭运算 {}×{}".format(
            a.de_th, a.open_k, a.open_k, a.close_k, a.close_k),
        "  面积门槛 {} px²{}".format(a.min_area,
                                    "，上限 {} px²".format(a.max_area) if a.max_area else ""),
        "  笔直长线 ≥{}px 剔除；板框带 ±{}px 内 ≥{}px 直线剔除".format(
            a.straight_len, a.frame_band, a.frame_min_len),
        "  接缝带 ±{}px 排除；板框条带挖除 + 板外清零；边缘内缩 {:.0f}px".format(
            a.seam_pad, a.edge_inset),
        "  分类: 长径比≥{:.1f} 且长≥{:.0f}µm → 纤维；填充率≤{:.2f} 且长≥{:.0f}µm → 纤维；其余颗粒".format(
            a.fiber_ar, a.fiber_min_um, a.fiber_fill, a.fiber_fill_min_um),
        "",
        "三、结果",
        "  目标 {} 个：{}".format(
            len(items), "  ".join("{} {}".format(k, v) for k, v in sorted(cnt.items()))),
    ]
    if eqd:
        rep.append("  当量直径: 中位 {:.1f} µm  p10 {:.1f}  p90 {:.1f}  最大 {:.1f}".format(
            float(np.median(eqd)), float(np.percentile(eqd, 10)),
            float(np.percentile(eqd, 90)), eqd[-1]))
    rep.append("  本次剔除: " + "，".join("{} {}".format(k, v) for k, v in dropped.items()))
    rep += [
        "",
        "四、局限",
        "  · 这是「传统分割」口径，不是模型结果；两类并列记录，不互相替代。",
        "  · 板框旁、接缝带、网格线附近的目标被结构性剔除，窄带内的真实目标不计入。",
        "  · 颜色与背景近似的透明/浅色碎片可能漏检；建议与原图逐个人工核对。",
        "",
        "五、产物",
        "  分割_掩膜.png / 分割_红框编号.png / 分割_叠加.png / 分割_目标表.csv",
    ]
    with _open_w(os.path.join(out, "分割报告.txt")) as fp:
        fp.write("\n".join(rep) + "\n")
    print("\n".join(rep[rep.index("三、结果"):]))
    print("[i] 输出 →", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
