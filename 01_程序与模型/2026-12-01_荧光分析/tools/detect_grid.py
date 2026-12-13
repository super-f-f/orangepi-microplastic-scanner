# -*- coding: utf-8 -*-
"""直接用 MicroplasticDetector 自带的 YOLO 权重做批量检测。

背景（2026-11-27 调查）：MicroplasticDetector 是 PyInstaller 打包的 Python 程序，
内部是 ultralytics 8.4.75 + torch 2.5.1，两个模型是标准 YOLO .pt：
    C:\\Program Files (x86)\\MicroplasticDetector\\_internal\\Visible light.pt
    C:\\Program Files (x86)\\MicroplasticDetector\\_internal\\Fluorescence_model.pt
所以可以绕开 app.exe 的图形界面，直接在脚本里批量推理——软件不支持多选，
但它内部的模型支持。

两种用法：

  1) 对比实验（验证「切块能不能救识别」）
     python tools/detect_grid.py --img "1127实验/第三组/拼接/panorama_v2.jpg" \
         --model vis --compare

  2) 正式出数（切 4×4 + 裁边 + 出 CSV）
     python tools/detect_grid.py --img "1127实验/第三组/拼接/panorama_v2.jpg" \
         --model vis --grid 4 --trim 50 --px-per-mm 123.2

输出（默认落在 <img所在目录>/检测/）：
    detections.csv      每个检出：块号/坐标/置信度/类别/像素面积/等效直径
    detect_report.txt   参数与统计
    blocks/             切块图（--save-blocks 才留）
    marked.jpg          标注图（--no-mark 可关）
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import Any, cast

import cv2
import numpy as np


# 板端/PC 端都踩过：cv2.imread 遇到中文路径返回 None，必须走 np.fromfile
def imread_u(path: str):
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def imwrite_u(path: str, img) -> bool:
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    try:
        buf.tofile(path)
        return True
    except OSError:
        return False


DEFAULT_MODEL_DIR = r"C:\Program Files (x86)\MicroplasticDetector\_internal"
MODEL_FILES = {
    "vis": "Visible light.pt",
    "fluo": "Fluorescence_model.pt",
}


def resolve_model(name: str) -> str:
    """--model vis/fluo 或直接给 .pt 路径"""
    if name in MODEL_FILES:
        path = os.path.join(DEFAULT_MODEL_DIR, MODEL_FILES[name])
        if not os.path.isfile(path):
            raise SystemExit(
                "找不到模型：{}\n（软件是否装在默认目录？可用 --model 直接指定 .pt 路径）".format(
                    path
                )
            )
        return path
    if os.path.isfile(name):
        return name
    raise SystemExit("未识别的模型：{}（用 vis / fluo，或给 .pt 文件路径）".format(name))


def slice_blocks(img, grid: int, overlap: float):
    """把整图切成 grid×grid 块，返回 [(块号, x0, y0, 块图), ...]

    overlap>0 时每块向四周多取一点（按块宽高的比例），跨块重复检出后面用 NMS 去掉。
    """
    h, w = img.shape[:2]
    bw = int(np.ceil(w / grid))
    bh = int(np.ceil(h / grid))
    pad_x = int(bw * overlap)
    pad_y = int(bh * overlap)
    out = []
    idx = 0
    for r in range(grid):
        for c in range(grid):
            idx += 1
            x0 = c * bw
            y0 = r * bh
            x1 = min(w, x0 + bw)
            y1 = min(h, y0 + bh)
            gx0 = max(0, x0 - pad_x)
            gy0 = max(0, y0 - pad_y)
            gx1 = min(w, x1 + pad_x)
            gy1 = min(h, y1 + pad_y)
            block = np.ascontiguousarray(img[gy0:gy1, gx0:gx1])
            if block.size == 0:
                continue
            out.append((idx, gx0, gy0, block))
    return out


def nms_per_class(boxes, scores, classes, iou_thres):
    """按类别做贪心 NMS，返回保留的下标。跨块去重用。"""
    keep_all = []
    for cls in set(classes):
        idxs = [i for i, c in enumerate(classes) if c == cls]
        b = np.array([boxes[i] for i in idxs], dtype=np.float32)
        s = np.array([scores[i] for i in idxs], dtype=np.float32)
        x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        order = s.argsort()[::-1]
        keep = []
        while order.size:
            i = order[0]
            keep.append(idxs[i])
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(x1[i], x1[rest])
            yy1 = np.maximum(y1[i], y1[rest])
            xx2 = np.minimum(x2[i], x2[rest])
            yy2 = np.minimum(y2[i], y2[rest])
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            union = areas[i] + areas[rest] - inter
            iou = np.where(union > 0, inter / np.maximum(union, 1e-9), 0)
            order = rest[iou <= iou_thres]
        keep_all.extend(keep)
    return sorted(keep_all)


def mask_area(mask) -> float:
    """掩膜像素面积；没有掩膜时用框面积兜底"""
    if mask is None:
        return 0.0
    return float((mask > 0.5).sum())


def _write_json(path: str, data) -> bool:
    """写 json，失败只警告不中断（框线坐标丢了也不影响检测结果）。"""
    try:
        import json as _json

        with open(path, "w", encoding="utf-8") as f:
            _json.dump(data, f, ensure_ascii=False, indent=2)
        return True
    except (OSError, TypeError, ValueError) as exc:
        print("  警告：写 {} 失败：{}".format(os.path.basename(path), exc))
        return False


def _median_bg(arr: np.ndarray, k: int = 101) -> np.ndarray:
    """1D 序列的中值背景（大核中值滤波，压掉窄亮线）。

    cv2.medianBlur 不支持 float，先归一化到 uint8 再做。
    """
    a = arr.astype(np.float32)
    hi = float(a.max())
    if hi <= 0:
        return np.zeros_like(a)
    u8 = np.clip(a / hi * 255.0, 0, 255).astype(np.uint8).reshape(-1, 1)
    kk = int(k) | 1  # 必须是奇数
    if kk >= u8.shape[0]:
        kk = max(3, (u8.shape[0] // 2) | 1)
    bg = cv2.medianBlur(u8, kk).ravel().astype(np.float32) / 255.0 * hi
    return bg


def find_light_lines(
    arr: np.ndarray, edge_frac: float = 0.18, ratio_thresh: float = 1.28, max_len: int = 40
):
    """在 1D 亮度均值的**两端区域**内找异常亮的窄带（计数板框线）。

    用中值背景做归一化，所以对亮场（G≈137）和暗场（G≈45）都适用。
    返回 [(start, end), ...]（闭合区间，已限制在两侧边缘区）。
    """
    n = len(arr)
    if n < 40:
        return []
    bg = _median_bg(arr, 101)
    ratio = arr.astype(np.float32) / np.maximum(bg, 1e-6)
    edge = max(30, int(n * edge_frac))
    hot = np.zeros(n, dtype=bool)
    hot[:edge] = ratio[:edge] >= ratio_thresh
    hot[n - edge :] = ratio[n - edge :] >= ratio_thresh

    bands = []
    i = 0
    while i < n:
        if not hot[i]:
            i += 1
            continue
        j = i
        while j < n and hot[j]:
            j += 1
        if 1 <= (j - i) <= max_len:
            bands.append((i, j - 1))
        i = j
    return bands


def detect_board_lines(img: np.ndarray):
    """自动找计数板亮框线。熒光图用 G 通道，其它用灰度。

    返回 (row_bands, col_bands, diag)
    """
    b, g, r = (
        img[:, :, 0].astype(np.float32),
        img[:, :, 1].astype(np.float32),
        img[:, :, 2].astype(np.float32),
    )
    # 纯绿（熒光）用 G 通道；否则灰度
    if float(g.mean()) > 3.0 * max(float(b.mean()), float(r.mean())):
        plane = g
        ch = "G"
    else:
        plane = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        ch = "gray"
    rows = plane.mean(axis=1)
    cols = plane.mean(axis=0)
    rb = find_light_lines(rows)
    cb = find_light_lines(cols)
    diag = {
        "channel": ch,
        "image": [int(img.shape[1]), int(img.shape[0])],
        "row_bands": [[int(a), int(b2)] for a, b2 in rb],
        "col_bands": [[int(a), int(b2)] for a, b2 in cb],
        "row_peak_ratio": [
            round(float(rows[a : b2 + 1].max() / max(rows.mean(), 1e-6)), 2) for a, b2 in rb
        ],
        "col_peak_ratio": [
            round(float(cols[a : b2 + 1].max() / max(cols.mean(), 1e-6)), 2) for a, b2 in cb
        ],
    }
    return rb, cb, diag


def mask_bands(img: np.ndarray, row_bands, col_bands, pad: int = 5, sample: int = 30):
    """把找到的亮带整条抹成附近的背景色（不裁图，不丢面积）"""
    out = img.copy()
    H, W = out.shape[:2]
    for a, b in row_bands:
        y0 = max(0, a - pad)
        y1 = min(H, b + pad + 1)
        s0, s1 = max(0, y0 - sample), y0
        if s1 <= s0:
            s0, s1 = y1, min(H, y1 + sample)
        if s1 <= s0:
            continue
        fill = np.median(out[s0:s1].reshape(-1, 3), axis=0).astype(np.uint8)
        out[y0:y1, :] = fill
    for a, b in col_bands:
        x0 = max(0, a - pad)
        x1 = min(W, b + pad + 1)
        s0, s1 = max(0, x0 - sample), x0
        if s1 <= s0:
            s0, s1 = x1, min(W, x1 + sample)
        if s1 <= s0:
            continue
        fill = np.median(out[:, s0:s1].reshape(-1, 3), axis=0).astype(np.uint8)
        out[:, x0:x1] = fill
    return out


def run(args) -> int:
    model_path = resolve_model(args.model)
    print("[1/5] 载入模型：", model_path)
    try:
        from ultralytics import YOLO
    except ImportError:
        print(
            "缺 ultralytics。先装：pip install ultralytics -i https://pypi.tuna.tsinghua.edu.cn/simple"
        )
        return 2

    model = YOLO(model_path)
    task = getattr(model, "task", "?")
    print(
        "      task =",
        task,
        " 类别数 =",
        len(model.names),
        " 类别名 =",
        list(model.names.values())[:8],
    )

    # imgsz：--imgsz<=0 时用模型自己的训练尺寸（可见光 1024、荧光 640），
    # 训练/推理尺寸一致通常效果最好，不要盲目拉到 1280 以上。
    imgsz = int(args.imgsz)
    if imgsz <= 0:
        train_imgsz = None
        try:
            a = getattr(model, "args", None)
            train_imgsz = int(a.get("imgsz")) if a is not None and a.get("imgsz") else None
        except (AttributeError, TypeError, ValueError):
            train_imgsz = None
        imgsz = train_imgsz or 640
        print("      imgsz 自动取模型训练尺寸：", imgsz)
    else:
        print("      imgsz 指定为：", imgsz)

    print("[2/5] 读图：", args.img)
    img = imread_u(args.img)
    if img is None:
        print("读不了这张图（路径或格式问题）：", args.img)
        return 1
    H, W = img.shape[:2]
    print("      尺寸 {}x{}".format(W, H))

    # 去框线：计数板亮边会被当成颗粒（尤其四个边），先找出来抹掉。
    # 必须自动检测：每批拼接图的框线位置会差几十像素，写死坐标会跑偏。
    line_diag = None
    if args.remove_lines:
        rb, cb, line_diag = detect_board_lines(img)
        print("      框线检测：行 {} 条 {}，列 {} 条 {}".format(len(rb), rb, len(cb), cb))
        if rb or cb:
            img = mask_bands(img, rb, cb)
            print("      已抹掉框线（不裁图，不丢面积）")
        else:
            print("      没找到明显框线，原图继续")

    # 裁边：拼接图最外圈是原帧边缘（渐晕+畸变+计数板框线），误检主要来自那里
    if args.trim > 0:
        t = int(args.trim)
        if H - 2 * t < 50 or W - 2 * t < 50:
            print("      --trim 太大，跳过")
        else:
            img = img[t : H - t, t : W - t]
            H, W = img.shape[:2]
            print("      裁掉最外圈 {}px → {}x{}".format(t, W, H))

    print("[3/5] 切块：{}x{} 网格，重叠 {:.0%}".format(args.grid, args.grid, args.overlap))
    blocks = slice_blocks(img, args.grid, args.overlap)
    print(
        "      共 {} 块，块尺寸范围 {}~{}".format(
            len(blocks),
            min(b[3].shape[:2] for b in blocks),
            max(b[3].shape[:2] for b in blocks),
        )
    )

    print("[4/5] 推理：imgsz={} conf={} iou={} device=cpu".format(imgsz, args.conf, args.iou))
    rows = []
    marked = img.copy()
    for idx, gx0, gy0, block in blocks:
        # ultralytics 的 predict 在类型存根里返回 Iterator（因为支持 stream=True），
        # 运行时给的是 Results 列表。转 list 再取，用 cast 避开存根的类型噪声。
        out = list(
            model.predict(
                source=block,
                imgsz=imgsz,
                conf=args.conf,
                iou=args.iou,
                device="cpu",
                verbose=False,
            )
        )
        if not out:  # 理论上不会空，防御一下避免下标报错
            continue
        r = cast(Any, out[0])
        bx = r.boxes  # Optional，取局部变量后 pyright 才认
        n = 0 if bx is None else len(bx)
        masks = None
        if n and getattr(r, "masks", None) is not None and r.masks is not None:
            masks = r.masks.data.cpu().numpy()
        for i in range(n):
            if bx is None:
                break
            bb = bx.xyxy[i].cpu().numpy()
            sc = float(bx.conf[i].cpu().numpy())
            cl = int(bx.cls[i].cpu().numpy())
            area = (
                mask_area(masks[i])
                if masks is not None and i < len(masks)
                else float((bb[2] - bb[0]) * (bb[3] - bb[1]))
            )
            x1, y1, x2, y2 = (bb[0] + gx0, bb[1] + gy0, bb[2] + gx0, bb[3] + gy0)
            rows.append(
                {
                    "block": idx,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "w": x2 - x1,
                    "h": y2 - y1,
                    "conf": sc,
                    "cls": cl,
                    "name": model.names.get(cl, str(cl)),
                    "area_px": area,
                    "eq_d": 2.0 * float(np.sqrt(max(area, 0.0) / np.pi)),
                }
            )
        if n:
            cv2.rectangle(
                marked, (gx0, gy0), (gx0 + block.shape[1], gy0 + block.shape[0]), (90, 90, 90), 1
            )
    print("      切块后总检出 {} 个".format(len(rows)))

    # 跨块去重（只有重叠时才真的有重复）
    if args.overlap > 0 and len(rows) > 1:
        boxes = [[r["x1"], r["y1"], r["x2"], r["y2"]] for r in rows]
        scores = [r["conf"] for r in rows]
        classes = [r["cls"] for r in rows]
        keep = nms_per_class(boxes, scores, classes, args.iou)
        before = len(rows)
        rows = [rows[i] for i in keep]
        print("      跨块去重 {} → {}".format(before, len(rows)))

    # ---- 输出 ----
    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(args.img)), "检测")
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        print("建输出目录失败：{}（{}）".format(out_dir, exc))
        return 1
    suffix = "整图" if args.grid == 1 else "切{}x{}".format(args.grid, args.grid)
    tags = ("_trim" if args.trim else "") + ("_nolines" if args.remove_lines else "")
    csv_path = os.path.join(out_dir, "detections_{}{}.csv".format(suffix, tags))
    fields = ["block", "x1", "y1", "x2", "y2", "w", "h", "conf", "cls", "name", "area_px", "eq_d"]
    try:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=fields)
            wr.writeheader()
            for row in rows:
                wr.writerow(
                    {k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}
                )
    except OSError as exc:
        print("写 CSV 失败：{}（{}）".format(csv_path, exc))
        return 1

    if not args.no_mark:
        for r in rows:
            p1 = (int(r["x1"]), int(r["y1"]))
            p2 = (int(r["x2"]), int(r["y2"]))
            cv2.rectangle(marked, p1, p2, (0, 255, 0), 2)
        mark_path = os.path.join(out_dir, "marked_{}{}.jpg".format(suffix, tags))
        imwrite_u(mark_path, marked)
        print("[5/5] 标注图：", mark_path)

    # 去框线后的图与框线坐标一并存下，方便核对
    if args.remove_lines and line_diag is not None:
        clean_png = os.path.join(out_dir, "panorama_nolines.jpg")
        imwrite_u(clean_png, img)
        print("      去框线图：", clean_png)
        _write_json(os.path.join(out_dir, "board_lines.json"), line_diag)

    # ---- 报告 ----
    lines = [
        "YOLO 批量检测报告（直接调用 MicroplasticDetector 自带权重）",
        "模型: {}".format(model_path),
        "任务: {}   类别: {}".format(task, dict(model.names)),
        "输入图: {}  原始尺寸 {}x{}".format(
            args.img, W + 2 * int(args.trim), H + 2 * int(args.trim)
        ),
        "处理后尺寸: {}x{}  裁边 {}".format(W, H, args.trim),
        "切块: {}x{} 重叠 {:.0%}   块数 {}".format(args.grid, args.grid, args.overlap, len(blocks)),
        "推理: imgsz={} conf={} iou={} device=cpu".format(imgsz, args.conf, args.iou),
        "去框线: {}".format(
            "开 行{} 列{}".format(len(line_diag["row_bands"]), len(line_diag["col_bands"]))
            if line_diag
            else "关"
        ),
        "",
        "检出总数: {}".format(len(rows)),
    ]
    by_name: dict[str, list[float]] = {}
    for r in rows:
        by_name.setdefault(r["name"], []).append(r["area_px"])
    for name, areas in sorted(by_name.items()):
        ds = sorted(2.0 * np.sqrt(np.array(areas) / np.pi))
        lines.append(
            "  {:<10s} {} 个  面积中位数 {:.1f}px  等效直径 中位 {:.1f}px  "
            "min {:.1f} max {:.1f}".format(
                name, len(areas), float(np.median(areas)), float(np.median(ds)), ds[0], ds[-1]
            )
        )
    if args.px_per_mm > 0:
        k = args.px_per_mm
        lines.append("")
        lines.append("按标定 {} px/mm 换算（等效直径，圆形近似）：".format(k))
        for name, areas in sorted(by_name.items()):
            ds = np.array(sorted(2.0 * np.sqrt(np.array(areas) / np.pi)))
            um = ds / k * 1000.0
            lines.append(
                "  {:<10s} 中位 {:.1f} μm   min {:.1f}   max {:.1f}".format(
                    name, float(np.median(um)), um[0], um[-1]
                )
            )
        lines.append("  注意：px/mm 若不是标尺实测值，这些微米数是推算值，不是真值。")
    rep = os.path.join(out_dir, "detect_report_{}{}.txt".format(suffix, tags))
    try:
        with open(rep, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    except OSError as exc:
        print("写报告失败：{}（{}）".format(rep, exc))
    print()
    print("\n".join(lines))
    print("\nCSV:", csv_path)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="直接用 MicroplasticDetector 的 YOLO 权重批量检测")
    ap.add_argument("--img", required=True, help="单张图 或 目录（目录时逐张处理）")
    ap.add_argument("--model", default="vis", help="vis / fluo / 或 .pt 文件路径")
    ap.add_argument("--grid", type=int, default=1, help="切成 N×N 块，1=不切")
    ap.add_argument("--overlap", type=float, default=0.0, help="块间重叠比例（0~0.5），建议 0.1")
    ap.add_argument(
        "--imgsz",
        type=int,
        default=0,
        help="推理输入尺寸；<=0 表示自动取模型训练尺寸（可见光 1024 / 荧光 640）",
    )
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--trim", type=int, default=0, help="裁掉最外圈像素数，治拼接图边缘误检")
    ap.add_argument("--px-per-mm", type=float, default=0.0, help="像素标定，给了才换算微米")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--no-mark", action="store_true", help="不写标注图")
    ap.add_argument(
        "--remove-lines",
        action="store_true",
        help="自动找出计数板亮框线并抹掉（治「四个边识别出很多塑料」）",
    )
    ap.add_argument(
        "--compare",
        action="store_true",
        help="对比模式：同一张图分别跑「整图」和「切 N×N」，并排给检出数",
    )
    args = ap.parse_args()

    if not args.compare:
        return run(args)

    # ---- 对比模式 ----
    print("=" * 60)
    print("对比模式：整图 vs 切块")
    print("=" * 60)
    results = {}
    for grid in (1, args.grid if args.grid > 1 else 4):
        a = argparse.Namespace(**vars(args))
        a.compare = False
        a.grid = grid
        a.no_mark = True
        print("\n---- grid = {} ----".format(grid))
        rc = run(a)
        if rc != 0:
            return rc
        # 从 CSV 数行数
        out_dir = a.out_dir or os.path.join(os.path.dirname(os.path.abspath(a.img)), "检测")
        suffix = "整图" if grid == 1 else "切{}x{}".format(grid, grid)
        p = os.path.join(out_dir, "detections_{}.csv".format(suffix))
        n = 0
        if os.path.isfile(p):
            try:
                with open(p, encoding="utf-8-sig") as f:
                    n = max(0, sum(1 for _ in f) - 1)
            except OSError as exc:
                print("  读 CSV 失败：{}（{}）".format(p, exc))
        results[grid] = n
    print()
    print("=" * 60)
    for g, n in results.items():
        print("{} → 检出 {} 个".format("整图" if g == 1 else "切{}x{}".format(g, g), n))
    if 1 in results:
        base = results[1]
        for g, n in results.items():
            if g != 1:
                ratio = (n / base) if base else float("inf")
                print("切块相对整图的倍数：{:.2f}×".format(ratio))
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
