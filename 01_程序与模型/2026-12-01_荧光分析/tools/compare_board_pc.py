# -*- coding: utf-8 -*-
"""板端识别 vs PC 识别 · 对照工具（2026-11-29）

为什么要有它：
    板端（昇腾 NPU，om 模型）与 PC（CPU，.pt 模型）是同一套权重的两种形态，
    但通道预处理、tile 策略、conf/iou 任一不同，检出数就会对不上。
    对外只能有一个口径，所以必须先把两边的数摆在一起看，再决定「以谁为准」。

两类对照，互不替代：
  帧级（默认）——同一帧原图分别出框：
      板端：直接读 grid_rNN_cNN.json 里的 boxes（原图坐标）；
      PC  ：用 .pt 在**同样的 tile 640 / overlap 128 / 同 conf** 下重跑。
      两者坐标同一坐标系，可以直接算 IoU。差异只来自「om 转换 + NPU 数值 + 通道处理 + 后处理」。
  全局（--global）——拼成一张图后比总颗粒数：
      板端：框搬到画布 → Voronoi 去重（与拼图同规则，tools/board_results.py 那套）；
      PC  ：同一张画布切 4×4 → 逐块推理。
      这是对外报的最终数字，用来确认「帧级对得上」在拼接后依然成立。

用法：
    python tools/compare_board_pc.py --dir 1129实验/第一组
    python tools/compare_board_pc.py --dir 1129实验/第一组 --pc-csc rgb    # 复现「不修通道」的旧口径
    python tools/compare_board_pc.py --dir 1129实验/第一组 --global        # 追加拼接后总颗粒数对照
    python tools/compare_board_pc.py --dir 1129实验/第一组 --limit 4       # 时间紧只看 4 帧

输出（默认 <dir>/对照_board_vs_pc/）：
    compare_frames.csv   每帧：板端数 / PC 数 / 匹配数 / 平均IoU / 各自独有 / 耗时
    compare_pairs.csv    每个匹配上的框对：IoU、两边分数、中心点
    compare_report.txt   汇总 + 判读（差多少算正常、差多少要查）
    marked/mark_<帧名>.jpg  逐帧对照图（绿=两边都有，橙=只有板端，蓝=只有PC）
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
_ROOT = os.path.dirname(_HERE)
for _p in (_HERE, os.path.join(_ROOT, 'C:/Desktop/gongke/orangepi_2026_0803/01_程序与模型/2026-11-28_PC分析软件')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from detect_grid import imwrite_u  # noqa: E402

# 板端荧光（ir）现行配置，见 webapp/scanner.py MODEL_TABLE["ir"]：
# tile=640 / overlap=128，因为整帧 1280×720 直送 640 会把小颗粒糊掉。
TILE = 640
OVERLAP = 128
PC_IOT = 0.45
IOU_MATCH = 0.5
# 1127 三组用 20mm 板框复算的均值（124.3 / 123.3 / 123.2）
DEFAULT_PX_PER_MM = 123.5
CSC_MODES = ("rgb", "bgr", "gray", "g3", "clahe")
_warned: set[str] = set()


def warn_once(msg: str) -> None:
    """同一类提示只打一次，避免 16 帧刷屏。"""
    if msg in _warned:
        return
    _warned.add(msg)
    print("注意：" + msg)


# ---------------- 通道处理 ----------------
def pick_mode(requested: str, rec: dict, img: np.ndarray) -> str:
    """决定这一帧用哪个通道模式（用板端语义命名）。

    --pc-csc board（默认）= 复现板端当时实际用的模式，这样比的是「同一条件」；
    板端 json 的 csc 记的是环境变量值（auto/rgb/g3/...），未上板前的模拟数据
    会写成 sim-pc(...) 之类，认不出就退回 rgb 并提示一次。
    """
    if requested == "board":
        mode = str(rec.get("csc") or "auto").strip().lower()
        if mode not in CSC_MODES and mode != "auto":
            warn_once(
                "板端 json 记录的 csc={} 不是已知模式（离线模拟数据？），PC 侧按 rgb 处理".format(
                    mode
                )
            )
            mode = "rgb"
    else:
        mode = requested
    if mode == "auto":
        # 与 webapp/scanner.py 的 _resolve_csc 完全一致：荧光异常白平衡（R≈3、B≈255）走 g3
        r_mean = float(img[:, :, 2].mean())
        b_mean = float(img[:, :, 0].mean())
        mode = "g3" if (r_mean < 20 and b_mean > 200) else "rgb"
    return mode


def pc_preprocess(bgr: np.ndarray, mode: str) -> np.ndarray:
    """把「板端语义的通道模式」换成 PC 侧真正要喂给 ultralytics 的图。

    关键差异（很容易写错）：
        板端是 block → letterbox → _apply_csc(BGR2RGB) → 送 om；
        PC 走 ultralytics，它对 ndarray 默认按 BGR 解读、内部再做 BGR2RGB。
        所以「板端 rgb」在 PC 侧 = **原图不动**，不能再 cvtColor 一次，
        否则 R/B 会被换两次，等于送 BGR 进去。
    """
    if mode == "rgb":
        return bgr
    if mode == "bgr":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if mode == "gray":
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if mode == "g3":
        return cv2.cvtColor(bgr[:, :, 1], cv2.COLOR_GRAY2BGR)
    if mode == "clahe":
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    raise ValueError("未知通道模式: {}".format(mode))


# ---------------- 切块（与板端 _tile_starts 完全一致） ----------------
def tile_starts(total: int, tile: int, step: int) -> list[int]:
    """末块贴边，保证最右/最下一列被覆盖到。"""
    if total <= tile:
        return [0]
    starts = list(range(0, total - tile + 1, step))
    if starts[-1] != total - tile:
        starts.append(total - tile)
    return starts


def clamp_det(d, w: int, h: int):
    """把框裁到图内；裁完没有面积就返回 None（板端也是这么 clamp 的）。"""
    d.x1 = max(0.0, d.x1)
    d.y1 = max(0.0, d.y1)
    d.x2 = min(float(w), d.x2)
    d.y2 = min(float(h), d.y2)
    if d.x2 <= d.x1 or d.y2 <= d.y1:
        return None
    return d


def pc_detect_tiled(hub, img: np.ndarray, tile: int, overlap: int, mode: str):
    """按板端同款策略在 PC 上跑：切 640 小块 → 逐块推理 → 跨块按类别 NMS。

    返回 mp.detect.Detection 列表，坐标已在原图。
    """
    from mp.detect import nms_per_class  # 延迟导入：没装 torch 时也能 --help

    h, w = img.shape[:2]
    dets = []
    if tile <= 0 or (h <= tile and w <= tile):
        # 图比小块还小：整图一次（ultralytics 自己 letterbox 到 imgsz）
        dets = hub.detect(pc_preprocess(img, mode))
        return [d for d in (clamp_det(d, w, h) for d in dets) if d is not None]

    step = max(1, tile - overlap)
    for y0 in tile_starts(h, tile, step):
        for x0 in tile_starts(w, tile, step):
            block = np.ascontiguousarray(img[y0 : y0 + tile, x0 : x0 + tile])
            if block.shape[0] != tile or block.shape[1] != tile:
                pad = np.full((tile, tile, 3), 114, np.uint8)
                pad[: block.shape[0], : block.shape[1]] = block
                block = pad
            out = hub.detect(
                pc_preprocess(block, mode), block="x{:04d}y{:04d}".format(x0, y0), ox=x0, oy=y0
            )
            for d in out:
                d2 = clamp_det(d, w, h)
                if d2 is not None:
                    dets.append(d2)
    if not dets:
        return []
    return nms_per_class(dets, iou_thres=hub.iou)


# ---------------- 框的读入与匹配 ----------------
def board_boxes(rec: dict) -> list[dict]:
    """把板端 json 的框整成 [{box, score, cls, name}]。"""
    names = rec.get("names") or []
    scores = rec.get("scores") or []
    clses = rec.get("clses") or []
    out = []
    for i, bb in enumerate(rec.get("boxes") or []):
        try:
            box = [float(v) for v in bb]
            score = float(scores[i]) if i < len(scores) else 0.0
            cl = int(clses[i]) if i < len(clses) else 0
        except (TypeError, ValueError, IndexError):
            # 板端 json 偶尔会有半截/空值，跳过这一个框，不影响整批对照
            continue
        if len(box) != 4:
            continue
        out.append(
            {
                "box": box,
                "score": score,
                "cls": cl,
                "name": str(names[cl]) if 0 <= cl < len(names) else str(cl),
            }
        )
    return out


def iou_xyxy(a, b) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    iw, ih = x2 - x1, y2 - y1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    aa = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    ab = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = aa + ab - inter
    return inter / union if union > 0 else 0.0


def match_boxes(a_list: list[dict], b_list: list[dict], thr: float):
    """贪心按 IoU 从高到低配对（单帧内）。返回 (pairs, only_a, only_b)。"""
    cand = []
    for i, a in enumerate(a_list):
        for j, b in enumerate(b_list):
            v = iou_xyxy(a["box"], b["box"])
            if v >= thr:
                cand.append((v, i, j))
    cand.sort(reverse=True)
    used_a, used_b, pairs = set(), set(), []
    for v, i, j in cand:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        pairs.append((i, j, v))
    only_a = [i for i in range(len(a_list)) if i not in used_a]
    only_b = [j for j in range(len(b_list)) if j not in used_b]
    return pairs, only_a, only_b


# ---------------- 逐帧对照 ----------------
def run_frames(args, out_dir: str) -> dict:
    """帧级对照：同一帧原图，板端 json vs PC 重跑。返回汇总 dict。"""
    import board_results as br  # 复用它的批次读取（json+同名图，中文路径安全）
    from mp.detect import ModelHub

    frames, recs, meta = br.load_batch(args.dir)
    if not frames:
        print("在 {} 下没找到 grid_r*.json + 同名图".format(args.dir))
        return {}
    keys = sorted(frames)
    if args.limit and args.limit > 0:
        keys = keys[: args.limit]
    print(
        "载入 {} 帧（本次对照 {} 帧）  板端: model={} csc={}".format(
            len(frames), len(keys), meta.get("model"), meta.get("csc")
        )
    )

    # conf 口径：--conf 0 表示跟着板端 json 走（取各帧最小值先粗筛，再逐帧过滤）
    per_conf = {}
    for k in keys:
        try:
            per_conf[k] = float(recs[k].get("conf") or 0.25)
        except (TypeError, ValueError):
            per_conf[k] = 0.25
    model_conf = float(args.conf) if args.conf > 0 else min(per_conf.values())
    print(
        "PC 模型: {}  conf={}  tile={} overlap={}  逐帧过滤 conf 取板端记录".format(
            args.model, model_conf, args.tile, args.overlap
        )
    )

    try:
        hub = ModelHub(name=args.model, imgsz=args.imgsz, conf=model_conf, iou=args.iou).load()
    except (FileNotFoundError, RuntimeError, ImportError) as exc:
        print("模型加载失败：{}".format(exc))
        return {"error": str(exc)}
    print(
        "PC 模型: {}  任务={}  imgsz={}  类别={}".format(hub.path, hub.task, hub.imgsz, hub.names)
    )

    mark_dir = os.path.join(out_dir, "marked")
    if not args.no_mark:
        try:
            os.makedirs(mark_dir, exist_ok=True)
        except OSError as exc:
            print("对照图目录建不了 {}：{}（跳过写图）".format(mark_dir, exc))
            args.no_mark = True

    frame_rows, pair_rows = [], []
    tot = {"board": 0, "pc": 0, "matched": 0, "board_only": 0, "pc_only": 0, "cls_agree": 0}
    ious: list[float] = []
    score_gap: list[float] = []
    ms_list: list[float] = []

    for n, k in enumerate(keys, 1):
        img = frames[k]
        rec = recs[k]
        mode = pick_mode(args.pc_csc, rec, img)
        b_list = board_boxes(rec)
        p_dets = pc_detect_tiled(hub, img, args.tile, args.overlap, mode)
        fconf = per_conf[k]
        if args.conf > 0:
            fconf = float(args.conf)
        p_list = [
            {
                "box": [d.x1, d.y1, d.x2, d.y2],
                "score": float(d.conf),
                "cls": int(d.cls),
                "name": str(d.name),
            }
            for d in p_dets
            if float(d.conf) >= fconf
        ]
        pairs, only_b, only_p = match_boxes(b_list, p_list, args.iou_match)
        ms = float(rec.get("infer_ms") or 0.0)

        agree = sum(1 for i, j, _v in pairs if b_list[i]["cls"] == p_list[j]["cls"])
        tot["board"] += len(b_list)
        tot["pc"] += len(p_list)
        tot["matched"] += len(pairs)
        tot["board_only"] += len(only_b)
        tot["pc_only"] += len(only_p)
        tot["cls_agree"] += agree
        ious.extend(v for _i, _j, v in pairs)
        score_gap.extend(abs(b_list[i]["score"] - p_list[j]["score"]) for i, j, _v in pairs)
        ms_list.append(ms)

        frame_rows.append(
            {
                "frame": os.path.basename(rec.get("image") or (rec.get("tag", "r") + ".jpg")),
                "board_n": len(b_list),
                "pc_n": len(p_list),
                "matched": len(pairs),
                "mean_iou": round(float(np.mean([v for _i, _j, v in pairs])), 3) if pairs else 0.0,
                "board_only": len(only_b),
                "pc_only": len(only_p),
                "cls_agree": agree,
                "csc": mode,
                "board_conf": fconf,
                "board_ms": round(ms, 1),
            }
        )
        for i, j, v in pairs:
            b, p = b_list[i], p_list[j]
            cx = (b["box"][0] + b["box"][2]) / 2.0
            cy = (b["box"][1] + b["box"][3]) / 2.0
            pair_rows.append(
                {
                    "frame": frame_rows[-1]["frame"],
                    "board_idx": i,
                    "pc_idx": j,
                    "iou": round(v, 3),
                    "board_score": round(b["score"], 3),
                    "pc_score": round(p["score"], 3),
                    "board_cls": b["name"],
                    "pc_cls": p["name"],
                    "cls_agree": int(b["cls"] == p["cls"]),
                    "cx": round(cx, 1),
                    "cy": round(cy, 1),
                }
            )

        if not args.no_mark:
            mark = img.copy()
            for i, _j, v in pairs:
                bb = b_list[i]["box"]
                cv2.rectangle(
                    mark, (int(bb[0]), int(bb[1])), (int(bb[2]), int(bb[3])), (0, 255, 0), 2
                )
                cv2.putText(
                    mark,
                    "IoU {:.2f}".format(v),
                    (int(bb[0]), int(bb[1]) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA,
                )
            for i in only_b:
                bb = b_list[i]["box"]
                cv2.rectangle(
                    mark, (int(bb[0]), int(bb[1])), (int(bb[2]), int(bb[3])), (0, 140, 255), 2
                )
                cv2.putText(
                    mark,
                    "B",
                    (int(bb[0]), int(bb[1]) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 140, 255),
                    1,
                    cv2.LINE_AA,
                )
            for j in only_p:
                bb = p_list[j]["box"]
                cv2.rectangle(
                    mark, (int(bb[0]), int(bb[1])), (int(bb[2]), int(bb[3])), (255, 128, 0), 2
                )
                cv2.putText(
                    mark,
                    "P",
                    (int(bb[0]), int(bb[1]) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 128, 0),
                    1,
                    cv2.LINE_AA,
                )
            cv2.putText(
                mark,
                "board {}  pc {}  match {}  (green=match orange=board-only blue=pc-only)".format(
                    len(b_list), len(p_list), len(pairs)
                ),
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            imwrite_u(os.path.join(mark_dir, "mark_{}".format(frame_rows[-1]["frame"])), mark)

        print(
            "  [{}/{}] {}  板端 {} / PC {} / 匹配 {}  平均IoU {}".format(
                n,
                len(keys),
                frame_rows[-1]["frame"],
                len(b_list),
                len(p_list),
                len(pairs),
                frame_rows[-1]["mean_iou"],
            )
        )

    _write_csv(
        os.path.join(out_dir, "compare_frames.csv"),
        list(frame_rows[0].keys()) if frame_rows else [],
        frame_rows,
    )
    _write_csv(
        os.path.join(out_dir, "compare_pairs.csv"),
        list(pair_rows[0].keys()) if pair_rows else [],
        pair_rows,
    )

    summary = {
        "tot": tot,
        "ious": ious,
        "score_gap": score_gap,
        "board_ms": float(np.mean(ms_list)) if ms_list else 0.0,
        "n_frames": len(keys),
        "frame_rows": frame_rows,
        "model_conf": model_conf,
    }
    return summary


# ---------------- 拼接后总颗粒数对照 ----------------
def run_global(args) -> dict:
    """全局对照：板端 Voronoi 去重后的颗粒数 vs 拼接图切 4×4 的总数。"""
    import board_results as br
    from mp.detect import ModelHub
    from mp.preprocess import slice_blocks

    frames, recs, meta = br.load_batch(args.dir)
    if not frames:
        return {}
    rows = max(k[0] for k in frames)
    cols = max(k[1] for k in frames)
    pitch = args.pitch
    sess = os.path.join(args.dir, "scan_session.json")
    if pitch is None and os.path.isfile(sess):
        try:
            with open(sess, encoding="utf-8") as f:
                pitch = float(json.load(f).get("pitch_mm", 5.0))
        except (OSError, ValueError, TypeError):
            pitch = 5.0
    pitch = 5.0 if pitch is None else float(pitch)

    print("拼接 {} 帧 {}×{} 步距 {:.2f}mm …".format(len(frames), rows, cols, pitch))
    st, canvas = br.stitch(frames, pitch, cols, rows)
    ch, cw = canvas.shape[:2]
    print("画布 {}×{}  配准残差 RMS {}".format(cw, ch, st.rms))

    # --- 板端：框搬全局 + Voronoi 去重（与 board_results 同规则）---
    boxes_global = []
    for key, rec in recs.items():
        if key not in st.frames:
            continue
        ox, oy, _w, _h = br.frame_offset(st, key)
        for bb, sc in zip(
            rec.get("boxes") or [], rec.get("scores") or [0] * len(rec.get("boxes") or [])
        ):
            boxes_global.append(
                (key, [bb[0] + ox, bb[1] + oy, bb[2] + ox, bb[3] + oy], float(sc), 0, 0)
            )
    n_raw = len(boxes_global)
    b_keep, n_drop = br.keep_by_voronoi(st, boxes_global)
    print("板端框：原始 {} → Voronoi 去重后 {}".format(n_raw, len(b_keep)))

    # --- PC：同一张画布切 4×4 逐块推理 ---
    hub_conf = float(args.conf) if args.conf > 0 else 0.25
    try:
        hub = ModelHub(name=args.model, imgsz=args.imgsz, conf=hub_conf, iou=args.iou).load()
    except (FileNotFoundError, RuntimeError, ImportError) as exc:
        print("模型加载失败：{}".format(exc))
        return {}
    canvas_mode = pick_mode(args.pc_csc, recs[next(iter(recs))], canvas)
    feed = pc_preprocess(np.ascontiguousarray(canvas), canvas_mode)
    p_boxes = []
    for name, gx0, gy0, block in slice_blocks(feed, args.global_grid, 0.0):
        for d in hub.detect(block, block=name, ox=gx0, oy=gy0):
            p_boxes.append([d.x1, d.y1, d.x2, d.y2])
    print("PC 切线：{}×{} 切块 → 检出 {}".format(args.global_grid, args.global_grid, len(p_boxes)))

    # --- 两边在同一画布坐标系下再匹配一次（看总数差是「漏」还是「多」）---
    b_list = [{"box": it[1]} for it in b_keep]
    p_list = [{"box": bb} for bb in p_boxes]
    pairs, only_b, only_p = match_boxes(b_list, p_list, args.iou_match)
    px = args.px_per_mm if args.px_per_mm > 0 else DEFAULT_PX_PER_MM
    return {
        "canvas": (cw, ch),
        "rms": st.rms,
        "pitch": pitch,
        "board_raw": n_raw,
        "board_n": len(b_keep),
        "board_drop": n_drop,
        "pc_n": len(p_boxes),
        "matched": len(pairs),
        "board_only": len(only_b),
        "pc_only": len(only_p),
        "mean_iou": float(np.mean([v for _i, _j, v in pairs])) if pairs else 0.0,
        "px_per_mm": px,
    }


# ---------------- 输出 ----------------
def _write_csv(path: str, fields: list[str], rows: list[dict]) -> None:
    if not fields:
        return
    try:
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print("已写", path)
    except OSError as exc:
        print("CSV 写失败 {}：{}".format(path, exc))


def judge(summary: dict) -> list[str]:
    """把「差多少算正常、差多少要查」写成能直接读的结论。"""
    tot = summary["tot"]
    b, p, m = tot["board"], tot["pc"], tot["matched"]
    if b == 0 and p == 0:
        return ["两边都 0 检出：先确认这批帧本身有没有颗粒（看图 / 用像素分割复核）。"]
    if b == 0:
        return [
            "板端 0 检出而 PC 有 {} 个 → 板端通道/om 后处理有问题，别用板端数；".format(p),
            "先查 app.log 的两行（识别开、通道模式），再按 g3 → gray 试。",
        ]
    if p == 0:
        return [
            "PC 0 检出而板端有 {} 个 → PC 侧通道没复现对（试 --pc-csc g3），".format(b),
            "或模型路径/权重不对（用 --model 指定 .pt）。",
        ]
    rate_b = m / b
    rate_p = m / p
    mean_iou = float(np.mean(summary["ious"])) if summary["ious"] else 0.0
    lines = [
        "匹配率：板端 {:.0%}（{}/{}）  PC {:.0%}（{}/{}）  平均IoU {:.2f}  中位IoU {:.2f}".format(
            rate_b,
            m,
            b,
            rate_p,
            m,
            p,
            mean_iou,
            float(np.median(summary["ious"])) if summary["ious"] else 0.0,
        ),
    ]
    if rate_b >= 0.8 and mean_iou >= 0.6:
        lines.append("判读：两边基本一致 → 可以用板端数报数，PC 只做拼接+统计。")
    elif rate_b >= 0.5:
        lines.append(
            "判读：部分不一致（10~20% 属正常口径差）。看 compare_pairs.csv 的 board_score，"
        )
        lines.append("      独有框若集中在低分（<0.35），是阈值边界抖动，不是模型坏了。")
    else:
        lines.append("判读：不一致明显（>2 倍差异就不用继续核 IoU）。优先怀疑：")
        lines.append("      ① 通道：板端 g3 vs PC rgb（用 --pc-csc g3 / rgb 各跑一次对比）")
        lines.append("      ② tile 是否真的生效（PC 侧 --tile 640 --overlap 128 要与板端一致）")
        lines.append("      ③ imgsz：荧光模型训练 640，别拉到 1024")
    if summary["score_gap"]:
        lines.append(
            "分数差：平均 {:.3f}（同一颗粒两边给的置信度差，>0.2 说明 om 转换有掉点）".format(
                float(np.mean(summary["score_gap"]))
            )
        )
    lines.append(
        "板端单帧推理耗时：平均 {:.0f}ms（PC/CPU 的单帧耗时不参与比较，仅记录）".format(
            summary["board_ms"]
        )
    )
    return lines


def write_report(path: str, args, summary: dict, glob_res: dict) -> None:
    tot = summary["tot"] if summary else {"board": 0, "pc": 0, "matched": 0}
    lines = [
        "板端 vs PC 对照报告（tools/compare_board_pc.py）",
        "=" * 52,
        "批次目录: {}".format(args.dir),
        "帧数: {}".format(summary.get("n_frames", 0) if summary else 0),
        "PC 模型: {}  conf={}  tile={} overlap={}".format(
            args.model, summary.get("model_conf", 0) if summary else 0, args.tile, args.overlap
        ),
        "通道口径: pc-csc={}（board=复现板端 json 记录的模式）".format(args.pc_csc),
        "匹配阈值: IoU >= {}".format(args.iou_match),
        "",
        "一、帧级对照（同一帧原图，两边各自出框）",
        "  " + "-" * 48,
        "  板端 {}   PC {}   匹配 {}   板端独有 {}   PC 独有 {}".format(
            tot["board"],
            tot["pc"],
            tot["matched"],
            tot["board_only"],
            tot["pc_only"],
        ),
    ]
    lines.extend("  " + s for s in judge(summary) if summary)
    if summary and summary.get("frame_rows"):
        bad = sorted(
            summary["frame_rows"],
            key=lambda r: r["matched"] - max(r["board_n"], r["pc_n"]),
        )[:3]
        lines.append("")
        lines.append("  差异最大的 3 帧（先看这几张 marked/ 图）：")
        for r in bad:
            lines.append(
                "    {}  板端 {} / PC {} / 匹配 {}  平均IoU {}".format(
                    r["frame"], r["board_n"], r["pc_n"], r["matched"], r["mean_iou"]
                )
            )

    if glob_res:
        px = glob_res["px_per_mm"]
        lines.extend(
            [
                "",
                "二、拼接后总颗粒数对照（--global）",
                "  " + "-" * 48,
                "  画布 {}×{}  步距 {:.2f}mm  配准残差 RMS {}px".format(
                    glob_res["canvas"][0],
                    glob_res["canvas"][1],
                    glob_res["pitch"],
                    "—" if glob_res["rms"] != glob_res["rms"] else "{:.2f}".format(glob_res["rms"]),
                ),
                "  板端：原始 {} 框 → Voronoi 去重 {} 个（丢 {}）".format(
                    glob_res["board_raw"], glob_res["board_n"], glob_res["board_drop"]
                ),
                "  PC  ：切 {}×{} 共 {} 个".format(
                    args.global_grid, args.global_grid, glob_res["pc_n"]
                ),
                "  同画布再匹配：{} 对  平均IoU {:.2f}  板端独有 {}  PC 独有 {}".format(
                    glob_res["matched"],
                    glob_res["mean_iou"],
                    glob_res["board_only"],
                    glob_res["pc_only"],
                ),
                "  注：成片荧光密集区里框互相重叠，一对一贪心配对会抢对象，",
                "      所以匹配数偏低不代表大量错检 —— 拼接后先看总数比，再看 marked/ 里的逐帧差异。",
                "  换算（{:.1f} px/mm）：1px = {:.2f}μm".format(px, 1000.0 / px),
            ]
        )
        if glob_res["board_n"]:
            ratio = glob_res["pc_n"] / glob_res["board_n"]
            lines.append(
                "  总数比 PC/板端 = {:.2f}×（0.8~1.25 属正常；偏离就是漏检或重复计数）".format(
                    ratio
                )
            )

    lines.extend(
        [
            "",
            "三、口径提醒",
            "  · 对外报数只用一个口径（默认以板端为准），不要两个数并列，答辩会挨问。",
            "  · 荧光模型是 det，不产原生掩膜；面积/粒径是框内局部分割的近似值。",
            "  · 本脚本帧级对照跑的是 CPU 上的 .pt，与 NPU 的 om 存在数值差，",
            "    平均 IoU 0.6~0.8 属正常转换损失，不等于「板端算错了」。",
        ]
    )
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print("\n".join(lines))
        print("\n报告:", path)
    except OSError as exc:
        print("报告写失败 {}：{}".format(path, exc))


def main() -> int:
    ap = argparse.ArgumentParser(description="板端识别 vs PC 识别 对照")
    ap.add_argument("--dir", required=True, help="批次目录（含 grid_rNN_cNN.jpg + 同名 .json）")
    ap.add_argument("--model", default="fluo", help="fluo / vis / 或 .pt 路径（荧光批次用 fluo）")
    ap.add_argument("--conf", type=float, default=0.0, help="PC 侧 conf；0=跟着板端 json 记录走")
    ap.add_argument("--iou", type=float, default=PC_IOT, help="PC 侧 NMS iou（板端同值 0.45）")
    ap.add_argument("--imgsz", type=int, default=0, help="推理尺寸；0=模型训练尺寸（荧光 640）")
    ap.add_argument("--tile", type=int, default=TILE, help="切块边长，与板端一致（640）")
    ap.add_argument("--overlap", type=int, default=OVERLAP, help="块间重叠像素，与板端一致（128）")
    ap.add_argument(
        "--pc-csc",
        default="board",
        choices=["board"] + list(CSC_MODES) + ["auto"],
        help="PC 侧通道口径：board=复现板端 json 记录（默认）；rgb=不修通道的旧口径",
    )
    ap.add_argument("--iou-match", type=float, default=IOU_MATCH, help="配对用的 IoU 阈值")
    ap.add_argument("--limit", type=int, default=0, help="只对照前 N 帧（0=全部）")
    ap.add_argument("--px-per-mm", type=float, default=0.0, help="标定，给 0 用默认 123.5")
    ap.add_argument("--pitch", type=float, default=None, help="步距 mm，默认读 scan_session.json")
    ap.add_argument(
        "--global", dest="do_global", action="store_true", help="追加拼接后总颗粒数对照"
    )
    ap.add_argument("--global-grid", type=int, default=4, help="拼接图切块 N×N（默认 4）")
    ap.add_argument("--out-dir", default=None, help="默认 <dir>/对照_board_vs_pc")
    ap.add_argument("--no-mark", action="store_true", help="不写逐帧对照图")
    args = ap.parse_args()

    if not os.path.isdir(args.dir):
        print("目录不存在：", args.dir)
        return 2
    out_dir = args.out_dir or os.path.join(args.dir, "对照_board_vs_pc")
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        print("输出目录建不了 {}：{}".format(out_dir, exc))
        return 3

    summary = run_frames(args, out_dir)
    if not summary or "error" in summary:
        return 4
    glob_res = run_global(args) if args.do_global else {}
    write_report(os.path.join(out_dir, "compare_report.txt"), args, summary, glob_res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
