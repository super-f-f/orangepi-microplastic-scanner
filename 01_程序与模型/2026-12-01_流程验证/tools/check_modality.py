"""批次模式自检：画面到底是荧光还是可见光，和记录的模式是否一致。

背景：板端的 vis/ir 只切换模型与输出目录，**不控制光源**，界面却标成“光源”。
2026-12-01 荧光-1 就是这样被记成 mode=vis、绑了 vis_seg.om，16 格只出 3 个框。

判据（实测）：荧光图 R 通道均值≈3、B 通道≈255 饱和、G 主导；
可见光图三通道接近中性灰。

用法:
    py 流程验证/tools/check_modality.py --dir 1201实拍/荧光-1
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import cv2
import numpy as np


def imread_u(path):
    buf = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None


def classify(bgr):
    """返回 (实测模式, 说明)。

    实测通道均值（2026-12-01）：
        荧光 R≈0-1  G≈18-70  B≈1     → 只有绿通道有信号
        荧光(白平衡异常时) R≈3  B≈255 饱和，G 主导
        可见光 R≈G≈B≈110-126     → 中性灰
    """
    b = float(np.mean(bgr[:, :, 0]))
    g = float(np.mean(bgr[:, :, 1]))
    r = float(np.mean(bgr[:, :, 2]))
    gmax = max(g, 1e-6)
    # 荧光：只有 G 有信号，R/B 接近 0
    if g > 8 and r < 0.25 * gmax and b < 0.25 * gmax:
        return "ir", "荧光：R={:.0f} B={:.0f} G={:.0f}（仅 G 有信号）".format(r, b, g)
    # 荧光：白平衡异常时 B 饱和、R 极低
    if r < 40 and b > 150 and g > 1.5 * max(r, 1e-6):
        return "ir", "荧光：R={:.0f} B={:.0f} G={:.0f}（R极低、B饱和）".format(r, b, g)
    # 可见光：三通道接近中性
    spread = max(abs(b - g), abs(g - r), abs(b - r)) / gmax
    if spread < 0.15 and g > 40:
        return "vis", "可见光：R={:.0f} G={:.0f} B={:.0f}（三通道接近中性）".format(r, g, b)
    return "?", "无法判定：R={:.0f} G={:.0f} B={:.0f} 通道差异 {:.0%}".format(r, g, b, spread)


def main() -> int:
    ap = argparse.ArgumentParser(description="批次模式自检")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--src", default="01_原图")
    ap.add_argument("--out", default="", help="报告路径，默认 <批次>/数据对比_模式自检.txt")
    a = ap.parse_args()

    src = os.path.join(a.dir, a.src)
    files = sorted(glob.glob(os.path.join(src, "grid_r??_c??.jpg")))
    if not files:
        print("[x] 没有原图:", src)
        return 2
    files = files[:6]
    rec = {}
    js = sorted(glob.glob(os.path.join(a.dir, "02_识别结果", "grid_r01_c01.json")))
    if js:
        try:
            with open(js[0], encoding="utf-8") as fp:
                rec = json.load(fp)
        except (OSError, ValueError):
            rec = {}

    verdicts = []
    for f in files:
        img = imread_u(f)
        if img is None:
            continue
        m, why = classify(img)
        verdicts.append((os.path.basename(f), m, why))
    if not verdicts:
        print("[x] 一张图都没读出来")
        return 2

    kinds = {}
    for _n, m, _w in verdicts:
        kinds[m] = kinds.get(m, 0) + 1
    detected = max(kinds, key=lambda k: kinds[k])
    declared = (rec.get("mode") or "").strip() or "未知"
    model = (rec.get("model") or "").strip() or "未知"

    lines = [
        "批次模式自检（流程验证/tools/check_modality.py）",
        "=" * 56,
        "批次: {}".format(os.path.abspath(a.dir)),
        "抽样帧数: {}".format(len(verdicts)),
        "",
        "板端记录: mode={}  model={}".format(declared, model),
        "画面实测: {}".format(detected),
        "",
        "逐帧判定:",
    ]
    for n, m, why in verdicts:
        lines.append("  {:<20} → {:<4} {}".format(n, m, why))
    lines.append("")
    if detected == "?":
        lines.append("结论: 无法判定，请人工确认光源。")
    elif detected == declared:
        lines.append("结论: 一致，可以按记录的模式使用这批数据。")
    else:
        lines.append("结论: **不一致**。画面是 {}，但板端按 {} 记录并选了 {} 模型。".format(
            "荧光" if detected == "ir" else "可见光", declared, model))
        lines.append("  → 板端识别结果不可信，统计请在本机重跑；")
        lines.append("  → 根因: 板端 vis/ir 只切模型与输出目录，不控制光源，界面却标成「光源」。")
        lines.append("  → 下次扫描前先在屏幕上确认「光源」按钮与实际灯一致。")
    out = a.out or os.path.join(a.dir, "数据对比_模式自检.txt")
    try:
        with open(out, "w", encoding="utf-8") as fp:
            fp.write("\n".join(lines) + "\n")
    except OSError as exc:
        print("[!] 报告写失败:", exc)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())