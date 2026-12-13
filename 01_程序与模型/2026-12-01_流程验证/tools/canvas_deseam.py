"""去掉拼接硬缝的亮度台阶：接缝两侧线性过渡，避免 rel 分割在缝上生成假细线。

只处理接缝两侧各若干像素，不动其它区域；输出新画布，原总图保留。
用法: py 流程验证/tools/canvas_deseam.py --dir 1201实拍/荧光-1
"""
from __future__ import annotations
import argparse, json, os
import cv2, numpy as np


def seams(positions, fw, fh):
    xs = sorted({round(v[0], 1) for v in positions.values()})
    ys = sorted({round(v[1], 1) for v in positions.values()})
    sx, sy = [], []
    for i in range(len(xs) - 1):
        if xs[i + 1] - xs[i] > fw * 0.2:
            sx.append((xs[i] + xs[i + 1]) / 2.0 + fw / 2.0)
    for i in range(len(ys) - 1):
        if ys[i + 1] - ys[i] > fh * 0.2:
            sy.append((ys[i] + ys[i + 1]) / 2.0 + fh / 2.0)
    return [int(round(v)) for v in sx], [int(round(v)) for v in sy]


def blend_band(img, centers, pad, vertical):
    out = img.astype(np.float32)
    H, W = out.shape[:2]
    limit = H if vertical else W
    for c in centers:
        a, b = max(0, c - pad), min(limit - 1, c + pad)
        if a <= 0 or b >= limit - 1:
            continue
        n = b - a + 1
        t = np.linspace(0.0, 1.0, n + 2)[1:-1].astype(np.float32)
        if vertical:
            lo, hi = out[:, a - 1, :], out[:, b + 1, :]
            band = lo[:, None, :] * (1 - t[None, :, None]) + hi[:, None, :] * t[None, :, None]
            out[:, a:b + 1, :] = band
        else:
            lo, hi = out[a - 1, :, :], out[b + 1, :, :]
            band = lo[None, :, :] * (1 - t[:, None, None]) + hi[None, :, :] * t[:, None, None]
            out[a:b + 1, :, :] = band
    return np.clip(out, 0, 255).astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser(description="接缝亮度台阶过渡（+缝芯填平，避免假目标）")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--canvas", default="")
    ap.add_argument("--pos", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--pad", type=int, default=5)
    ap.add_argument("--core", type=int, default=4,
                    help="缝芯宽度（半宽 px）填为局部背景，使 rel≈1；0=不填")
    a = ap.parse_args()
    canvas = a.canvas or os.path.join(a.dir, "04_拼接", "总图", "总拼接_去重.png")
    pos_p = a.pos or os.path.join(a.dir, "04_拼接", "逐帧位置.json")
    out_p = a.out or os.path.join(a.dir, "04_拼接", "总图", "总拼接_去缝.png")
    img = cv2.imdecode(np.fromfile(canvas, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        print("[x] 读不到画布:", canvas)
        return 2
    try:
        with open(pos_p, encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError) as exc:
        print("[x] 读不到逐帧位置:", exc)
        return 2
    fw, fh = meta["frame_size"]
    sx, sy = seams(meta["pos"], fw, fh)
    print("[i] 竖向接缝 x =", sx)
    print("[i] 横向接缝 y =", sy)
    out = blend_band(img, sx, a.pad, True)
    out = blend_band(out, sy, a.pad, False)
    if a.core > 0:
        # 边缘暗角导致缝两侧整体偏暗，光过渡还会留一道暗槽；把芯部直接填成
        # 局部背景（大核模糊），使 G/blur(G)≈1，通道 A/B 都不会在缝上出目标。
        bg = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 25)
        core = np.clip(bg, 0, 255).astype(np.uint8)
        for c in sx:
            lo, hi = max(0, c - a.core), min(img.shape[1], c + a.core + 1)
            out[:, lo:hi] = core[:, lo:hi]
        for c in sy:
            lo, hi = max(0, c - a.core), min(img.shape[0], c + a.core + 1)
            out[lo:hi, :] = core[lo:hi, :]
        print("[i] 缝芯已填平：竖向 %d 条、横向 %d 条，半宽 %dpx" % (len(sx), len(sy), a.core))
    ok, buf = cv2.imencode(".png", out)
    if not ok:
        print("[x] PNG 编码失败")
        return 2
    buf.tofile(out_p)
    print("[i] 已输出", out_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())