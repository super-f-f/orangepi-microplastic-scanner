# -*- coding: utf-8 -*-
"""tile 切分有效性验证：大图切 640x640 块分别推理，对比整图检出数
用法: py -3.10 scripts/test_tile.py "<onnx>" "<图片>" [model_key] [--tile 640] [--overlap 32] [--conf 0.25]
"""
import sys
import os

import numpy as np
import cv2
import onnxruntime as ort

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "inference"))
from yolo_postprocess import postprocess, _get_class_names


def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    shape = img.shape[:2]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw, dh = dw // 2, dh // 2
    img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (dw, dh)


def run_one(sess, img):
    """对一张图（已 letterbox 到 640）跑推理并返回 boxes/scores/clses（模型坐标系，未还原）"""
    x = img[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    out = sess.run(None, {"images": np.expand_dims(x, 0)})[0]
    out = out.flatten()
    # 模型坐标（640x640），ratio=1, dw=dh=0
    boxes, scores, clses = postprocess(out, (640, 640), 1.0, 0, 0,
                                       conf_thres=args_conf, model_key=model_key)
    return boxes, scores, clses


def main():
    global model_key, args_conf
    onnx_path = sys.argv[1]
    img_path = sys.argv[2]
    model_key = sys.argv[3] if len(sys.argv) > 3 else None

    tile_size = 640
    if "--tile" in sys.argv:
        tile_size = int(sys.argv[sys.argv.index("--tile") + 1])
    overlap = 32
    if "--overlap" in sys.argv:
        overlap = int(sys.argv[sys.argv.index("--overlap") + 1])
    args_conf = 0.25
    if "--conf" in sys.argv:
        args_conf = float(sys.argv[sys.argv.index("--conf") + 1])

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    img0 = cv2.imread(img_path)
    if img0 is None:
        print(f"无法读取图片: {img_path}")
        return

    H, W = img0.shape[:2]
    cn = _get_class_names(model_key=model_key)
    print(f"模型: {os.path.basename(onnx_path)}  图: {os.path.basename(img_path)}")
    print(f"原图尺寸: {W}x{H}  tile={tile_size}  overlap={overlap}  conf={args_conf}")

    # ---- 1) 整图推理（对照） ----
    img_lb, ratio, (dw, dh) = letterbox(img0)
    boxes_all, scores_all, clses_all = run_one(sess, img_lb)
    print(f"\n[整图推理] 检出 {len(boxes_all)} 个")
    for (x1, y1, x2, y2), conf, c in zip(boxes_all, scores_all, clses_all):
        name = cn[c] if 0 <= c < len(cn) else f"cls{c}"
        print(f"    {name} conf={conf:.2f} box=({x1:.0f},{y1:.0f})-({x2:.0f},{y2:.0f})")

    # ---- 2) tile 切分推理 ----
    step = tile_size - overlap
    tiles = []
    for y0 in range(0, H, step):
        for x0 in range(0, W, step):
            y1 = min(y0 + tile_size, H)
            x1 = min(x0 + tile_size, W)
            # 保证最后一块也有 tile_size（不足补边）
            tile = np.full((tile_size, tile_size, 3), 114, dtype=np.uint8)
            th = y1 - y0
            tw = x1 - x0
            tile[:th, :tw] = img0[y0:y1, x0:x1]
            tiles.append((x0, y0, tile))

    print(f"\n[tile 切分] 切成 {len(tiles)} 块 ({W//step}x{H//step})，逐块推理...")
    merged = []  # (x1,y1,x2,y2,conf,cls, 原图坐标)
    for x0, y0, tile in tiles:
        b, s, c = run_one(sess, tile)
        for (bx1, by1, bx2, by2), conf, cl in zip(b, s, c):
            # tile 内坐标 + tile 偏移 → 原图坐标
            ox1, oy1 = bx1 + x0, by1 + y0
            ox2, oy2 = bx2 + x0, by2 + y0
            # 裁剪到图内
            ox1, ox2 = max(0, ox1), min(W, ox2)
            oy1, oy2 = max(0, oy1), min(H, oy2)
            if ox2 > ox1 and oy2 > oy1:
                merged.append([ox1, oy1, ox2, oy2, conf, cl])

    # 合并 NMS（跨块去重）
    if merged:
        boxes_list = [m[:4] for m in merged]
        scores_list = [m[4] for m in merged]
        clses_list = [m[5] for m in merged]
        indices = cv2.dnn.NMSBoxes(boxes_list, scores_list, args_conf, 0.45)
        if len(indices) > 0:
            indices = indices.flatten()
            merged = [merged[i] for i in indices]
    print(f"[tile 合并] 去重后共 {len(merged)} 个")
    count = {}
    for m in merged:
        name = cn[m[5]] if 0 <= m[5] < len(cn) else f"cls{m[5]}"
        count[name] = count.get(name, 0) + 1
    print(f"    类别分布: {count}")
    for m in merged[:10]:
        name = cn[m[5]] if 0 <= m[5] < len(cn) else f"cls{m[5]}"
        print(f"    {name} conf={m[4]:.2f} box=({m[0]:.0f},{m[1]:.0f})-({m[2]:.0f},{m[3]:.0f})")

    # 保存可视化
    vis = img0.copy()
    for m in merged:
        x1, y1, x2, y2 = int(m[0]), int(m[1]), int(m[2]), int(m[3])
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
    out_path = os.path.join("out_new", "tile_" + os.path.basename(img_path))
    os.makedirs("out_new", exist_ok=True)
    cv2.imwrite(out_path, vis)
    print(f"\n可视化已保存: {out_path}")

    print("\n=== 结论 ===")
    print(f"整图检出: {len(boxes_all)}    tile合并检出: {len(merged)}")
    if len(merged) > len(boxes_all):
        print(f"→ tile 切分检出 +{len(merged) - len(boxes_all)} 个，方案有效！")
    else:
        print("→ tile 切分未提升检出，需调整 tile/overlap 或检查图本身")


if __name__ == "__main__":
    main()