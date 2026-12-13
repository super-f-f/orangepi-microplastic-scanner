# -*- coding: utf-8 -*-
"""
摄像头定时抓拍 + 实时识别 - OrangePi AIpro20T 适配版（在家调试模式）

用法（板端，先 export LD_LIBRARY_PATH 并用 /usr/local/miniconda3/bin/python3）:
    python3 scan_capture.py best.om [--camera 0] [--interval 0.5]
        [--out out_capture] [--conf 0.25] [--iou 0.45]
        [--frames 0] [--model-key model_2] [--tile 0] [--overlap 32] [--show]

- 每 interval 秒从摄像头抓一帧 → NPU 推理 → 成对保存 原图 + 标注图（同名时间戳）
- --frames N 拍满 N 帧自动停止（0=直到 Ctrl+C）
- --tile 640 大图切块推理（密集小目标提召回）
- --show 实时弹窗显示（需有显示输出，无头环境别开）
- 返校接电机后：把"定时器触发"换成"电机到位触发"，其余（识别/保存/显示）零改动
"""
import sys
import os

# 强制优先加载完整 acl（conda base 里 acl 缺失/残缺）
sys.path.insert(0, "/usr/local/Ascend/ascend-toolkit/latest/python/site-packages")

import time
import argparse
from datetime import datetime

import numpy as np
import cv2
import acl

# 复用现有链路（同一目录）
from infer_batch import YOLOInference, tile_inference
from yolo_postprocess import _get_class_names, draw_detections


def preprocess_frame(infer, frame):
    """把摄像头帧 letterbox 到 640 并转模型输入 tensor（与 infer_batch.preprocess 一致）"""
    img, ratio, (dw, dh) = infer._letterbox(frame, (640, 640))
    img = img[:, :, ::-1].transpose(2, 0, 1)
    img = np.ascontiguousarray(img).astype(np.float32) / 255.0
    return np.expand_dims(img, 0), ratio, dw, dh


def main():
    parser = argparse.ArgumentParser(description="摄像头定时抓拍+识别 (pyACL)")
    parser.add_argument("model", help=".om 模型路径")
    parser.add_argument("--camera", type=int, default=0, help="摄像头索引 (默认0)")
    parser.add_argument("--interval", type=float, default=0.5, help="抓帧间隔秒 (默认0.5)")
    parser.add_argument("--out", default="out_capture", help="输出目录 (默认 out_capture)")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值")
    parser.add_argument("--frames", type=int, default=0, help="拍 N 帧自动停 (0=无限, 默认0)")
    parser.add_argument("--model-key", default="", help="模型标识 model_1/2/3 (tile模式建议指定)")
    parser.add_argument("--tile", type=int, default=0, help="tile 切块大小 (0=关闭)")
    parser.add_argument("--overlap", type=int, default=32, help="tile 重叠像素")
    parser.add_argument("--show", action="store_true", help="实时弹窗显示 (需显示器)")
    a = parser.parse_args()

    # 类别表 key 推断（同 infer_batch）
    model_key = a.model_key
    if not model_key:
        lower_name = os.path.basename(a.model).lower()
        model_key = "model_3" if "fluo" in lower_name else "model_2"

    # model_3 荧光密集颗粒 → NMS iou 自动 0.9（保留重叠颗粒框）
    if model_key == "model_3" and a.iou == 0.45:
        print("[提示] model_3 荧光密集颗粒 → NMS iou 自动设为 0.9")
        a.iou = 0.9

    infer = YOLOInference(a.model)
    cap = None
    try:
        infer.init()
        print("ACL 环境初始化完成")
        cap = cv2.VideoCapture(a.camera)
        if not cap.isOpened():
            raise RuntimeError(f"无法打开摄像头 index={a.camera}")
        print(f"摄像头已打开 (index={a.camera})")
        os.makedirs(a.out, exist_ok=True)

        n = 0
        total_det = 0
        total_t = 0.0
        print(f"开始抓拍识别: 间隔 {a.interval}s, 输出 {a.out}/ (Ctrl+C 停止)")

        while True:
            if a.frames > 0 and n >= a.frames:
                break
            t0 = time.time()
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[警告] 读帧失败，重试...")
                time.sleep(0.1)
                continue

            # 原图副本（保存用） + 标注图副本（画框用）
            orig = frame.copy()
            annotated = frame.copy()

            if a.tile > 0:
                # ---- 大图切块推理（密集小目标提召回） ----
                boxes, scores, clses, infer_time = tile_inference(
                    infer, annotated, a.tile, a.overlap, a.conf, a.iou
                )
                class_names = _get_class_names(model_key=model_key)
                draw_detections(annotated, boxes, scores, clses, class_names)
            else:
                # ---- 整图推理 ----
                tensor, ratio, dw, dh = preprocess_frame(infer, frame)
                output, infer_time = infer.inference(tensor)
                # postprocess 内部会画框到 annotated 上
                boxes, scores, clses = infer.postprocess(
                    output, annotated, ratio, dw, dh, a.conf, a.iou
                )

            n += 1
            total_det += len(boxes)
            total_t += infer_time
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            orig_path = os.path.join(a.out, f"原图_{ts}.jpg")
            mark_path = os.path.join(a.out, f"标注_{ts}.jpg")
            cv2.imwrite(orig_path, orig)
            cv2.imwrite(mark_path, annotated)
            print(f"[{n}] {ts} 检出 {len(boxes)} 个目标 推理 {infer_time:.0f}ms"
                  f" → {os.path.basename(orig_path)} / {os.path.basename(mark_path)}")

            if a.show:
                cv2.imshow("capture", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("手动退出")
                    break

            # 维持抓拍间隔（推理耗时计入间隔）
            elapsed = time.time() - t0
            if elapsed < a.interval:
                time.sleep(a.interval - elapsed)

        print(f"\n完成: 共抓拍 {n} 帧, 检出 {total_det} 个目标, "
              f"平均推理 {total_t / max(n, 1):.0f}ms/帧")
    except KeyboardInterrupt:
        print("\n用户中断，已停止")
    finally:
        if cap is not None:
            cap.release()
        infer.cleanup()
        print("资源已释放")


if __name__ == "__main__":
    main()
