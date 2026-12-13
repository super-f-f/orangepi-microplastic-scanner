# -*- coding: utf-8 -*-
"""
YOLO26s 批量推理 - OrangePi AIpro20T 适配版
用法: python3 infer_batch.py best.om 图1.jpg 图2.jpg ... [out_dir]
每张图输出: out_dir/原名_out.jpg （默认当前目录）
"""
import sys
import os

# 强制优先加载完整 acl（conda base 里 acl 缺失/残缺）
sys.path.insert(0, "/usr/local/Ascend/ascend-toolkit/latest/python/site-packages")

import numpy as np
import cv2
import acl
import time
import argparse

# 公共后处理模块（同一目录，支持端到端 1800 / 传统 50400 两种格式）
from yolo_postprocess import postprocess, draw_detections, _get_class_names


class YOLOInference:
    def __init__(self, model_path, device_id=0):
        self.model_path = model_path
        self.device_id = device_id
        self.model_id = None
        self.desc = None
        self.context = None
        self.input_ptr = None
        self.output_ptr = None
        self.input_ds = None
        self.output_ds = None

    def init(self):
        ret = acl.init()
        if ret != 0:
            raise RuntimeError(f"acl.init failed: {ret}")
        ret = acl.rt.set_device(self.device_id)
        if ret != 0:
            raise RuntimeError(f"set_device failed: {ret}")
        self.context, ret = acl.rt.create_context(self.device_id)
        if ret != 0:
            raise RuntimeError(f"create_context failed: {ret}")
        self._load_model()
        self._alloc_memory()

    def _load_model(self):
        self.model_id, ret = acl.mdl.load_from_file(self.model_path)
        if ret != 0:
            raise RuntimeError(f"load model failed: {ret}")
        self.desc = acl.mdl.create_desc()
        ret = acl.mdl.get_desc(self.desc, self.model_id)
        if ret != 0:
            raise RuntimeError(f"get_desc failed: {ret}")
        self.input_size = acl.mdl.get_input_size_by_index(self.desc, 0)
        self.output_size = acl.mdl.get_output_size_by_index(self.desc, 0)
        self.output_num = acl.mdl.get_num_outputs(self.desc)
        print(f"输入大小: {self.input_size}, 输出个数: {self.output_num}, 输出大小: {self.output_size}")

    def _alloc_memory(self):
        self.input_ptr, ret = acl.rt.malloc(self.input_size, 2)
        if ret != 0:
            raise RuntimeError(f"malloc input failed: {ret}")
        self.output_ptr, ret = acl.rt.malloc(self.output_size, 2)
        if ret != 0:
            raise RuntimeError(f"malloc output failed: {ret}")

    def preprocess(self, image_path):
        img0 = cv2.imread(image_path)
        if img0 is None:
            raise ValueError(f"无法读取图片: {image_path}")
        img, ratio, (dw, dh) = self._letterbox(img0, (640, 640))
        img = img[:, :, ::-1].transpose(2, 0, 1)
        img = np.ascontiguousarray(img).astype(np.float32) / 255.0
        tensor = np.expand_dims(img, 0)
        return img0, tensor, ratio, dw, dh

    def preprocess_tile(self, tile_img):
        """对 640x640 切块做预处理，返回 tensor（已填边、无需 letterbox）"""
        img = tile_img[:, :, ::-1].transpose(2, 0, 1)
        img = np.ascontiguousarray(img).astype(np.float32) / 255.0
        return np.expand_dims(img, 0)

    def _letterbox(self, img, new_shape=(640, 640), color=(114, 114, 114)):
        shape = img.shape[:2]
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
        dw, dh = dw // 2, dh // 2
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right,
                                 cv2.BORDER_CONSTANT, value=color)
        return img, r, (dw, dh)

    def inference(self, tensor):
        input_data = tensor.tobytes()
        host_ptr = acl.util.bytes_to_ptr(input_data)
        ret = acl.rt.memcpy(self.input_ptr, self.input_size,
                            host_ptr, self.input_size, 0)
        if ret != 0:
            raise RuntimeError(f"memcpy H2D failed: {ret}")
        in_buf = acl.create_data_buffer(self.input_ptr, self.input_size)
        out_buf = acl.create_data_buffer(self.output_ptr, self.output_size)
        self.input_ds = acl.mdl.create_dataset()
        self.output_ds = acl.mdl.create_dataset()
        self.input_ds, ret = acl.mdl.add_dataset_buffer(self.input_ds, in_buf)
        if ret != 0:
            raise RuntimeError(f"add input buffer failed ret={ret}")
        self.output_ds, ret = acl.mdl.add_dataset_buffer(self.output_ds, out_buf)
        if ret != 0:
            raise RuntimeError(f"add output buffer failed ret={ret}")
        start_time = time.time()
        ret = acl.mdl.execute(self.model_id, self.input_ds, self.output_ds)
        if ret != 0:
            raise RuntimeError(f"acl.mdl.execute failed ret={ret}")
        inference_time = (time.time() - start_time) * 1000
        out_bytes = acl.util.ptr_to_bytes(self.output_ptr, self.output_size)
        out_np = np.frombuffer(out_bytes, dtype=np.float32)
        acl.destroy_data_buffer(in_buf)
        acl.destroy_data_buffer(out_buf)
        return out_np, inference_time

    def postprocess(self, output, img0, ratio, dw, dh, conf_thres=0.25, iou_thres=0.45):
        """后处理：使用公共模块 yolo_postprocess（向量化 + clip + 类别名）
        自动识别输出格式（1800=端到端 / 50400=传统）并选对应类别表
        """
        boxes, scores, clses = postprocess(
            output, img0.shape, ratio, dw, dh, conf_thres, iou_thres
        )
        class_names = _get_class_names(output_len=len(output))
        draw_detections(img0, boxes, scores, clses, class_names)
        return boxes, scores, clses

    def cleanup(self):
        if self.input_ds is not None:
            try:
                acl.mdl.destroy_dataset(self.input_ds)
            except Exception:
                pass
        if self.output_ds is not None:
            try:
                acl.mdl.destroy_dataset(self.output_ds)
            except Exception:
                pass
        if self.input_ptr is not None:
            acl.rt.free(self.input_ptr)
        if self.output_ptr is not None:
            acl.rt.free(self.output_ptr)
        if self.desc is not None:
            acl.mdl.destroy_desc(self.desc)
        if self.model_id is not None:
            acl.mdl.unload(self.model_id)
        if self.context is not None:
            acl.rt.destroy_context(self.context)
            acl.rt.reset_device(self.device_id)
        acl.finalize()


def tile_inference(infer, img0, tile_size, overlap, conf_thres, iou_thres):
    """tile 切块推理：大图切 640 块分别推理 → 合并 → 全局 NMS
    返回 (boxes, scores, clses)，坐标已还原到原图
    """
    H, W = img0.shape[:2]
    step = tile_size - overlap
    merged = []  # [x1,y1,x2,y2,conf,cls]
    total_time = 0.0

    for y0 in range(0, H, step):
        for x0 in range(0, W, step):
            y1 = min(y0 + tile_size, H)
            x1 = min(x0 + tile_size, W)
            # 填边保证块大小 = tile_size
            tile = np.full((tile_size, tile_size, 3), 114, dtype=np.uint8)
            tile[:y1 - y0, :x1 - x0] = img0[y0:y1, x0:x1]
            tensor = infer.preprocess_tile(tile)
            out, t = infer.inference(tensor)
            total_time += t
            # 块内推理（ratio=1, dw=dh=0，已填边无需 letterbox 反变换）
            b, s, c = postprocess(out, (tile_size, tile_size), 1.0, 0, 0,
                                  conf_thres=conf_thres, iou_thres=iou_thres)
            for (bx1, by1, bx2, by2), conf, cl in zip(b, s, c):
                ox1, oy1 = max(0, bx1 + x0), max(0, by1 + y0)
                ox2, oy2 = min(W, bx2 + x0), min(H, by2 + y0)
                if ox2 > ox1 and oy2 > oy1:
                    merged.append([ox1, oy1, ox2, oy2, conf, cl])

    # 跨块全局 NMS 去重
    boxes = []
    scores = []
    clses = []
    if merged:
        bl = [m[:4] for m in merged]
        sl = [m[4] for m in merged]
        cl = [m[5] for m in merged]
        idx = cv2.dnn.NMSBoxes(bl, sl, conf_thres, iou_thres)
        if len(idx) > 0:
            idx = idx.flatten()
            boxes = [bl[i] for i in idx]
            scores = [sl[i] for i in idx]
            clses = [cl[i] for i in idx]
    return boxes, scores, clses, total_time


def main():
    parser = argparse.ArgumentParser(description="YOLO26s pyACL 批量推理")
    parser.add_argument("model", help=".om 模型路径")
    parser.add_argument("images", nargs="+", help="输入图片列表")
    parser.add_argument("--out", default=".", help="输出目录 (默认当前目录)")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值 (默认0.25)")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值 (默认0.45)")
    parser.add_argument("--tile", type=int, default=0, help="tile 切块大小 (默认0=关闭；如640)")
    parser.add_argument("--overlap", type=int, default=32, help="tile 重叠像素 (默认32)")
    parser.add_argument("--model-key", default="", help="模型标识: model_1/model_2/model_3 (用于类别名选择，tile模式建议指定)")
    a = parser.parse_args()

    model_path = a.model
    img_paths = a.images
    out_dir = a.out
    os.makedirs(out_dir, exist_ok=True)

    # 类别表 key：优先 --model-key，否则从模型文件名推断
    model_key = a.model_key
    if not model_key:
        lower_name = os.path.basename(model_path).lower()
        if "fluo" in lower_name:
            model_key = "model_3"
        else:
            model_key = "model_2"  # Visible / best 均按 model_1/2 表（Fiber/Film/Foam）

    # 关键修复：model_3（荧光）密集颗粒重叠，NMS iou 默认 0.45 会合并掉重叠框
    # → 自动提高到 0.9（实测 m3_iou90 完美：54 个全框出；用户仍可用 --iou 覆盖）
    # 端到端 model_1/2 无此问题，保持 0.45 原样
    if model_key == "model_3" and a.iou == 0.45:
        print("[提示] model_3 荧光密集颗粒 → NMS iou 自动设为 0.9（保留重叠颗粒框，实测全框）")
        a.iou = 0.9

    infer = YOLOInference(model_path)
    try:
        infer.init()
        print("ACL环境初始化完成")
        for img_path in img_paths:
            try:
                base = os.path.splitext(os.path.basename(img_path))[0]
                img0 = cv2.imread(img_path)
                if img0 is None:
                    print(f"[{base}] 无法读取图片: {img_path}")
                    continue

                if a.tile > 0:
                    # ---- tile 切块推理模式（密集小目标提召回） ----
                    boxes, scores, clses, infer_time = tile_inference(
                        infer, img0, a.tile, a.overlap, a.conf, a.iou
                    )
                    output_len = 0  # 类别表用默认（tile 模式不区分格式）
                else:
                    # ---- 整图推理模式 ----
                    img0, tensor, ratio, dw, dh = infer.preprocess(img_path)
                    output, infer_time = infer.inference(tensor)
                    boxes, scores, clses = infer.postprocess(
                        output, img0, ratio, dw, dh, a.conf, a.iou
                    )
                    output_len = len(output)

                class_names = _get_class_names(model_key=model_key, output_len=output_len)
                draw_detections(img0, boxes, scores, clses, class_names)
                out_path = os.path.join(out_dir, f"{base}_out.jpg")
                cv2.imwrite(out_path, img0)
                print(f"[{base}] 检出 {len(boxes)} 个目标 (conf>{a.conf}), 耗时 {infer_time:.2f}ms, 已保存 {out_path}")
                for (x1, y1, x2, y2), conf, c in zip(boxes, scores, clses):
                    name = class_names[c] if 0 <= c < len(class_names) else f"cls{c}"
                    print(f"    {name} conf={conf:.2f} box=({x1:.0f},{y1:.0f})-({x2:.0f},{y2:.0f})")
            except Exception as e:
                print(f"[{img_path}] 处理失败: {e}")
    finally:
        infer.cleanup()
        print("资源已释放")


if __name__ == "__main__":
    main()