# -*- coding: utf-8 -*-
"""
YOLO26s 推理脚本 - OrangePi AIpro20T 适配版
板端pyACL限制：
1. 无execute_v2；使用 acl.mdl.execute(model_id, input_ds, output_ds)，参数是Dataset对象，不是buffer列表
2. 无ACL_MEMCPY_*常量，直接用数值 0:H2D，2:D2H
3. add_dataset_buffer 返回 (新Dataset对象, ret_code)，必须覆盖
"""
import sys

# 强制优先加载完整 acl（conda base 里 acl 缺失/残缺）
sys.path.insert(0, "/usr/local/Ascend/ascend-toolkit/latest/python/site-packages")

import numpy as np
import cv2
import acl
import time
import argparse
import os

# 公共后处理模块（同一目录）
from yolo_postprocess import postprocess, draw_detections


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
        """初始化ACL环境"""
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
        """加载模型"""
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
        """分配设备内存"""
        self.input_ptr, ret = acl.rt.malloc(self.input_size, 2)
        if ret != 0:
            raise RuntimeError(f"malloc input failed: {ret}")

        self.output_ptr, ret = acl.rt.malloc(self.output_size, 2)
        if ret != 0:
            raise RuntimeError(f"malloc output failed: {ret}")

    def preprocess(self, image_path):
        """图像预处理"""
        img0 = cv2.imread(image_path)
        if img0 is None:
            raise ValueError(f"无法读取图片: {image_path}")

        img, ratio, (dw, dh) = self._letterbox(img0, (640, 640))

        img = img[:, :, ::-1].transpose(2, 0, 1)
        img = np.ascontiguousarray(img).astype(np.float32) / 255.0
        tensor = np.expand_dims(img, 0)

        return img0, tensor, ratio, dw, dh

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
        """执行推理，使用Dataset + acl.mdl.execute"""
        input_data = tensor.tobytes()
        host_ptr = acl.util.bytes_to_ptr(input_data)

        # H2D 拷贝，板端无常量，直接写0
        ret = acl.rt.memcpy(self.input_ptr, self.input_size,
                            host_ptr, self.input_size, 0)
        if ret != 0:
            raise RuntimeError(f"memcpy H2D failed: {ret}")

        # 创建buffer与dataset
        in_buf = acl.create_data_buffer(self.input_ptr, self.input_size)
        out_buf = acl.create_data_buffer(self.output_ptr, self.output_size)

        self.input_ds = acl.mdl.create_dataset()
        self.output_ds = acl.mdl.create_dataset()

        # 关键：add_dataset_buffer返回 (新ds对象, ret)，必须覆盖
        self.input_ds, ret = acl.mdl.add_dataset_buffer(self.input_ds, in_buf)
        if ret != 0:
            raise RuntimeError(f"add input buffer failed ret={ret}")

        self.output_ds, ret = acl.mdl.add_dataset_buffer(self.output_ds, out_buf)
        if ret != 0:
            raise RuntimeError(f"add output buffer failed ret={ret}")

        # 推理：execute接收Dataset对象，不是list！！
        start_time = time.time()
        ret = acl.mdl.execute(self.model_id, self.input_ds, self.output_ds)
        if ret != 0:
            raise RuntimeError(f"acl.mdl.execute failed ret={ret}")
        inference_time = (time.time() - start_time) * 1000

        # D2H回读，魔术数字2
        out_bytes = acl.util.ptr_to_bytes(self.output_ptr, self.output_size)
        out_np = np.frombuffer(out_bytes, dtype=np.float32)

        print(f"模型输出前12个值: {out_np[:12]}")

        acl.destroy_data_buffer(in_buf)
        acl.destroy_data_buffer(out_buf)

        return out_np, inference_time

    def postprocess(self, output, img0, ratio, dw, dh, conf_thres=0.25, iou_thres=0.45):
        """后处理：使用公共模块 yolo_postprocess（向量化 + clip + 类别名）"""
        boxes, scores, clses = postprocess(
            output, img0.shape, ratio, dw, dh, conf_thres, iou_thres
        )
        draw_detections(img0, boxes, scores, clses)
        return boxes, scores, clses

    def cleanup(self):
        """资源逆序释放"""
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


def main():
    parser = argparse.ArgumentParser(description="YOLO26s pyACL 推理（单张）")
    parser.add_argument("model", nargs="?", default="best.om", help=".om 模型路径")
    parser.add_argument("image", nargs="?", default="test.jpg", help="输入图片")
    parser.add_argument("output", nargs="?", default="out.jpg", help="输出图片")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值 (默认0.25)")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值 (默认0.45)")
    args = parser.parse_args()

    model_path = args.model
    img_path = args.image
    out_path = args.output

    infer = YOLOInference(model_path)

    try:
        infer.init()
        print("ACL环境初始化完成")

        img0, tensor, ratio, dw, dh = infer.preprocess(img_path)
        print(f"输入tensor形状: {tensor.shape}")

        output, infer_time = infer.inference(tensor)
        print(f"推理耗时: {infer_time:.2f}ms")

        boxes, scores, clses = infer.postprocess(
            output, img0, ratio, dw, dh, args.conf, args.iou
        )
        print(f"检测到 {len(boxes)} 个目标 (conf>{args.conf})")
        for (x1, y1, x2, y2), conf, c in zip(boxes, scores, clses):
            print(f"    box=({x1:.0f},{y1:.0f})-({x2:.0f},{y2:.0f}) conf={conf:.2f} cls={c}")

        cv2.imwrite(out_path, img0)
        print(f"结果已保存: {out_path}")

    except Exception as e:
        print(f"推理失败: {e}")
        import traceback
        traceback.print_exc()
    finally:
        infer.cleanup()
        print("资源已释放")


if __name__ == "__main__":
    main()