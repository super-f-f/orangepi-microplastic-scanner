# -*- coding: utf-8 -*-
"""
YOLO11-seg 分割模型推理脚本 - OrangePi AIpro20T 适配版（model_0825 新分割模型）

对应 om：vis_seg.om（可见光）/ fluo_seg.om（荧光）
与 infer_yolo26_acl.py 的区别：
    1. 分割模型有 2 个输出（output0 检测头 + output1 proto masks），需分别 malloc / D2H
    2. 后处理使用 yolo_seg_postprocess.seg_postprocess（mask 重建 + 轮廓），
       类别名为中文 泡沫/碎片/纤维
    3. 支持 --area 输出 mask 面积（微塑料尺寸统计用）

板端 pyACL 限制（同旧脚本）：
    1. 无 execute_v2；使用 acl.mdl.execute(model_id, input_ds, output_ds)
    2. 无 ACL_MEMCPY_* 常量，直接用数值 0:H2D，2:D2H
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

# 分割后处理公共模块（同一目录）
from yolo_seg_postprocess import seg_postprocess, draw_seg, CLASS_NAMES_SEG


class SegInference:
    def __init__(self, model_path, device_id=0):
        self.model_path = model_path
        self.device_id = device_id
        self.model_id = None
        self.desc = None
        self.context = None

        self.input_ptr = None
        self.output_ptrs = []      # [output0_ptr, output1_ptr]
        self.output_sizes = []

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
        self.output_num = acl.mdl.get_num_outputs(self.desc)
        self.output_sizes = [
            acl.mdl.get_output_size_by_index(self.desc, i)
            for i in range(self.output_num)
        ]

        print(f"输入大小: {self.input_size}, 输出个数: {self.output_num}, "
              f"输出大小: {self.output_sizes}")

    def _alloc_memory(self):
        """分配设备内存（输入 + 每个输出各一块）"""
        self.input_ptr, ret = acl.rt.malloc(self.input_size, 2)
        if ret != 0:
            raise RuntimeError(f"malloc input failed: {ret}")

        for i, sz in enumerate(self.output_sizes):
            ptr, ret = acl.rt.malloc(sz, 2)
            if ret != 0:
                raise RuntimeError(f"malloc output[{i}] failed: {ret}")
            self.output_ptrs.append(ptr)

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
        """执行推理：双输出。返回 (out0, out1, 耗时ms)
        out0 (1, 4+nc+nm, 8400) 检测头
        out1 (1, nm, 160, 160)  proto
        """
        input_data = tensor.tobytes()
        host_ptr = acl.util.bytes_to_ptr(input_data)

        # H2D 拷贝，板端无常量，直接写0
        ret = acl.rt.memcpy(self.input_ptr, self.input_size,
                            host_ptr, self.input_size, 0)
        if ret != 0:
            raise RuntimeError(f"memcpy H2D failed: {ret}")

        # 创建输入 dataset
        in_buf = acl.create_data_buffer(self.input_ptr, self.input_size)
        self.input_ds = acl.mdl.create_dataset()
        self.input_ds, ret = acl.mdl.add_dataset_buffer(self.input_ds, in_buf)
        if ret != 0:
            raise RuntimeError(f"add input buffer failed ret={ret}")

        # 创建输出 dataset（两个输出 buffer）
        out_bufs = []
        self.output_ds = acl.mdl.create_dataset()
        for ptr, sz in zip(self.output_ptrs, self.output_sizes):
            buf = acl.create_data_buffer(ptr, sz)
            out_bufs.append(buf)
            self.output_ds, ret = acl.mdl.add_dataset_buffer(self.output_ds, buf)
            if ret != 0:
                raise RuntimeError(f"add output buffer failed ret={ret}")

        # 推理
        start_time = time.time()
        ret = acl.mdl.execute(self.model_id, self.input_ds, self.output_ds)
        if ret != 0:
            raise RuntimeError(f"acl.mdl.execute failed ret={ret}")
        inference_time = (time.time() - start_time) * 1000

        # D2H 回读两个输出（魔术数字2）
        outs = []
        for ptr, sz in zip(self.output_ptrs, self.output_sizes):
            out_bytes = acl.util.ptr_to_bytes(ptr, sz)
            outs.append(np.frombuffer(out_bytes, dtype=np.float32))
        out0 = outs[0].reshape(1, 4 + 3 + 32, 8400)   # (1,39,8400)
        out1 = outs[1].reshape(1, 32, 160, 160)       # (1,32,160,160)

        for buf in out_bufs:
            acl.destroy_data_buffer(buf)
        acl.destroy_data_buffer(in_buf)

        return out0, out1, inference_time

    def postprocess(self, out0, out1, img0, ratio, dw, dh,
                    conf_thres=0.25, iou_thres=0.45):
        """分割后处理：使用公共模块 yolo_seg_postprocess（中文类别名 + mask 重建）"""
        boxes, scores, clses, masks = seg_postprocess(
            out0, out1, img0.shape[:2], ratio, dw, dh,
            conf_thres=conf_thres, iou_thres=iou_thres
        )
        draw_seg(img0, boxes, scores, clses, masks)
        return boxes, scores, clses, masks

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
        for ptr in self.output_ptrs:
            if ptr is not None:
                acl.rt.free(ptr)

        if self.desc is not None:
            acl.mdl.destroy_desc(self.desc)
        if self.model_id is not None:
            acl.mdl.unload(self.model_id)

        if self.context is not None:
            acl.rt.destroy_context(self.context)
            acl.rt.reset_device(self.device_id)
        acl.finalize()


def main():
    parser = argparse.ArgumentParser(description="YOLO11-seg 分割 pyACL 推理（单张）")
    parser.add_argument("model", nargs="?", default="vis_seg.om", help=".om 模型路径")
    parser.add_argument("image", nargs="?", default="test.jpg", help="输入图片")
    parser.add_argument("output", nargs="?", default="out.jpg", help="输出图片")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值 (默认0.25)")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值 (默认0.45)")
    parser.add_argument("--area", action="store_true", help="同时打印 mask 面积(px)")
    args = parser.parse_args()

    infer = SegInference(args.model)

    try:
        infer.init()
        print("ACL环境初始化完成")

        img0, tensor, ratio, dw, dh = infer.preprocess(args.image)
        print(f"输入tensor形状: {tensor.shape}")

        out0, out1, infer_time = infer.inference(tensor)
        print(f"推理耗时: {infer_time:.2f}ms")
        print(f"out0 shape={out0.shape}, out1 shape={out1.shape}")

        boxes, scores, clses, masks = infer.postprocess(
            out0, out1, img0, ratio, dw, dh, args.conf, args.iou
        )
        print(f"检测到 {len(boxes)} 个目标 (conf>{args.conf})")
        for i, (box, conf, c) in enumerate(zip(boxes, scores, clses)):
            line = (f"    [{i}] {CLASS_NAMES_SEG[c]} conf={conf:.2f} "
                    f"box=({box[0]:.0f},{box[1]:.0f})-({box[2]:.0f},{box[3]:.0f})")
            if args.area and len(masks):
                line += f" mask面积={int(masks[i].sum())}px"
            print(line)

        ok, buf = cv2.imencode(".jpg", img0)
        if ok:
            buf.tofile(args.output)
        print(f"结果已保存: {args.output}")

    except Exception as e:
        print(f"推理失败: {e}")
        import traceback
        traceback.print_exc()
    finally:
        infer.cleanup()
        print("资源已释放")


if __name__ == "__main__":
    main()
