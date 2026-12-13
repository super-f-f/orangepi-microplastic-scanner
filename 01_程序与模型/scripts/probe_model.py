# -*- coding: utf-8 -*-
"""探测模型信息：best.pt 内嵌元数据 + best.onnx 结构（不跑推理）"""
import os
import sys

BASE = 'C:/Desktop/gongke/orangepi_2026_0803/01_程序与模型'
PT_PATH = os.path.join(BASE, "model_1", "best.pt")
ONNX_PATH = os.path.join(BASE, "model_1", "best.onnx")

print("=" * 60)
print("[1] best.pt 文件信息")
print("=" * 60)
print(f"路径: {PT_PATH}")
print(f"大小: {os.path.getsize(PT_PATH) / 1024 / 1024:.2f} MB")

# 用 torch 直接读取 ckpt（不加载完整模型，快速拿元数据）
import torch
ckpt = torch.load(PT_PATH, map_location="cpu", weights_only=False)
print(f"\nckpt 顶层键: {list(ckpt.keys())}")

model = ckpt.get("model")
if model is not None:
    # 模型架构信息（从 ckpt 的模型对象头部读取，不跑 forward）
    if hasattr(model, "yaml"):
        print(f"\n模型 yaml 配置:")
        print(model.yaml)
    if hasattr(model, "names"):
        print(f"\n类别名表 names: {model.names}")
    if hasattr(model, "task"):
        print(f"任务类型 task: {model.task}")

# 训练参数
train_args = ckpt.get("train_args", {})
if train_args:
    import json
    print(f"\n训练参数 train_args:")
    if isinstance(train_args, bytes):
        try:
            train_args = train_args.decode("utf-8")
        except Exception:
            pass
    if isinstance(train_args, str):
        try:
            train_args = json.loads(train_args)
        except Exception:
            pass
    for k, v in train_args.items():
        print(f"  {k}: {v}")

# 日期与版本
for key in ["date", "version"]:
    v = ckpt.get(key)
    if v:
        print(f"\n{key}: {v}")

print("\n" + "=" * 60)
print("[2] best.onnx 结构")
print("=" * 60)
print(f"大小: {os.path.getsize(ONNX_PATH) / 1024 / 1024:.2f} MB")
try:
    import onnx
    onnx_model = onnx.load(ONNX_PATH)
    print(f"opset: {[o.version for o in onnx_model.opset_import]}")
    print(f"IR 版本: {onnx_model.ir_version}")
    print("\n输入 (name, shape, elem_type):")
    for inp in onnx_model.graph.input:
        dims = [d.dim_value if d.HasField('dim_value') else d.dim_param for d in inp.type.tensor_type.shape.dim]
        print(f"  {inp.name}: {dims}  dtype={inp.type.tensor_type.elem_type} (1=float32)")
    print("\n输出 (name, shape, elem_type):")
    for out in onnx_model.graph.output:
        dims = [d.dim_value if d.HasField('dim_value') else d.dim_param for d in out.type.tensor_type.shape.dim]
        print(f"  {out.name}: {dims}  dtype={out.type.tensor_type.elem_type} (1=float32)")
except ImportError:
    # 备用：onnxruntime 读输入输出
    import onnxruntime as ort
    sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    print("输入:")
    for i in sess.get_inputs():
        print(f"  {i.name}: {i.shape} {i.type}")
    print("输出:")
    for o in sess.get_outputs():
        print(f"  {o.name}: {o.shape} {o.type}")

# 交叉验证：从 onnx 输出维度推断类别数
print("\n" + "=" * 60)
print("[3] 类别数交叉验证")
print("=" * 60)
names = getattr(model, "names", None) if model is not None else None
if names is not None:
    print(f"best.pt names 类别数: {len(names)}")
    print(f"类别列表: {list(names.values()) if isinstance(names, dict) else names}")