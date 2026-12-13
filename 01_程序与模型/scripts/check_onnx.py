# -*- coding: utf-8 -*-
"""读取 ONNX 输入输出结构（名称/形状/dtype）
用法: py -3.10 scripts/check_onnx.py "<onnx路径>"
"""
import os
import sys

ONNX_PATH = sys.argv[1]
print(f"路径: {ONNX_PATH}")
print(f"大小: {os.path.getsize(ONNX_PATH) / 1024 / 1024:.2f} MB")

import onnx
m = onnx.load(ONNX_PATH)
print(f"opset: {[o.version for o in m.opset_import]}")
print(f"IR 版本: {m.ir_version}")
print("\n输入 (name, shape, elem_type 1=float32):")
for inp in m.graph.input:
    dims = [d.dim_value if d.HasField('dim_value') else d.dim_param for d in inp.type.tensor_type.shape.dim]
    print(f"  {inp.name}: {dims}  dtype={inp.type.tensor_type.elem_type}")
print("\n输出 (name, shape, elem_type 1=float32):")
for out in m.graph.output:
    dims = [d.dim_value if d.HasField('dim_value') else d.dim_param for d in out.type.tensor_type.shape.dim]
    print(f"  {out.name}: {dims}  dtype={out.type.tensor_type.elem_type}")