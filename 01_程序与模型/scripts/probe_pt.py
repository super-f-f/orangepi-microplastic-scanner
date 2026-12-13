# -*- coding: utf-8 -*-
"""探测任意 best.pt 内嵌元数据（不跑推理）
用法: py -3.10 scripts/probe_pt.py "<pt路径>"
"""
import os
import sys
import json

PT_PATH = sys.argv[1]
print("=" * 60)
print("[1] .pt 文件信息")
print("=" * 60)
print(f"路径: {PT_PATH}")
print(f"大小: {os.path.getsize(PT_PATH) / 1024 / 1024:.2f} MB")

import torch
ckpt = torch.load(PT_PATH, map_location="cpu", weights_only=False)
print(f"\nckpt 顶层键: {list(ckpt.keys())}")

model = ckpt.get("model")
if model is not None:
    if hasattr(model, "yaml"):
        print(f"\n模型 yaml 配置:")
        print(model.yaml)
    if hasattr(model, "names"):
        print(f"\n类别名表 names: {model.names}")
    if hasattr(model, "task"):
        print(f"任务类型 task: {model.task}")
    if hasattr(model, "stride"):
        print(f"stride: {model.stride}")

# 训练参数
train_args = ckpt.get("train_args", {})
if train_args:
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
    if isinstance(train_args, dict):
        for k, v in train_args.items():
            print(f"  {k}: {v}")

# 日期与版本
for key in ["date", "version"]:
    v = ckpt.get(key)
    if v:
        print(f"\n{key}: {v}")