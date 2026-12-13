# 模型档案 · Fluorescence（荧光）

> 创建时间：2026-08-11 ｜ 来源：`Fluorescence_model.pt` 内嵌元数据 + ONNX 结构探测

## 基本信息

| 项目 | 值 |
|------|-----|
| 文件名 | `Fluorescence_model.pt` |
| 大小 | 18.33 MB（.pt）/ 36.17 MB（.onnx） |
| 架构 | **YOLO11s**（`yolo11s.yaml`，ultralytics 8.3.180 训练） |
| 任务 | detect（目标检测） |
| 端到端 | ❌ **否**（传统输出，需要 NMS/解码后处理） |
| 训练日期 | 2025-08-29 14:54:03 |
| 训练数据 | `datasets/不同比例/8:2/ratio_data.yaml`（8:2 划分） |
| 训练参数 | epochs=200 ｜ imgsz=640 ｜ batch=17 ｜ optimizer=auto ｜ seed=0 |

## 类别（2 类）

| ID | 名称 |
|----|------|
| 0 | Fiber（纤维） |
| 1 | **Particle（颗粒）** |

## 输入 / 输出结构

| 项 | 名称 | 形状 | dtype |
|----|------|------|-------|
| 输入 | `images` | `[1, 3, 640, 640]` | float32 |
| 输出 | `output0` | `[1, 6, 8400]` | float32 |

### 输出格式解读（传统 YOLO，**与 model_1/model_2 不同**）

```
输出形状 [1, 6, 8400]
  - 6    = 4（xywh 坐标）+ 2（1 个类别的置信度）
  - 8400 = 640×640 输入下所有尺度的 anchor 总数（80×80 + 40×40 + 20×20）
```

**⚠️ 该输出不是端到端 xyxy**：
- 行内 6 列语义为 `[cx, cy, w, h, obj_conf, cls_conf]`（中心点 + 宽高 + 置信度）
- **需要解码**：把 8400 个 anchor 从模型坐标缩放到原图，再做 **NMS**（非极大值抑制）过滤重叠框
- **无法直接复用** `inference/yolo_postprocess.py` 的端到端 `[1,300,6]` xyxy 解析逻辑

### 后处理要求

```python
# 伪代码示意（传统 YOLO 后处理）：
# 1. 先转置/reshape: output[0].T → [8400, 6]
# 2. 按置信度阈值过滤（conf > 0.25）
# 3. 把 [cx,cy,w,h] 转成 [x1,y1,x2,y2]
# 4. 还原到原图坐标（乘 ratio）
# 5. 做 NMS（按类别分组，iou_thres 如 0.45）
# 6. 返回 [x1,y1,x2,y2,conf,cls_id] 供 draw_detections 画框
```

## 与 model_1/model_2 的差异对比

| 对比项 | model_1 / model_2 | **model_3（本模型）** |
|--------|------------------|----------------------|
| 架构 | YOLO26s | **YOLO11s** |
| 类别 | 3 类 Fiber/Film/Foam | **2 类 Fiber/Particle** |
| 输出 | `[1, 300, 6]` 端到端 xyxy | **`[1, 6, 8400]` 传统格式** |
| 后处理 | 直接解析行 | **需解码 + NMS** |

## 下一步（板端部署）

```bash
# atc 转 .om（在 AIpro 上执行）
atc --model="Fluorescence_model.onnx" --framework=5 --output="Fluorescence_model" \
    --soc_version=Ascend310B1 --input_shape="images:1,3,640,640" --input_format=NCHW

# 板端批量推理（注意：需要支持 [1,6,8400] 传统输出的后处理）
python3 infer_batch.py "Fluorescence_model.om" 图片目录 --conf 0.25
```

> ⚠️ **板端推理前必须先改造后处理**：`yolo_postprocess.py` 目前只支持
> `[1,300,6]` 端到端格式。建议在 `yolo_postprocess.py` 中新增
> 传统输出解码分支（或单独写 `postprocess_yolo11_traditional`），
> 让两个模型共用画框逻辑。

## 相关文件

```
model_3_Fluorescence/
├── Fluorescence_model.pt    ← 原始权重（18.3 MB）
├── Fluorescence_model.onnx  ← PC 导出（opset=11, simplify, 36.2 MB）
├── Fluorescence/            ← 训练/测试图片集
└── Fluorescence_model.md    ← 本档案
```

> ℹ️ 训练版本为 ultralytics 8.3.180（较早），导出时用 8.4.91 兼容转换，输出结构与 YOLO11 官方一致。