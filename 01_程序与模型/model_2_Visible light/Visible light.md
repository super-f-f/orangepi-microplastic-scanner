# 模型档案 · Visible light（可见光）

> 创建时间：2026-08-11 ｜ 来源：`Visible light.pt` 内嵌元数据 + ONNX 结构探测

## 基本信息

| 项目 | 值 |
|------|-----|
| 文件名 | `Visible light.pt` |
| 大小 | 19.43 MB（.pt）/ 36.40 MB（.onnx） |
| 架构 | **YOLO26s**（`yolo26s.yaml`，ultralytics 8.4.90 训练） |
| 任务 | detect（目标检测） |
| 端到端 | ✅ **end2end=True**（reg_max=1，输出已含 NMS） |
| 训练日期 | 2026-07-12 19:55:54 |
| 训练参数 | epochs=200 ｜ imgsz=640 ｜ batch=24 ｜ optimizer=SGD ｜ device=0 |

## 类别（3 类）

| ID | 名称 |
|----|------|
| 0 | Fiber（纤维） |
| 1 | Film（薄膜） |
| 2 | Foam（泡沫） |

## 输入 / 输出结构

| 项 | 名称 | 形状 | dtype |
|----|------|------|-------|
| 输入 | `images` | `[1, 3, 640, 640]` | float32 |
| 输出 | `output0` | `[1, 300, 6]` | float32 |

### 输出行语义（端到端 xyxy，与 model_1 完全一致）

```
每行 6 列 = [x1, y1, x2, y2, conf, cls_id]
x1,y1 = 左上角，x2,y2 = 右下角（模型输入 640×640 坐标系，需按 ratio 还原到原图）
conf   = 置信度 0~1
cls_id = 0:Fiber 1:Film 2:Foam
```

## 后处理复用结论

- **与 `model_1/best` 输出格式完全一致**（`[1,300,6]` xyxy 端到端）
- 现有后处理 `inference/yolo_postprocess.py`（`postprocess` / `draw_detections`）**可直接复用**，无需修改
- CLASS_NAMES 无需改动（model_1 也是 Fiber/Film/Foam，3 类）

## 下一步（板端部署）

```bash
# atc 转 .om（在 AIpro 上执行）
atc --model="Visible light.onnx" --framework=5 --output="Visible light" \
    --soc_version=Ascend310B1 --input_shape="images:1,3,640,640" --input_format=NCHW

# 板端批量推理（后处理直接复用 yolo_postprocess）
python3 infer_batch.py "Visible light.om" 图片目录 --conf 0.25
```

## 相关文件

```
model_2_Visible light/
├── Visible light.pt          ← 原始权重（19.4 MB）
├── Visible light.onnx        ← PC 导出（opset=11, simplify, 36.4 MB）
├── Visible light/            ← 训练/测试图片集（200+ 张）
└── Visible light.md          ← 本档案
```

> ⚠️ 列序为 xyxy 端到端，**不是 xywh**——解包统一 `x1p, y1p, x2p, y2p, conf, cls_id = row`（列序 bug 曾在 model_1 造成框错位，勿重蹈）。