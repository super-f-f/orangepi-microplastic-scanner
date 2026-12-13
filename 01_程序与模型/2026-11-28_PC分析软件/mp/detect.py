# -*- coding: utf-8 -*-
"""模型加载与批量推理。

两个模型（实测自 MicroplasticDetector 内部）：
    vis   Visible light.pt       segment  泡沫/碎片/纤维   训练尺寸 1024
    fluo  Fluorescence_model.pt  detect   Fiber/Particle    训练尺寸 640

要点：
- 荧光图只能喂 fluo 模型。实测：荧光拼接图切 4×4，fluo 检出 53 个，
  vis 检出 0 个（vis 是可见光训练的分割模型，对纯绿图完全失效）。
- imgsz 默认取模型自己的训练尺寸，不要盲目拉大 —— 偏离训练尺寸通常掉点。
- 荧光模型是 detect 任务，本身不产掩膜；需要面积时用框面积兜底，
  或用 mp.segment 的像素分割另算。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np

DEFAULT_MODEL_DIR = r"C:\Program Files (x86)\MicroplasticDetector\_internal"

MODEL_FILES = {
    "vis": "Visible light.pt",
    "fluo": "Fluorescence_model.pt",
}


@dataclass
class Detection:
    """一个检出。坐标已换算回整图坐标系。"""

    block: str
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls: int
    name: str
    area_px: float
    source: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def eq_d(self) -> float:
        """等效直径（按面积折成等面积圆），像素单位。"""
        return 2.0 * float(np.sqrt(max(self.area_px, 0.0) / np.pi))


def resolve_model(name: str) -> str:
    """把 vis/fluo 或直接路径解析成实际 .pt 路径。"""
    if name in MODEL_FILES:
        path = os.path.join(DEFAULT_MODEL_DIR, MODEL_FILES[name])
        if not os.path.isfile(path):
            raise FileNotFoundError(
                "找不到模型 {}（软件是否装在默认目录？可用 --model 直接给 .pt 路径）".format(path)
            )
        return path
    if os.path.isfile(name):
        return name
    raise FileNotFoundError("无法识别的模型：{}".format(name))


class ModelHub:
    """模型加载 + 推理封装。同一实例可重复用，避免反复加载。"""

    def __init__(
        self,
        name: str = "fluo",
        imgsz: int = 0,
        conf: float = 0.4,
        iou: float = 0.45,
        device: str = "cpu",
    ):
        self.path = resolve_model(name)
        self.conf = float(conf)
        self.iou = float(iou)
        self.device = device
        self._model = None
        self.task = "?"
        self.names: dict[int, str] = {}
        self.train_imgsz = 640
        self.imgsz = int(imgsz) if imgsz > 0 else 0

    def load(self) -> ModelHub:
        from ultralytics import YOLO  # 延迟导入：没有 torch 时也能 import 本模块

        self._model = YOLO(self.path)
        m = self._model
        self.task = getattr(m, "task", "?")
        names = getattr(m, "names", {}) or {}
        self.names = {int(k): str(v) for k, v in names.items()}
        try:
            args = getattr(m, "args", None)
            self.train_imgsz = int(args.get("imgsz")) if args and args.get("imgsz") else 640
        except (AttributeError, TypeError, ValueError):
            self.train_imgsz = 640
        if self.imgsz <= 0:
            self.imgsz = self.train_imgsz
        return self

    def info(self) -> dict:
        return {
            "path": self.path,
            "task": self.task,
            "names": self.names,
            "train_imgsz": self.train_imgsz,
            "imgsz": self.imgsz,
            "conf": self.conf,
            "iou": self.iou,
            "device": self.device,
        }

    def detect(
        self, img: np.ndarray, block: str = "r01c01", ox: int = 0, oy: int = 0, source: str = ""
    ) -> list[Detection]:
        """在单张图上推理，坐标加上 (ox, oy) 换算回整图。"""
        if self._model is None:
            self.load()
        out = list(
            self._model.predict(  # type: ignore[union-attr]
                source=img,
                imgsz=self.imgsz,
                conf=self.conf,
                iou=self.iou,
                device=self.device,
                verbose=False,
            )
        )
        if not out:
            return []
        r = cast(Any, out[0])
        boxes = r.boxes
        if boxes is None or len(boxes) == 0:
            return []

        masks = None
        mr = getattr(r, "masks", None)
        if mr is not None:
            try:
                masks = mr.data.cpu().numpy()
            except (AttributeError, RuntimeError):
                masks = None

        res: list[Detection] = []
        for i in range(len(boxes)):
            bb = boxes.xyxy[i].cpu().numpy()
            sc = float(boxes.conf[i].cpu().numpy())
            cl = int(boxes.cls[i].cpu().numpy())
            if masks is not None and i < len(masks):
                area = float((masks[i] > 0.5).sum())
            else:
                area = float((bb[2] - bb[0]) * (bb[3] - bb[1]))
            res.append(
                Detection(
                    block=block,
                    x1=float(bb[0]) + ox,
                    y1=float(bb[1]) + oy,
                    x2=float(bb[2]) + ox,
                    y2=float(bb[3]) + oy,
                    conf=sc,
                    cls=cl,
                    name=self.names.get(cl, str(cl)),
                    area_px=area,
                    source=source,
                )
            )
        return res


def nms_per_class(dets: list[Detection], iou_thres: float = 0.45) -> list[Detection]:
    """按类别做贪心 NMS。仅在切块有重叠时需要（去跨块重复）。"""
    keep_all: list[Detection] = []
    for cls in {d.cls for d in dets}:
        group = [d for d in dets if d.cls == cls]
        boxes = np.array([[d.x1, d.y1, d.x2, d.y2] for d in group], dtype=np.float32)
        scores = np.array([d.conf for d in group], dtype=np.float32)
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        order = scores.argsort()[::-1]
        keep: list[int] = []
        while order.size:
            i = int(order[0])
            keep.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(x1[i], x1[rest])
            yy1 = np.maximum(y1[i], y1[rest])
            xx2 = np.minimum(x2[i], x2[rest])
            yy2 = np.minimum(y2[i], y2[rest])
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            union = areas[i] + areas[rest] - inter
            iou = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
            order = rest[iou <= iou_thres]
        keep_all.extend(group[k] for k in keep)
    return keep_all
