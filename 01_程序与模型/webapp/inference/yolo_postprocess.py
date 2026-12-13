# -*- coding: utf-8 -*-
"""
YOLO onnx 后处理公共模块（支持两种输出格式）
1) 端到端 (1,300,6)：YOLO26s（model_1 / model_2）
   行格式 = [x1, y1, x2, y2, conf, cls]（左上+右下 xyxy）
2) 传统 (1,6,8400)：YOLO11s（model_3）
   行格式 = [cx, cy, w, h, obj_conf, cls_conf]（中心点+宽高，需要解码 + NMS）
自动识别：按输出元素个数判断（1800 → 端到端；50400 → 传统）

脚本共用：
    infer_yolo26_acl.py（pyACL 单张）
    infer_batch.py（pyACL 批量）
"""

import cv2
import numpy as np
from nms_utils import nms_xyxy

# 微塑料类别表（按模型区分；ultralytics best.pt 顺序）
CLASS_NAMES_MAP = {
    "model_1": ["Fiber", "Film", "Foam"],  # 3 类（YOLO26s 端到端）
    "model_2": ["Fiber", "Film", "Foam"],  # 3 类（YOLO26s 端到端）
    "model_3": ["Fiber", "Particle"],  # 2 类（YOLO11s 传统输出）
}
# 默认类别表（兼容旧调用：不传 model_key 时按输出形状自动选择）
DEFAULT_CLASS_NAMES = ["Fiber", "Film", "Foam"]

# 不同类别画不同颜色，便于区分
CLASS_COLORS = [(0, 255, 0), (0, 200, 255), (255, 100, 0), (255, 0, 200), (0, 100, 255)]


def _get_class_names(model_key=None, output_len=None):
    """按模型 key 或输出长度推断类别表"""
    if model_key and model_key in CLASS_NAMES_MAP:
        return CLASS_NAMES_MAP[model_key]
    if output_len is not None:
        # 端到端 (1,300,6) 每行 6 列 → 但类别数无法直接推断；传统 (1,6,8400) 是 2 类
        if output_len == 50400:
            return CLASS_NAMES_MAP["model_3"]
    return DEFAULT_CLASS_NAMES


def postprocess(output, img_shape, ratio, dw, dh, conf_thres=0.25, iou_thres=0.45, model_key=None):
    """输入模型输出平铺数组，返回 (boxes, scores, clses)
    boxes: list of [x1,y1,x2,y2]（已还原到原图坐标并裁剪到图像边界）
    自动识别格式：
      - len==1800  → 端到端 (1,300,6) xyxy
      - len==50400 → 传统 (1,6,8400) xywh，需解码 + NMS
    """
    h, w = img_shape[:2]

    if len(output) == 1800:
        # ---------- 端到端 (1,300,6)：直接解析 ---------------------------------
        pred = output.reshape(1, 300, 6)
        pred = pred[0]  # (300, 6)

        mask = pred[:, 4] >= conf_thres
        if not mask.any():
            return [], [], []
        det = pred[mask]  # (N,6)

        # 向量化坐标还原：x = (xp - dw) / ratio
        coords = (det[:, :4] - np.array([dw, dh, dw, dh])) / ratio

        scores = det[:, 4].astype(float)
        clses = det[:, 5].astype(int)

    elif len(output) == 50400:
        # ---------- 传统 (1, 4+nc, 8400)：解码 + NMS --------------------------
        # YOLO11 anchor-free：每行 = [cx, cy, w, h, cls0, cls1, ...]
        # （前 4 列坐标，后面 nc 列各类别分数，无独立 obj 列）
        pred = output.reshape(1, 6, 8400)
        pred = pred[0].T  # (8400, 6)

        # 类别分数 = 最后一列起 nc 列；取 max 作置信度，argmax 作类别
        cls_scores = pred[:, 4:]  # (8400, nc)
        scores_all = cls_scores.max(axis=1)
        clses_all = cls_scores.argmax(axis=1)
        mask = scores_all >= conf_thres
        if not mask.any():
            return [], [], []
        det = pred[mask]  # (N, 6)
        scores = scores_all[mask].astype(float)
        clses = clses_all[mask].astype(int)

        # xywh → xyxy（模型输入 640×640 坐标系）
        cx, cy, bw, bh = det[:, 0], det[:, 1], det[:, 2], det[:, 3]
        coords = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)

        # 还原到原图坐标（letterbox 反变换）
        coords = (coords - np.array([dw, dh, dw, dh])) / ratio
    else:
        raise ValueError(f"无法识别的输出长度 {len(output)}（期望 1800=端到端 或 50400=传统）")

    # 裁剪到图像边界（杜绝负框/超界框）
    coords[:, [0, 2]] = np.clip(coords[:, [0, 2]], 0, w)
    coords[:, [1, 3]] = np.clip(coords[:, [1, 3]], 0, h)

    boxes = coords.tolist()
    scores = scores.tolist()
    clses = clses.tolist()

    # NMS 去重（标准贪心 NMS，框为 xyxy）
    # 注意：不能用 cv2.dnn.NMSBoxes —— 它要的是 [x, y, w, h]，
    # 传 xyxy 会被当成宽高，导致框被放大、IoU 高估、真实目标被过度抑制。
    if len(boxes) > 0:
        keep = nms_xyxy(boxes, scores, iou_thres=iou_thres)
        boxes = [boxes[i] for i in keep]
        scores = [scores[i] for i in keep]
        clses = [clses[i] for i in keep]

    return boxes, scores, clses


def label_of(cls_id, conf, class_names=None):
    """生成标注文本：类别名 + 置信度"""
    if class_names is None:
        class_names = DEFAULT_CLASS_NAMES
    name = class_names[cls_id] if 0 <= cls_id < len(class_names) else "cls{}".format(cls_id)
    return "{} {:.2f}".format(name, conf)


def draw_detections(img, boxes, scores, clses, class_names=None, show_label=True, box_color=None):
    """把检测结果画到原图上。

    show_label=False 时不写任何文字（板端荧光扫描用：现场只看框，
    类别/置信度都在落盘 json 里，画面上写字反而挡住颗粒）。
    box_color 给定时所有框用同一颜色，不按类别分色。
    """
    if class_names is None:
        class_names = DEFAULT_CLASS_NAMES
    labels = []
    for (x1, y1, x2, y2), conf, c in zip(boxes, scores, clses):
        color = box_color or CLASS_COLORS[c % len(CLASS_COLORS)]
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        if show_label:
            labels.append((label_of(c, conf, class_names), (int(x1), int(y1) - 8), color))
    _put_labels(img, labels)
    return img


def _put_labels(img, items, size=20):
    """批量画标签。items = [(text, (x, y), color_bgr), ...]

    为什么要单独写：cv2.putText 只支持 ASCII，中文类别名（纤维/颗粒）会被画成
    ??????。含中文时整图只转一次 PIL（复用 yolo_seg_postprocess 的字体加载，
    板端有 wqy-microhei），没有字体或纯英文时退回 cv2——换到没有中文字体的
    机器上也不会崩，只是标签退化成英文/乱码。
    """
    if not items:
        return img
    need_pil = any(ord(ch) >= 128 for text, _o, _c in items for ch in text)
    font = None
    if need_pil:
        try:
            from yolo_seg_postprocess import _load_chinese_font

            font = _load_chinese_font(size)
        except Exception:  # noqa: BLE001  字体/依赖缺失不能影响检测
            font = None
    if font is None:
        for text, org, color in items:
            cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return img
    try:
        from PIL import Image, ImageDraw

        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        for text, org, color in items:
            draw.text(
                (org[0], max(0, org[1] - size)),
                text,
                font=font,
                fill=(color[2], color[1], color[0]),  # BGR → RGB
            )
        img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    except Exception:  # noqa: BLE001  PIL 出任何问题都不该让整帧丢标注
        for text, org, color in items:
            cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img
