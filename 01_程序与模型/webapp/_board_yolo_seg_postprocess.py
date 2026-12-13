# -*- coding: utf-8 -*-
"""
YOLO11-seg 分割模型 后处理公共模块（model_0825 新分割模型专用）

适配两个新分割模型（原 Visible light(1).pt / Fluorescence_model(1).pt，
已转 om：vis_seg.om / fluo_seg.om；onnx：Visible light.onnx / Fluorescence_model.onnx）

模型输出（双输出，不同于旧检测模型的单输出）：
    output0 (1, 4+nc+nm, 8400)：每行 = [cx, cy, w, h, cls0, cls1, ..., mask0..mask_nm-1]
        4 坐标(xywh) + nc 类别分数 + nm 个 mask 系数
    output1 (1, nm, 160, 160)：proto 掩膜原型（nm 个 160x160 底图）

流程：
    1) output0 解码：xywh -> xyxy，类别 = argmax(类别列)，置信度 = max(类别列)
    2) 置信度阈值过滤 -> 对框做 NMS 去重
    3) mask 重建（向量化）：
         raw = mask_coeffs @ proto.flatten()  ->  sigmoid  ->  reshape(nm,160,160)
         resize 到模型输入尺寸(640x640) -> letterbox 反变换裁剪 -> resize 到原图尺寸
    4) 二值化（>0.5），可选 findContours 提取轮廓（描边 / 面积统计）

类别名（新模型，中文）：
    {0:'泡沫', 1:'碎片', 2:'纤维'}

与旧模块 yolo_postprocess.py 的关系：
    yolo_postprocess.py     -> 检测模型单输出后处理（Fiber/Film/Foam 等英文名）
    yolo_seg_postprocess.py -> 分割模型双输出后处理（中文名 泡沫/碎片/纤维），互不影响
"""
import math

import numpy as np
import cv2

from nms_utils import nms_xyxy

# 新分割模型类别表（model_0825，中文）
CLASS_NAMES_SEG = ["泡沫", "碎片", "纤维"]
# 英文回退（无中文字体/无 PIL 时用于标签绘制，板端兼容）
CLASS_NAMES_SEG_EN = ["Foam", "Shard", "Fiber"]

# 不同类别画不同颜色，便于区分
CLASS_COLORS = [(0, 255, 0), (0, 200, 255), (255, 100, 0), (255, 0, 200), (0, 100, 255)]

_FONT_CACHE = {"pil_font": None, "font_path": None}


def _load_chinese_font(size=20):
    """加载中文字体（PIL）；失败返回 None"""
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    if _FONT_CACHE["pil_font"] is not None and _FONT_CACHE["font_path"] == "loaded":
        return _FONT_CACHE["pil_font"]
    import os as _os
    candidates = [
        r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\simsun.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        if _os.path.exists(p):
            try:
                _FONT_CACHE["pil_font"] = ImageFont.truetype(p, size)
                _FONT_CACHE["font_path"] = "loaded"
                return _FONT_CACHE["pil_font"]
            except Exception:
                continue
    _FONT_CACHE["font_path"] = "none"
    return None


def _label_size(text, size=26):
    """估算文字尺寸 (w, h)，中文（PIL）优先，英文（cv2）回退"""
    from PIL import ImageFont
    font = _load_chinese_font(size)
    if font is not None:
        bbox = font.getbbox(text)
        return bbox[2] - bbox[0], bbox[3] - bbox[1]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    return tw, th


def _put_text_cn(img, text, pos, color, size=26):
    """在 BGR 图 img 上绘制文本，优先中文（PIL），无中文字体则英文回退（cv2）
    返回 True 表示已绘制
    """
    from PIL import Image, ImageDraw
    font = _load_chinese_font(size)
    x, y = int(pos[0]), int(pos[1])
    if font is not None:
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        d.text((x, y), text, font=font, fill=(color[2], color[1], color[0]))
        img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
        return True
    return False


def _sigmoid(x):
    """数值稳定的 sigmoid"""
    return 1.0 / (1.0 + np.exp(-x))


def seg_postprocess(output0, output1, img_shape, ratio, dw, dh,
                    conf_thres=0.25, iou_thres=0.45,
                    nc=3, nm=32, input_size=640):
    """分割模型双输出后处理

    参数：
        output0 : (1, 4+nc+nm, 8400) 检测头输出（xywh + cls + mask 系数）
        output1 : (1, nm, 160, 160)   proto 掩膜原型
        img_shape: 原图 (h, w)
        ratio, dw, dh: letterbox 参数（来自 preprocess：ratio=缩放比，dw/dh=左右/上下 padding）
        conf_thres: 置信度阈值
        iou_thres : NMS IoU 阈值
        nc, nm    : 类别数、mask 系数数（本模型 3 / 32）
        input_size: 模型输入边长（本模型 640）

    返回：
        boxes : list of [x1,y1,x2,y2]（已还原到原图坐标并裁剪到图像边界）
        scores: list of float
        clses : list of int
        masks : np.ndarray (N, H, W) uint8（0/1，原图尺寸）
    """
    h, w = img_shape[:2]

    # ---------- 1. 解析检测头 output0 ----------
    pred = output0.reshape(1, 4 + nc + nm, 8400)
    pred = pred[0].T  # (8400, 4+nc+nm)

    cls_scores = pred[:, 4:4 + nc]          # (8400, nc)
    scores_all = cls_scores.max(axis=1)
    clses_all = cls_scores.argmax(axis=1)

    mask = scores_all >= conf_thres
    if not mask.any():
        return [], [], [], np.empty((0, h, w), dtype=np.uint8)

    det = pred[mask]                        # (N, 4+nc+nm)
    scores = scores_all[mask].astype(float)
    clses = clses_all[mask].astype(int)
    mask_coeffs = det[:, 4 + nc:]           # (N, nm)

    # ---------- 2. xywh -> xyxy + letterbox 反变换 ----------
    cx, cy, bw, bh = det[:, 0], det[:, 1], det[:, 2], det[:, 3]
    coords = np.stack([cx - bw / 2, cy - bh / 2,
                       cx + bw / 2, cy + bh / 2], axis=1)
    coords = (coords - np.array([dw, dh, dw, dh])) / ratio

    # 裁剪到图像边界（杜绝负框/超界框）
    coords[:, [0, 2]] = np.clip(coords[:, [0, 2]], 0, w)
    coords[:, [1, 3]] = np.clip(coords[:, [1, 3]], 0, h)

    boxes = coords.tolist()
    scores = scores.tolist()
    clses = clses.tolist()

    # ---------- 3. 对框做 NMS 去重 ----------
    # 注意：不能用 cv2.dnn.NMSBoxes —— 它要的是 [x, y, w, h]，
    # 传 xyxy 会被当成宽高，导致框被放大、IoU 高估、真实目标被过度抑制。
    keep = []
    if len(boxes) > 0:
        # 按类别分组做 NMS，与 ultralytics 默认 agnostic=False 一致
        keep = nms_xyxy(boxes, scores, iou_thres=iou_thres, clses=clses)
        # 无 keep 时返回空
        if len(keep) == 0:
            return [], [], [], np.empty((0, h, w), dtype=np.uint8)
        boxes = [boxes[i] for i in keep]
        scores = [scores[i] for i in keep]
        clses = [clses[i] for i in keep]
        mask_coeffs = mask_coeffs[keep]     # (M, nm)

    # ---------- 4. mask 重建 ----------
    proto = output1.reshape(nm, -1)         # (nm, 160*160)
    # raw = coeffs @ proto -> sigmoid -> (M, 160*160)
    raw_masks = _sigmoid(mask_coeffs @ proto)   # (M, 25600)
    m = raw_masks.reshape(-1, 160, 160)         # (M, 160, 160)

    # resize 到模型输入尺寸（默认 640）
    m = np.stack([cv2.resize(m_i, (input_size, input_size),
                             interpolation=cv2.INTER_LINEAR) for m_i in m], axis=0)

    # letterbox 反变换：裁掉 padding，得到原图在 640 中的实际区域
    oh_unpad = int(round(h * ratio))
    ow_unpad = int(round(w * ratio))
    y0, y1 = int(round(dh)), int(round(dh)) + oh_unpad
    x0, x1 = int(round(dw)), int(round(dw)) + ow_unpad
    # 边界防护（浮点取整可能越界 1px）
    y0, y1 = max(0, y0), min(input_size, y1)
    x0, x1 = max(0, x0), min(input_size, x1)
    m = m[:, y0:y1, x0:x1]

    # resize 到原图尺寸并二值化
    m = np.stack([cv2.resize(m_i, (w, h), interpolation=cv2.INTER_LINEAR) for m_i in m], axis=0)
    masks = (m > 0.5).astype(np.uint8)      # (M, H, W)

    return boxes, scores, clses, masks


def mask_contours(mask):
    """从单个二值 mask 提取轮廓（用于描边/面积统计）

    返回：contours 列表（每个为 Nx1x2 的 cv2 contour）
    """
    mask_u8 = (mask * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def mask_area(mask):
    """单个 mask 的像素面积"""
    return int(mask.sum())


def label_of(cls_id, conf, class_names=None, class_names_en=None):
    """生成标注文本：类别名 + 置信度（中文优先，英文回退）"""
    if class_names is None:
        class_names = CLASS_NAMES_SEG
    name = class_names[cls_id] if 0 <= cls_id < len(class_names) else "cls{}".format(cls_id)
    return "{} {:.2f}".format(name, conf)


def draw_seg(img, boxes, scores, clses, masks,
             class_names=None, fill_alpha=0.35, contour_thickness=2):
    """把分割结果画到原图上（框 + 半透明填充 + 轮廓描边 + 类别标签）

    参数：
        img       : BGR 原图（会被原地修改）
        boxes     : seg_postprocess 返回的框列表
        scores    : 置信度列表
        clses     : 类别 id 列表
        masks     : (M,H,W) uint8 0/1 mask（原图尺寸）
        class_names: 类别名表（默认 CLASS_NAMES_SEG 中文）
        fill_alpha: 填充透明度
    """
    if class_names is None:
        class_names = CLASS_NAMES_SEG
    overlay = img.copy()

    for (x1, y1, x2, y2), conf, c, msk in zip(boxes, scores, clses, masks):
        color = CLASS_COLORS[c % len(CLASS_COLORS)]

        # 半透明 mask 填充 + 轮廓描边
        if msk is not None and msk.sum() > 0:
            mask_bool = msk > 0
            # 仅对 mask 区域做半透明填充，不影响背景亮度
            region = overlay[mask_bool].astype(np.float32)
            region = region * (1 - fill_alpha) + np.array(color, dtype=np.float32) * fill_alpha
            overlay[mask_bool] = region.astype(np.uint8)
            contours = mask_contours(msk)
            cv2.drawContours(overlay, contours, -1, color, contour_thickness)

        # 框 + 标签（黑底中文标签优先，无中文字体时回退英文）
        cv2.rectangle(overlay, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        label = label_of(c, conf, class_names)
        tw, th = _label_size(label)
        # 标签位置：优先框上方；若贴近图像顶部则画到框内
        lx = int(x1)
        ly = int(y1) - th - 8
        if ly < 2:
            ly = int(y1) + 6
        # 黑底（深色半透明，保证文字清晰可读）
        if len(overlay.shape) == 3:
            sub = overlay[max(0, ly - 2):ly + th + 2, lx - 3:lx + tw + 4]
            if sub.size > 0:
                overlay[max(0, ly - 2):ly + th + 2, lx - 3:lx + tw + 4] = \
                    (sub * 0.15).astype(np.uint8)
        drawn = False
        try:
            drawn = _put_text_cn(overlay, label, (lx, ly), color)
        except Exception:
            drawn = False
        if not drawn:
            name = CLASS_NAMES_SEG_EN[c] if 0 <= c < len(CLASS_NAMES_SEG_EN) else "cls{}".format(c)
            cv2.putText(overlay, "{} {:.2f}".format(name, conf),
                        (lx, ly + th),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    img[:] = overlay
    return img


# ============================================================================
# 以下为从 PC 端分析软件 app_v13.py 移植的【物化特征提取】模块（2026-08-25）
# 逻辑与 app_v13.py 逐行对齐（particle_features_from_mask / feret_diameters /
# classify_color），仅去除 ultralytics 依赖，输入改为 numpy 二值 mask。
# ============================================================================

# 形态类别 → 标注颜色（BGR）：与 app_v13 SHAPE_COLOR_MAP 一致
SHAPE_COLOR_MAP = {
    "颗粒/球状": (200, 100, 0),   # 蓝色
    "碎片状": (0, 200, 0),        # 绿色
    "纤维状": (0, 0, 220),        # 红色
}


def classify_color(mean_rgb, mean_hsv):
    """根据颗粒平均颜色判断颜色类别（HSV 为 OpenCV 格式：H 0-179）。
    逻辑与 app_v13.py classify_color 一致。
    """
    r, g, b = mean_rgb
    h, s, v = mean_hsv
    if v < 40:
        return "黑色"
    if s < 40:
        return "白色" if v > 200 else "灰色"
    if h < 10 or h >= 170:
        return "红色"
    if h < 25:
        return "橙色"
    if h < 35:
        return "黄色"
    if h < 85:
        return "绿色"
    if h < 130:
        return "蓝色"
    return "紫色"


def feret_diameters(cnt):
    """计算轮廓的费雷特直径 (Fmax, Fmin)，凸包旋转卡壳法，单位像素。
    逻辑与 app_v13.py feret_diameters 一致。
    """
    hull = cv2.convexHull(cnt)
    pts = hull[:, 0, :].astype(np.float64)  # (N, 2)
    n = len(pts)
    if n < 3:
        rect = cv2.minAreaRect(cnt)
        (_, _), (rw, rh), _ = rect
        return max(rw, rh), min(rw, rh)

    # 最大费雷特：凸包顶点两两最大距离（分块计算，控制内存）
    max_d = 0.0
    for i in range(0, n, 256):
        block = pts[i:i + 256, None, :] - pts[None, :, :]
        max_d = max(max_d, float(np.sqrt((block * block).sum(axis=2)).max()))

    # 最小费雷特：遍历每条边方向，取投影宽度的最小值
    edges = np.roll(pts, -1, axis=0) - pts
    lens = np.hypot(edges[:, 0], edges[:, 1])
    min_w = float("inf")
    for i in range(n):
        if lens[i] <= 0:
            continue
        nx, ny = -edges[i, 1] / lens[i], edges[i, 0] / lens[i]
        proj = pts[:, 0] * nx + pts[:, 1] * ny
        w = float(proj.max() - proj.min())
        if w < min_w:
            min_w = w
    return max_d, min_w


def particle_features_from_mask(mask_bool, img_rgb, cls_name, um_per_px=None):
    """根据二值掩膜计算颗粒几何/颜色特征，长度按 um_per_px 换算为 μm。
    逻辑与 app_v13.py particle_features_from_mask 一致；
    img_rgb 为 RGB 图像（BGR 需先 cvtColor）。
    """
    contours, _ = cv2.findContours(
        mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)

    # 统一用最大轮廓的填充区域计算，保证面积/周长/凸包等参数自洽
    filled = np.zeros_like(mask_bool, dtype=np.uint8)
    cv2.drawContours(filled, [cnt], -1, 1, -1)
    A_px = float(filled.sum())                           # 面积（像素）
    A_poly = float(cv2.contourArea(cnt))                 # 轮廓多边形面积（用于圆形度）
    P_px = float(cv2.arcLength(cnt, True))               # 周长（像素）
    hull = cv2.convexHull(cnt)
    hull_img = np.zeros_like(mask_bool, dtype=np.uint8)
    cv2.drawContours(hull_img, [hull], -1, 1, -1)
    Aconv_px = float(hull_img.sum())                     # 凸包面积（像素）

    Fmax, Fmin = feret_diameters(cnt)                    # 费雷特直径（像素）

    try:
        (ex, ey), (ma, mi), _ = cv2.fitEllipse(cnt)
    except cv2.error:
        rect = cv2.minAreaRect(cnt)
        (ex, ey), (rw, rh), _ = rect
        ma, mi = rw, rh
    L_px, W_px = max(ma, mi), min(ma, mi)                # 最长轴/最短轴（像素）

    moments = cv2.moments(cnt)
    if moments["m00"] > 0:
        pos_x, pos_y = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
    else:
        rect = cv2.minAreaRect(cnt)
        pos_x, pos_y = rect[0]

    Deq_px = 2.0 * math.sqrt(A_px / math.pi)             # 等效直径（像素）
    AR = L_px / W_px if W_px > 0 else float("nan")
    C = 4.0 * math.pi * A_poly / (P_px * P_px) if P_px > 0 else float("nan")
    Comp = A_px / Aconv_px if Aconv_px > 0 else float("nan")
    S = Deq_px / Fmax if Fmax > 0 else float("nan")
    FI = 1.0 - Fmin / Fmax if Fmax > 0 else float("nan")

    ys, xs = np.where(mask_bool)
    if len(xs):
        mean_rgb = img_rgb[ys, xs].mean(axis=0)
        img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
        mean_hsv = img_hsv[ys, xs].mean(axis=0)
    else:
        mean_rgb = np.zeros(3)
        mean_hsv = np.zeros(3)

    c = um_per_px if um_per_px and um_per_px > 0 else 1.0
    # 形态类别统一按像素分割标准判定（与标注图一致）
    if AR >= 3.0:
        morph = "纤维状"
    elif C >= 0.60 and AR < 1.6:
        morph = "颗粒/球状"
    else:
        morph = "碎片状"
    return {
        "位置X": pos_x,
        "位置Y": pos_y,
        "最长轴L (μm)": L_px * c,
        "最短轴W (μm)": W_px * c,
        "等效直径Deq (μm)": Deq_px * c,
        "周长 P(μm)": P_px * c,
        "面积A (μm2)": A_px * c * c,
        "凸包面积Aconv": Aconv_px * c * c,
        "费雷特直径[Fmax,Fmin]": "[{:.2f}, {:.2f}]".format(Fmax * c, Fmin * c),
        "形态类别": morph,
        "长宽比AR": AR,
        "圆形度C": C,
        "紧凑度Comp": Comp,
        "球形度S": S,
        "纤维指数FI": FI,
        "颜色类别": classify_color(mean_rgb, mean_hsv),
        "平均HSV": "[{}, {}, {}]".format(int(round(mean_hsv[0])), int(round(mean_hsv[1])), int(round(mean_hsv[2]))),
        "平均RGB": "[{}, {}, {}]".format(int(round(mean_rgb[0])), int(round(mean_rgb[1])), int(round(mean_rgb[2]))),
    }

