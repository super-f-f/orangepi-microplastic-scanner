import sys
import os
import shutil
import tempfile
import json
import cv2
import math
import numpy as np
import pandas as pd
from datetime import datetime
from collections import defaultdict
import traceback

from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QLabel, QFileDialog,
                             QProgressBar, QMessageBox, QFrame, QSizePolicy,
                             QComboBox, QScrollArea, QGraphicsOpacityEffect, QMenu,
                             QDoubleSpinBox, QSpinBox, QGridLayout, QRadioButton,
                             QLineEdit)
from PyQt5.QtGui import QPixmap, QImage, QPainter, QBrush, QPen, QColor, QFont, QFontMetrics
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QPropertyAnimation, QRect, QEasingCurve, QTimer
import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
try:
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial']
    plt.rcParams['axes.unicode_minus'] = False
except Exception as e:
    print(f"字体设置警告: {e}")

from ultralytics import YOLO
from matplotlib.backends.backend_agg import FigureCanvasAgg
import matplotlib.patches as patches
from PyQt5.QtWidgets import QDialog # 确保导入了 QDialog
from PyQt5.QtCore import QPoint
# ---------------------- 1. 全局样式表 ----------------------
STYLESHEET = """
QMainWindow, QWidget {
    background-color: #F5F5F7;
    color: #1D1D1F;
    font-family: "SF Pro Display", "PingFang SC", "Helvetica Neue", "Microsoft YaHei UI", sans-serif;
    font-size: 15px;
}
QFrame#TitleBar { background:#FBFBFC; border-bottom:1px solid #D8D8DD; }
QLabel#BrandTitle { color:#1D1D1F; font-size:21px; font-weight:700; }
QLabel#BrandSub { color:#77777C; font-size:13px; }
QLabel#PageTitle { color:#1D1D1F; font-size:20px; font-weight:700; }
QLabel#SectionTitle { color:#1D1D1F; font-size:17px; font-weight:650; }
QLabel#StepIndex { color:#0A84FF; font-size:13px; font-weight:700; }
QLabel#StepTitle { color:#1D1D1F; font-size:17px; font-weight:700; }
QLabel#StepSub, QLabel#SecondaryText, QLabel#FileInfo { color:#77777C; font-size:13px; }
QLabel#StepStatus { color:#77777C; font-size:13px; font-weight:600; }
QLabel#StatusBadge {
    color:#246B36; background:#EAF7ED; border:1px solid #C9E8D0;
    border-radius:12px; padding:5px 12px; font-size:13px; font-weight:700;
}
QFrame#Sidebar { background:#EFEFF2; border-right:1px solid #D7D7DC; }
QFrame#Inspector { background:#FAFAFC; border-left:1px solid #D7D7DC; }
QFrame#StepCard, QFrame#InfoCard, QFrame#CanvasCard, QFrame#AnalysisMetricCard {
    background:#FFFFFF; border:1.5px solid #C9C9D0; border-radius:12px;
}
QFrame#ActiveStepCard { background:#F1F7FF; border:2px solid #0A84FF; border-radius:12px; }
QFrame#CompletedStepCard { background:#F5FBF6; border:1.5px solid #9CCBA8; border-radius:12px; }
QFrame#ModePanel {
    background:#FBFBFD; border:1.5px solid #D4D4DB; border-radius:10px;
}
QLabel#ModeTitle { color:#1D1D1F; font-size:14px; font-weight:700; }
QFrame#ViewerFooter { background:#FFFFFF; border-top:1px solid #E1E1E5; }
QFrame#AnalysisHeader { background:#FBFBFC; border-bottom:1px solid #DADADF; }
QWidget#AnalysisPanel { background:#F5F5F7; border-left:1px solid #CFCFD4; }
QPushButton#PrimaryBtn, QPushButton#AnalysisBtn {
    min-height:44px; padding:0 20px; border-radius:9px; border:none;
    background:#0A84FF; color:white; font-size:15px; font-weight:700;
}
QPushButton#PrimaryBtn:hover, QPushButton#AnalysisBtn:hover { background:#0077ED; }
QPushButton#PrimaryBtn:pressed, QPushButton#AnalysisBtn:pressed { background:#0068D1; }
QPushButton#SecondaryBtn, QPushButton#ToolbarBtn, QPushButton#MainBtn, QPushButton#SubBtn, QPushButton#InputBtn {
    min-height:42px; padding:0 16px; border-radius:9px;
    border:1px solid #C8C8CE; background:#FFFFFF; color:#1D1D1F;
    font-size:15px; font-weight:600;
}
QPushButton#SecondaryBtn:hover, QPushButton#ToolbarBtn:hover, QPushButton#MainBtn:hover,
QPushButton#SubBtn:hover, QPushButton#InputBtn:hover { background:#F0F0F3; border-color:#B5B5BB; }
QPushButton#SecondaryBtn:pressed, QPushButton#ToolbarBtn:pressed, QPushButton#MainBtn:pressed,
QPushButton#SubBtn:pressed, QPushButton#InputBtn:pressed { background:#E6E6EA; }
QPushButton#PrimaryBtn:disabled, QPushButton#AnalysisBtn:disabled {
    background:#D9D9DE; color:#A6A6AC; border:none;
}
QPushButton#SecondaryBtn:disabled, QPushButton#ToolbarBtn:disabled, QPushButton#MainBtn:disabled,
QPushButton#SubBtn:disabled, QPushButton#InputBtn:disabled {
    background:#EFEFF2; color:#A6A6AC; border:1px solid #DADADF;
}
QPushButton:disabled { color:#AEAEB2; background:#F0F0F2; border-color:#DEDEE2; }
QProgressBar {
    min-height:12px; border:1px solid #C9C9D0; border-radius:6px;
    background:#EDEDF0; text-align:center; color:#55555C; font-size:11px;
}
QProgressBar::chunk { background:#0A84FF; border-radius:5px; }
QPushButton#NavBtn {
    background:#FFFFFF; color:#3A3A3C; border:1px solid #D1D1D6;
    border-radius:18px; font-size:23px; font-weight:650;
}
QPushButton#NavBtn:hover { background:#F2F2F5; }
QPushButton#NavBtn:disabled { background:#F5F5F7; color:#C7C7CC; }
QLabel#MetricName { color:#7A7A80; font-size:13px; }
QLabel#MetricValue { color:#1D1D1F; font-size:18px; font-weight:700; }
QLabel#StatsTitle { color:#77777C; font-size:13px; font-weight:650; }
QLabel#StatsText { color:#1D1D1F; font-size:15px; font-weight:650; }
QComboBox, QDoubleSpinBox, QSpinBox {
    min-height:40px; padding:0 11px; border:1px solid #C8C8CE; border-radius:9px;
    background:#FFFFFF; color:#1D1D1F; font-size:15px; selection-background-color:#0A84FF;
}
QComboBox:hover, QDoubleSpinBox:hover, QSpinBox:hover { border-color:#AFAFB5; }
QComboBox::drop-down { width:28px; border:none; background:transparent; }
QComboBox QAbstractItemView {
    background:#FFFFFF; color:#1D1D1F; border:1px solid #C9C9CE;
    selection-background-color:#0A84FF; selection-color:white; padding:5px;
}
QMenu { background:#FFFFFF; border:1px solid #D1D1D6; border-radius:9px; padding:6px; }
QMenu::item { color:#1D1D1F; padding:9px 28px; border-radius:6px; font-size:14px; }
QMenu::item:selected { background:#0A84FF; color:white; }
QProgressBar { min-height:4px; max-height:4px; border:none; background:#E5E5EA; color:transparent; }
QProgressBar::chunk { background:#0A84FF; }
QScrollArea { border:none; background:transparent; }
QMessageBox { background:#F5F5F7; }
QMessageBox QLabel { color:#1D1D1F; font-size:15px; }
QMessageBox QPushButton {
    min-width:88px; min-height:38px; background:#0A84FF; color:white;
    border:none; border-radius:8px; font-size:14px; font-weight:650;
}
"""

# ---------------------- 配置区域 ----------------------
# 自动判断路径：如果是 exe，取 exe 所在目录；如果是代码运行，取代码所在目录
if getattr(sys, 'frozen', False):
    base_path = os.path.dirname(sys.executable)
else:
    base_path = os.path.dirname(os.path.abspath(__file__))

MODELS = {
    "荧光检测": os.path.join(base_path, "Fluorescence_model.pt"),
    "可见光检测": os.path.join(base_path, "Visible light.pt"),
}
MODEL_NAMES = list(MODELS.keys())

# 检测推理设备："auto"=有 GPU 用 GPU，否则 CPU；也可写 "cpu" 或 "0"
DETECTION_DEVICE = "auto"


# ---------------------- 2. 核心功能函数 ----------------------
def get_distinct_colors(n):
    palette = [(0, 0, 255), (0, 255, 255), (255, 0, 255), (0, 255, 0), (255, 255, 0)]
    colors = []
    for i in range(n):
        colors.append(palette[i % len(palette)])
    return colors


def calculate_um_size(w_norm, h_norm, img_w, img_h, calibration_ratio=None):
    w_px = w_norm * img_w
    h_px = h_norm * img_h
    eq_dia_px = (2 * (w_px + h_px)) / math.pi
    if calibration_ratio is not None and calibration_ratio > 0:
        real_um = eq_dia_px / calibration_ratio
    else:
        real_um = eq_dia_px * 48 / 40
    return real_um


def morphology_class_from_box(w_px, h_px):
    """按像素分割的形态学标准，根据检测框尺寸判断形态类别。

    长宽比 ≥3 → 纤维状；圆形度 ≥0.6 且长宽比 <1.6 → 颗粒/球状；其余 → 碎片状。
    """
    L = max(w_px, h_px)
    W = min(w_px, h_px)
    if W <= 0:
        return "碎片状"
    AR = L / W
    area = w_px * h_px
    peri = 2.0 * (w_px + h_px)
    C = (4.0 * math.pi * area / (peri * peri)) if peri > 0 else 0.0
    if AR >= 3.0:
        return "纤维状"
    if C >= 0.60 and AR < 1.6:
        return "颗粒/球状"
    return "碎片状"


def draw_boxes_on_image(img, txt_path, class_names, calibration_ratio=None,
                        morph_labels=False):
    """绘制检测框。morph_labels=True 时用形态学标准（xx状）代替模型类别名。"""
    if not os.path.exists(txt_path):
        return img, "无检测结果"

    height, width, _ = img.shape
    colors = get_distinct_colors(len(class_names) if class_names else 5)
    short_side = min(height, width)
    # 以 720 px 短边图像为基准线性放大标注。这样无论原图是摄像头分辨率
    # 还是 2K/4K 图像，缩放到同一界面尺寸后，文字和检测框的视觉大小基本一致。
    resolution_scale = max(short_side / 720.0, 0.75)
    font_scale = max(0.55, min(0.62 * resolution_scale, 4.20))
    box_thickness = max(2, min(int(round(2.0 * resolution_scale)), 12))
    text_thickness = max(1, min(int(round(1.7 * resolution_scale)), 10))
    outline_thickness = min(text_thickness + max(1, int(round(resolution_scale))), 14)
    label_gap = max(6, int(round(10 * resolution_scale)))
    edge_margin = max(4, int(round(5 * resolution_scale)))
    overlap_x = max(36, int(round(50 * resolution_scale)))
    overlap_y = max(11, int(round(15 * resolution_scale)))
    overlap_shift = max(11, int(round(15 * resolution_scale)))
    counts = defaultdict(int)

    with open(txt_path, 'r', encoding="utf-8") as f:
        lines = [line.strip().split() for line in f.readlines() if line.strip()]

    font_face = cv2.FONT_HERSHEY_SIMPLEX

    # 记录已绘制标签的位置，用于简单的重叠避让检测
    drawn_label_bottoms = []

    for parts in lines:
        try:
            cls_id = int(parts[0])
            cx, cy, w_norm, h_norm = map(float, parts[1:5])

            real_um = calculate_um_size(w_norm, h_norm, width, height, calibration_ratio)

            x_px = cx * width
            y_px = cy * height
            w_px = w_norm * width
            h_px = h_norm * height

            if morph_labels:
                # 优先使用检测时按掩膜计算的形态类别（txt 第 7 列）
                if len(parts) >= 7 and parts[6].strip():
                    cls_name = parts[6].strip()
                else:
                    cls_name = morphology_class_from_box(w_px, h_px)
            else:
                cls_name = class_names[cls_id] if cls_id in class_names else str(cls_id)
            counts[cls_name] += 1

            xmin = int(x_px - w_px / 2)
            ymin = int(y_px - h_px / 2)
            xmax = int(x_px + w_px / 2)
            ymax = int(y_px + h_px / 2)

            # 颜色按形态类别统一（与掩膜一致）；读不到形态时回退到类别色
            color = SHAPE_COLOR_MAP.get(cls_name, colors[cls_id % len(colors)])
            cv2.rectangle(img, (xmin, ymin), (xmax, ymax), color, box_thickness)

            # --- 标签位置优化逻辑 ---
            label = f"{cls_name} {real_um:.0f}um"
            (label_w, label_h), baseline = cv2.getTextSize(label, font_face, font_scale, text_thickness)

            # 默认位置：框上方 10 像素
            label_y = ymin - label_gap

            # 1. 边缘处理：如果上方空间不足，将标签画在框内顶部或者框的下方
            if label_y < label_h + edge_margin:
                if ymax + label_h + label_gap + edge_margin < height:
                    label_y = ymax + label_h + label_gap
                else:
                    label_y = ymin + label_h + edge_margin

            # 2. 密集区域简单避让：如果当前位置与上一个绘制的标签位置太近，向上微调
            # 检查同 X 轴附近的标签高度冲突
            for prev_x, prev_y in drawn_label_bottoms:
                if abs(xmin - prev_x) < overlap_x and abs(label_y - prev_y) < overlap_y:
                    label_y -= overlap_shift

            # 强制限制在图像边界内。
            label_y = max(label_h + edge_margin, min(label_y, height - edge_margin))
            label_x = max(edge_margin, min(xmin, width - label_w - edge_margin))

            # 先绘制稍粗的黑色轮廓，再绘制类别颜色，保证明暗背景下均清晰。

            cv2.putText(img, label, (label_x, label_y), font_face, font_scale,
                        color, text_thickness, cv2.LINE_AA)

            # 记录位置
            drawn_label_bottoms.append((label_x, label_y))

        except Exception:
            continue

    if counts:
        stats_items = [f"{k}: {v}个" for k, v in counts.items()]
        stats_text = "  |  ".join(stats_items)
    else:
        stats_text = "未检测到目标"

    return img, stats_text


# ---------------------- 物化信息表（附表1-1）支持 ----------------------
TABLE_FILE = "微塑料物化信息表.xlsx"
BATCH_ID = ""          # 图片批次（如无批次可留空）
SAMPLE_INFO = {        # 基本信息区内容（请按实际样品信息修改）
    "样品编号": "",
    "采样点位（经纬度）": "",
    "采样时间": "",
    "环境介质": "",
    "样品体积/质量": "",
    "检测方法": "",
    "图片类型": "",
}
TABLE_COLUMNS = [
    "样品编号", "图片批次", "图片序号", "颗粒序号", "全局颗粒ID",
    "位置X", "位置Y", "最长轴L (μm)", "最短轴W (μm)", "等效直径Deq (μm)",
    "周长 P(μm)", "面积A (μm2)", "凸包面积Aconv", "费雷特直径[Fmax,Fmin]",
    "形态类别", "长宽比AR", "圆形度C", "紧凑度Comp", "球形度S",
    "纤维指数FI", "颜色类别", "平均HSV", "平均RGB",
]


def image_serial(path):
    """图片序号直接用真实文件名（不含扩展名），如 1、10、100。"""
    return os.path.splitext(os.path.basename(path))[0]


def classify_color(mean_rgb, mean_hsv):
    """根据颗粒平均颜色判断颜色类别（HSV 为 OpenCV 格式：H 0-179）。"""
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
    if h < 160:
        return "紫色"
    return "其它"


def mask_polygons_by_index(masks, index):
    """取第 index 个掩膜的多边形点列表（可能含多个多边形）。"""
    item = masks.xy[index]
    if getattr(item, "ndim", None) == 3:
        return [p.tolist() for p in item]
    return [item.tolist()]


def feret_diameters(cnt):
    """计算轮廓的费雷特直径 (Fmax, Fmin)，凸包旋转卡壳法，单位像素。"""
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


def particle_features_from_mask(mask_bool, img_rgb, cls_name, um_per_px):
    """根据二值掩膜计算颗粒几何/颜色特征，长度按 um_per_px 换算为 μm。"""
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
        "费雷特直径[Fmax,Fmin]": f"[{Fmax * c:.2f}, {Fmin * c:.2f}]",
        "形态类别": morph,
        "长宽比AR": AR,
        "圆形度C": C,
        "紧凑度Comp": Comp,
        "球形度S": S,
        "纤维指数FI": FI,
        "颜色类别": classify_color(mean_rgb, mean_hsv),
        "平均HSV": f"[{int(round(mean_hsv[0]))}, {int(round(mean_hsv[1]))}, {int(round(mean_hsv[2]))}]",
        "平均RGB": f"[{int(round(mean_rgb[0]))}, {int(round(mean_rgb[1]))}, {int(round(mean_rgb[2]))}]",
    }


def compute_particle_features(result, index, img_rgb, cls_name, um_per_px):
    """根据第 index 个掩膜计算颗粒几何/颜色特征。"""
    masks = getattr(result, "masks", None)
    if masks is None or len(masks.data) <= index:
        return None
    img_h, img_w = result.orig_shape
    m = masks.data[index].cpu().numpy()
    resized = cv2.resize(m, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
    return particle_features_from_mask(resized > 0.5, img_rgb, cls_name, um_per_px)


def compute_box_features(xyxy, img_rgb, cls_name, um_per_px, img_h, img_w):
    """检测模型没有掩膜时，用检测框近似颗粒区域计算特征。"""
    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
    x1 = max(0, min(x1, img_w - 1))
    x2 = max(0, min(x2, img_w - 1))
    y1 = max(0, min(y1, img_h - 1))
    y2 = max(0, min(y2, img_h - 1))
    if x2 <= x1 or y2 <= y1:
        return None
    mask_bool = np.zeros((img_h, img_w), dtype=bool)
    mask_bool[y1:y2 + 1, x1:x2 + 1] = True
    return particle_features_from_mask(mask_bool, img_rgb, cls_name, um_per_px)


def build_physico_excel(particle_rows, out_dir, image_count, image_format):
    """把颗粒物化信息写成与附表 1-1 同布局的 Excel。"""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    wb = Workbook()
    ws = wb.active
    ws.title = "附表1-1"

    thin = Side(style="thin")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    center = Alignment(horizontal="center", vertical="center", wrap_text=True)
    bold = Font(bold=True)

    ws["A1"] = "基本信息"
    ws["A1"].font = Font(bold=True, size=14)
    ws["A2"] = f"样品编号： {SAMPLE_INFO['样品编号']}"
    ws["C2"] = f"采样点位（经纬度）： {SAMPLE_INFO['采样点位（经纬度）']}"
    ws["F2"] = f"采样时间： {SAMPLE_INFO['采样时间']}"
    ws["A3"] = f"环境介质： {SAMPLE_INFO['环境介质']}"
    ws["C3"] = f"样品体积/质量（单位）： {SAMPLE_INFO['样品体积/质量']}"
    ws["F3"] = f"检测方法： {SAMPLE_INFO['检测方法']}"
    ws["A4"] = f"图片类型： {SAMPLE_INFO['图片类型']}"
    ws["C4"] = f"图片张数： {image_count}"
    ws["F4"] = f"图片格式： {image_format}"

    ws["A5"] = "附表1-1 样品微塑料物化信息详表"
    ws["A5"].font = bold
    head_row = 6
    for col_idx, col_name in enumerate(TABLE_COLUMNS, start=1):
        cell = ws.cell(row=head_row, column=col_idx, value=col_name)
        cell.font = bold
        cell.alignment = center
        cell.border = border
        cell.fill = PatternFill("solid", fgColor="D9D9D9")

    fmt_3 = {"长宽比AR", "圆形度C", "紧凑度Comp", "球形度S", "纤维指数FI"}
    fmt_2 = {"最长轴L (μm)", "最短轴W (μm)", "等效直径Deq (μm)", "周长 P(μm)",
             "面积A (μm2)", "凸包面积Aconv"}
    fmt_1 = {"位置X", "位置Y"}
    for r_idx, row in enumerate(particle_rows, start=head_row + 1):
        for col_idx, col_name in enumerate(TABLE_COLUMNS, start=1):
            val = row.get(col_name, "")
            if isinstance(val, float):
                if math.isnan(val):
                    val = ""
                elif col_name in fmt_3:
                    val = round(val, 3)
                elif col_name in fmt_2:
                    val = round(val, 2)
                elif col_name in fmt_1:
                    val = round(val, 1)
            cell = ws.cell(row=r_idx, column=col_idx, value=val)
            cell.alignment = center
            cell.border = border

    widths = [6, 6, 6, 6, 8, 8, 8, 11, 11, 14, 10, 11, 11, 19, 8, 8, 7, 9, 7, 8, 6, 16, 16]
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[chr(64 + i)].width = w

    ws.freeze_panes = f"A{head_row + 1}"
    xlsx_path = os.path.join(out_dir, TABLE_FILE)
    wb.save(xlsx_path)
    return xlsx_path


def overlay_masks_on_image(img, masks_json_path, class_names=None):
    """在 BGR 图像上叠加分割掩膜（半透明填充 + 轮廓），供复核区和标注图使用。"""
    if not os.path.exists(masks_json_path):
        return img
    try:
        with open(masks_json_path, "r", encoding="utf-8") as f:
            objects = json.load(f)
    except Exception:
        return img
    colors = get_distinct_colors(max(len(class_names) if class_names else 0, 5))
    for obj in objects:
        color = SHAPE_COLOR_MAP.get(obj.get("morph", ""), colors[obj.get("cls", 0) % len(colors)])
        for poly in obj.get("polygons", []):
            pts = np.array(poly, dtype=np.int32).reshape(-1, 2)
            if len(pts) < 3:
                continue
            overlay = img.copy()
            cv2.fillPoly(overlay, [pts], color)
            cv2.addWeighted(overlay, 0.30, img, 0.70, 0, img)
            cv2.polylines(img, [pts], True, color, 2)
    return img


# ---------------------- 像素分割（传统算法）支持 ----------------------
TRADITIONAL_CLASSES = {0: "颗粒/球状", 1: "碎片状", 2: "纤维状"}
TRADITIONAL_METHODS = ["自动阈值 (Otsu)", "自适应阈值", "绿色荧光 (HSV)", "Canny 边缘检测"]
TRADITIONAL_METHOD_KEYS = ["otsu", "adaptive", "hsv_green", "canny"]
# 每种算法的参数默认值（在参数设置对话框中按算法分别显示）
TRADITIONAL_METHOD_OPTS = {
    "otsu": {"kernel": 5},                          # 形态学核大小
    "adaptive": {"block_size": 31, "c": 10},        # 邻域块大小、阈值常数
    "hsv_green": {"h_min": 35, "h_max": 90, "s_min": 40, "v_min": 40},
    "canny": {"low": 50, "high": 150, "kernel": 7}, # Canny 阈值、形态学核大小
}
# 形态类别 → 标注颜色（BGR）：掩膜与检测框统一按形状配色，与模型类别无关
SHAPE_COLOR_MAP = {
    "颗粒/球状": (200, 100, 0),   # 蓝色
    "碎片状": (0, 200, 0),        # 绿色
    "纤维状": (0, 0, 220),        # 红色
}


def _fill_holes(mask):
    """对二值掩膜填充内部孔洞（按外轮廓填充）。"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, -1)
    return filled


def traditional_segment(img_bgr, method="otsu", min_area=50, opts=None):
    """传统像素分割：阈值/边缘二值化 + 形态学清理 + 孔洞填充 + 连通域提取。

    返回与检测结果结构一致的对象列表，每项包含：
    cls / conf / xyxy / polygons（轮廓点）/ mask_bool（二值掩膜）。
    """
    opts = opts or {}
    h, w = img_bgr.shape[:2]
    if method == "hsv_green":
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        lower = np.array([
            int(opts.get("h_min", 35)),
            int(opts.get("s_min", 40)),
            int(opts.get("v_min", 40)),
        ])
        upper = np.array([int(opts.get("h_max", 90)), 255, 255])
        mask = cv2.inRange(hsv, lower, upper)
    elif method == "adaptive":
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        block = int(opts.get("block_size", 31))
        if block % 2 == 0:
            block += 1
        mask = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, block, int(opts.get("c", 10))
        )
        # 前景占比过大时取反（背景偏亮）
        if mask.mean() > 127:
            mask = cv2.bitwise_not(mask)
    elif method == "canny":
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        # 高斯模糊降噪后提取边缘，再通过形态学闭运算连接成完整轮廓
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        mask = cv2.Canny(gray, int(opts.get("low", 50)), int(opts.get("high", 150)))
        ck = int(opts.get("kernel", 7))
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=2)
    else:  # otsu
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Otsu 默认提取亮目标；若前景占比过大说明背景偏亮，取反
        if mask.mean() > 127:
            _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 形态学清理：开运算去噪，闭运算填补孔洞
    ks = int(opts.get("kernel", 5))
    if ks % 2 == 0:
        ks += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    # 填充内部孔洞，使目标区域完整
    mask = _fill_holes(mask)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    objects = []
    for i in range(1, num):
        x, y, bw, bh, area = stats[i]
        if area < min_area:
            continue
        # 去掉贴边目标（可能不完整）
        if x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2:
            continue
        obj_mask = (labels == i)
        cnts, _ = cv2.findContours(
            obj_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        rect = cv2.minAreaRect(cnt)
        (rw, rh) = rect[1]
        L, W = max(rw, rh), min(rw, rh)
        AR = L / W if W > 0 else 0.0
        A = float(obj_mask.sum())
        P = float(cv2.arcLength(cnt, True))
        C = (4.0 * math.pi * A / (P * P)) if P > 0 else 0.0

        # 按形态分类：长条→纤维状；圆润→颗粒/球状；其余→碎片状
        if AR >= 3.0:
            cls_id = 2
        elif C >= 0.60 and AR < 1.6:
            cls_id = 0
        else:
            cls_id = 1

        objects.append({
            "cls": cls_id,
            "conf": 0.95,
            "xyxy": [int(x), int(y), min(w - 1, x + bw), min(h - 1, y + bh)],
            "polygons": [cnt.reshape(-1, 2).tolist()],
            "mask_bool": obj_mask,
        })
    return objects


def build_stats_excel(image_list, temp_dir, class_names, out_path):
    """统计表格：每张图片中各形态类别（xx状）的数量统计。"""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    morph_names = ["颗粒/球状", "碎片状", "纤维状"]
    wb = Workbook()
    ws = wb.active
    ws.title = "数量统计"
    thin = Side(style="thin")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    center = Alignment(horizontal="center", vertical="center")

    header = ["图片序号", "图片名称"] + morph_names + ["合计"]
    ws.append(header)
    for col in range(1, len(header) + 1):
        cell = ws.cell(row=1, column=col)
        cell.font = Font(bold=True)
        cell.alignment = center
        cell.border = border
        cell.fill = PatternFill("solid", fgColor="D9D9D9")

    # 优先从颗粒特征载荷统计（按形态类别，与 Table S1 一致）
    per_stem = {}
    payload_path = os.path.join(temp_dir, "particle_features.json")
    if os.path.exists(payload_path):
        try:
            with open(payload_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            for row in payload.get("rows", []):
                stem = str(row.get("图片序号", ""))
                morph = str(row.get("形态类别", ""))
                per_stem.setdefault(stem, {}).setdefault(morph, 0)
                per_stem[stem][morph] += 1
        except Exception:
            per_stem = {}

    for img_path in image_list:
        stem = image_serial(img_path)
        if per_stem:
            counts = [per_stem.get(stem, {}).get(m, 0) for m in morph_names]
        else:
            counts = [0] * len(morph_names)
        total = sum(counts)
        ws.append([image_serial(img_path), os.path.basename(img_path)]
                  + counts + [total])
        for col in range(1, len(header) + 1):
            cell = ws.cell(row=ws.max_row, column=col)
            cell.alignment = center
            cell.border = border

    widths = [14, 24] + [14] * len(morph_names) + [8]
    for i, wd in enumerate(widths, start=1):
        ws.column_dimensions[chr(64 + i)].width = wd
    ws.freeze_panes = "A2"
    wb.save(out_path)
    return out_path


# ---------------------- 3. 数据分析面板 (极简版) ----------------------
class AnalysisDashboard(QWidget):
    """检测结果统计面板。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("AnalysisPanel")
        self.full_df = pd.DataFrame()

        root = QVBoxLayout(self)
        self.root_layout = root
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        header = QFrame()
        header.setObjectName("AnalysisHeader")
        header_layout = QHBoxLayout(header)
        self.header_layout = header_layout
        header_layout.setContentsMargins(24, 16, 24, 16)
        header_layout.setSpacing(14)

        self.btn_back = QPushButton("返回样本视图")
        self.btn_back.setObjectName("SecondaryBtn")
        self.btn_back.setMinimumWidth(108)
        self.btn_back.setMaximumWidth(170)
        header_layout.addWidget(self.btn_back)

        title_box = QVBoxLayout()
        title_box.setSpacing(1)
        title = QLabel("结果分析")
        title.setObjectName("PageTitle")
        self.lbl_analysis_scope = QLabel("类别构成、粒径分布与统计结论")
        self.lbl_analysis_scope.setObjectName("SecondaryText")
        title_box.addWidget(title)
        title_box.addWidget(self.lbl_analysis_scope)
        header_layout.addLayout(title_box)
        header_layout.addStretch(1)

        filter_label = QLabel("分析范围")
        filter_label.setObjectName("SecondaryText")
        header_layout.addWidget(filter_label)
        self.combo_filter = QComboBox()
        self.combo_filter.setMinimumWidth(150)
        self.combo_filter.setMaximumWidth(300)
        self.combo_filter.addItem("全部样本")
        self.combo_filter.currentIndexChanged.connect(self.safe_update_charts)
        header_layout.addWidget(self.combo_filter)
        root.addWidget(header)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("background:#F5F5F7;")
        content = QWidget()
        content_layout = QVBoxLayout(content)
        self.content_layout = content_layout
        content_layout.setContentsMargins(24, 22, 24, 28)
        content_layout.setSpacing(18)

        # 指标卡在宽窗口中单行排列，窄窗口中自动切换为 2×2。
        metric_container = QWidget()
        self.metric_container = metric_container
        self.metric_grid = QGridLayout(metric_container)
        self.metric_grid.setContentsMargins(0, 0, 0, 0)
        self.metric_grid.setHorizontalSpacing(12)
        self.metric_grid.setVerticalSpacing(10)
        self.metric_cards = []
        card, self.metric_total = self._create_metric_card("检出总数", "--")
        self.metric_cards.append(card)
        card, self.metric_average = self._create_metric_card("平均粒径", "--")
        self.metric_cards.append(card)
        card, self.metric_median = self._create_metric_card("中位粒径", "--")
        self.metric_cards.append(card)
        card, self.metric_dominant = self._create_metric_card("主要类别", "--")
        self.metric_cards.append(card)
        self._arrange_metric_cards(4)
        content_layout.addWidget(metric_container, 0, Qt.AlignLeft | Qt.AlignTop)

        self.figure = Figure(figsize=(12, 8.8), facecolor="#F5F5F7")
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setMinimumHeight(560)
        self.canvas.setStyleSheet("background:#F5F5F7;")
        content_layout.addWidget(self.canvas)

        scroll.setWidget(content)
        root.addWidget(scroll)

    def _create_metric_card(self, caption, value):
        card = QFrame()
        card.setObjectName("AnalysisMetricCard")
        card.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(16, 13, 16, 13)
        card_layout.setSpacing(4)
        card._adaptive_layout = card_layout
        name = QLabel(caption)
        name.setObjectName("MetricName")
        label = QLabel(value)
        label.setObjectName("MetricValue")
        card_layout.addWidget(name)
        card_layout.addWidget(label)
        return card, label

    def _arrange_metric_cards(self, columns):
        while self.metric_grid.count():
            item = self.metric_grid.takeAt(0)
            if item.widget():
                item.widget().setParent(self.metric_container)
        for index, card in enumerate(self.metric_cards):
            row, column = divmod(index, columns)
            self.metric_grid.addWidget(card, row, column)
        for column in range(4):
            self.metric_grid.setColumnStretch(column, 0)
        self.metric_grid.setColumnStretch(columns, 1)

    def apply_responsive_layout(self, window_width, window_height, scale):
        panel_width = max(int(window_width), 1)
        px = lambda value: max(1, int(round(value * scale)))
        compact = panel_width < 900
        columns = 2 if compact else 4
        self._arrange_metric_cards(columns)

        self.header_layout.setContentsMargins(px(24), px(16), px(24), px(16))
        self.header_layout.setSpacing(px(14))
        self.content_layout.setContentsMargins(px(24), px(22), px(24), px(28))
        self.content_layout.setSpacing(px(18))
        self.btn_back.setFixedWidth(max(108, min(170, px(142))))
        self.combo_filter.setMinimumWidth(max(140, min(230, int(panel_width * 0.22))))

        card_width = max(145, min(245, int((panel_width - px(48) - px(12) * (columns - 1)) / columns)))
        card_height = max(64, min(88, px(78)))
        for card in self.metric_cards:
            card.setMinimumWidth(card_width)
            card.setMaximumWidth(card_width)
            card.setFixedHeight(card_height)
            layout = getattr(card, "_adaptive_layout", None)
            if layout is not None:
                layout.setContentsMargins(px(16), px(13), px(16), px(13))
                layout.setSpacing(px(4))
        self.metric_grid.setHorizontalSpacing(px(12))
        self.metric_grid.setVerticalSpacing(px(10))
        rows = 2 if compact else 1
        self.metric_container.setFixedHeight(rows * card_height + (rows - 1) * px(10))
        self.canvas.setMinimumHeight(max(500, min(900, int(window_height * 0.72))))

    def apply_prepared_data(self, df, file_names):
        self.full_df = df
        self.combo_filter.blockSignals(True)
        self.combo_filter.clear()
        self.combo_filter.addItem("全部样本")
        for name in file_names:
            self.combo_filter.addItem(name)
        self.combo_filter.blockSignals(False)
        self.safe_update_charts()

    def safe_update_charts(self):
        try:
            self.update_charts()
        except Exception as e:
            traceback.print_exc()
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            ax.set_facecolor("#FFFFFF")
            ax.text(0.5, 0.5, f"绘图出错\n{str(e)}", ha="center", va="center",
                    color="#C9342F", fontsize=14)
            ax.axis("off")
            self.canvas.draw_idle()

    @staticmethod
    def _style_axis(ax, title, xlabel=None, ylabel=None, grid_axis="y"):
        ax.set_facecolor("#FFFFFF")
        ax.set_title(title, loc="left", fontsize=14, fontweight="semibold",
                     color="#1D1D1F", pad=15)
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=11, color="#6E6E73", labelpad=8)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=11, color="#6E6E73", labelpad=8)
        ax.tick_params(axis="both", colors="#6E6E73", labelsize=10, length=0)
        if grid_axis:
            ax.grid(axis=grid_axis, color="#E6E6EA", linewidth=0.8, alpha=0.9)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#D8D8DD")
        ax.spines["bottom"].set_color("#D8D8DD")

    def _selected_dataframe(self):
        if self.full_df.empty:
            return self.full_df, "全部样本"
        selected = self.combo_filter.currentText()
        if selected == "全部样本":
            return self.full_df, selected
        return self.full_df[self.full_df["Filename"] == selected], selected

    def _update_metrics(self, df):
        if df.empty:
            for label in (self.metric_total, self.metric_average, self.metric_median, self.metric_dominant):
                label.setText("--")
            return
        sizes = df["Size(um)"].astype(float)
        counts = df["Class"].value_counts()
        dominant = counts.index[0]
        dominant_pct = counts.iloc[0] / len(df) * 100
        self.metric_total.setText(f"{len(df)} 个")
        self.metric_average.setText(f"{sizes.mean():.1f} μm")
        self.metric_median.setText(f"{sizes.median():.1f} μm")
        self.metric_dominant.setText(f"{dominant} · {dominant_pct:.0f}%")

    @staticmethod
    def _histogram_edges(values):
        """生成稳定、等宽且适合显示区间标签的直方图区间。"""
        values = np.asarray(values, dtype=float)
        if values.size == 0:
            return np.array([0.0, 1.0])
        vmin = float(np.min(values))
        vmax = float(np.max(values))
        if math.isclose(vmin, vmax):
            margin = max(abs(vmin) * 0.08, 1.0)
            return np.linspace(vmin - margin, vmax + margin, 4)

        # Freedman–Diaconis 规则，限制箱数，避免小样本过碎或大样本过密。
        q1, q3 = np.percentile(values, [25, 75])
        iqr = q3 - q1
        if iqr > 0 and values.size > 1:
            width = 2 * iqr / np.cbrt(values.size)
            bin_count = int(math.ceil((vmax - vmin) / width)) if width > 0 else 8
        else:
            bin_count = int(math.ceil(np.sqrt(values.size)))
        bin_count = max(4, min(bin_count, 14))
        return np.linspace(vmin, vmax, bin_count + 1)

    @staticmethod
    def _boxplot(ax, size_data, classes, palette):
        box = ax.boxplot(
            size_data, labels=classes, patch_artist=True, widths=0.52,
            showmeans=True,
            meanprops=dict(marker="o", markerfacecolor="#FFFFFF",
                           markeredgecolor="#1D1D1F", markersize=4),
            medianprops=dict(color="#FFFFFF", linewidth=2),
            whiskerprops=dict(color="#8E8E93", linewidth=1.1),
            capprops=dict(color="#8E8E93", linewidth=1.1),
            flierprops=dict(marker="o", markerfacecolor="#FF9F0A",
                            markeredgecolor="none", markersize=3.5, alpha=0.72)
        )
        for i, patch in enumerate(box["boxes"]):
            patch.set_facecolor(palette[i % len(palette)])
            patch.set_edgecolor(palette[i % len(palette)])
            patch.set_alpha(0.88)
        return box

    def _draw_size_range(self, spec, df, palette):
        """绘制类别粒径箱线图；极端异常值存在时自动启用断轴。"""
        classes = list(df["Class"].value_counts().index)
        size_data = [df.loc[df["Class"] == cls, "Size(um)"].astype(float).to_numpy()
                     for cls in classes]
        all_values = np.concatenate([v for v in size_data if len(v) > 0])

        q1, q3 = np.percentile(all_values, [25, 75])
        iqr = q3 - q1
        upper_fence = q3 + 1.5 * iqr
        extreme_fence = q3 + 3.0 * iqr
        inliers = all_values[all_values <= upper_fence]
        outliers = all_values[all_values > upper_fence]
        extreme_outliers = all_values[all_values > extreme_fence]

        # 断轴只针对与主体分布明显分离的极端异常值，普通离群点仍保留在主体轴中。
        use_break = (
            len(extreme_outliers) > 0 and len(inliers) > 0 and
            float(np.min(extreme_outliers)) > float(np.max(inliers)) * 1.22
        )

        if not use_break:
            ax = self.figure.add_subplot(spec)
            self._boxplot(ax, size_data, classes, palette)
            self._style_axis(ax, "类别粒径范围", ylabel="粒径（μm）")
            ax.tick_params(axis="x", rotation=10)
            return

        sub = spec.subgridspec(2, 1, height_ratios=[1.0, 3.2], hspace=0.055)
        ax_top = self.figure.add_subplot(sub[0, 0])
        ax_bottom = self.figure.add_subplot(sub[1, 0], sharex=ax_top)
        self._boxplot(ax_top, size_data, classes, palette)
        self._boxplot(ax_bottom, size_data, classes, palette)

        lower_group = all_values[all_values <= extreme_fence]
        lower_min = max(0.0, float(np.min(all_values)) - max(iqr * 0.15, 1.0))
        lower_max = float(np.max(lower_group)) + max(iqr * 0.20, 1.0)
        upper_min = max(float(np.min(extreme_outliers)) - max(iqr * 0.18, 1.0), lower_max * 1.03)
        upper_max = float(np.max(all_values)) + max(iqr * 0.18, 1.0)
        ax_bottom.set_ylim(lower_min, lower_max)
        ax_top.set_ylim(upper_min, upper_max)

        self._style_axis(ax_top, "类别粒径范围（断轴）", grid_axis="y")
        self._style_axis(ax_bottom, "", ylabel="粒径（μm）", grid_axis="y")
        ax_top.set_xlabel("")
        ax_top.tick_params(axis="x", labelbottom=False)
        ax_bottom.tick_params(axis="x", rotation=10)
        ax_top.spines["bottom"].set_visible(False)
        ax_bottom.spines["top"].set_visible(False)

        # 断轴标记。
        d = 0.012
        kwargs = dict(color="#8E8E93", clip_on=False, linewidth=1.2)
        ax_top.plot((-d, +d), (-d, +d), transform=ax_top.transAxes, **kwargs)
        ax_top.plot((1 - d, 1 + d), (-d, +d), transform=ax_top.transAxes, **kwargs)
        ax_bottom.plot((-d, +d), (1 - d, 1 + d), transform=ax_bottom.transAxes, **kwargs)
        ax_bottom.plot((1 - d, 1 + d), (1 - d, 1 + d), transform=ax_bottom.transAxes, **kwargs)

    @staticmethod
    def _distribution_description(values):
        values = np.asarray(values, dtype=float)
        if values.size < 3:
            return "样本量较少，暂不足以判断粒径分布形态。"
        mean_v = float(np.mean(values))
        median_v = float(np.median(values))
        std_v = float(np.std(values))
        if std_v <= 1e-9:
            return "粒径分布高度集中，样本间尺寸差异较小。"
        skew_indicator = (mean_v - median_v) / std_v
        if skew_indicator > 0.25:
            return "粒径分布呈右偏，少量大粒径目标拉高了平均值。"
        if skew_indicator < -0.25:
            return "粒径分布呈左偏，少量小粒径目标拉低了平均值。"
        return "平均值与中位数接近，粒径分布整体较为均衡。"

    def _draw_summary(self, ax, df, selected_name):
        ax.set_facecolor("#FFFFFF")
        ax.axis("off")
        ax.set_title("分析结论", loc="left", fontsize=14, fontweight="semibold",
                     color="#1D1D1F", pad=15)

        sizes = df["Size(um)"].astype(float).to_numpy()
        counts = df["Class"].value_counts()
        dominant = str(counts.index[0])
        dominant_pct = float(counts.iloc[0] / len(df) * 100)
        q1, q3 = np.percentile(sizes, [25, 75])
        iqr = q3 - q1
        low_fence = q1 - 1.5 * iqr
        high_fence = q3 + 1.5 * iqr
        outlier_count = int(np.sum((sizes < low_fence) | (sizes > high_fence)))
        sample_count = int(df["Filename"].nunique())

        scope_line = (f"本次汇总覆盖 {sample_count} 个样本。" if selected_name == "全部样本"
                      else f"当前分析样本：{selected_name}。")
        lines = [
            scope_line,
            f"共检出 {len(df)} 个目标，{dominant} 为主要类别，占 {dominant_pct:.1f}%。",
            f"粒径中位数为 {np.median(sizes):.1f} μm，四分位范围为 {q1:.1f}–{q3:.1f} μm。",
            self._distribution_description(sizes),
            (f"检测到 {outlier_count} 个统计异常点，箱线图已使用断轴突出主体分布。"
             if outlier_count > 0 else "未发现明显的统计异常粒径点。")
        ]

        y = 0.86
        for idx, line in enumerate(lines):
            prefix = "• " if idx > 0 else ""
            weight = "semibold" if idx == 0 else "normal"
            ax.text(0.05, y, prefix + line, transform=ax.transAxes, ha="left", va="top",
                    fontsize=11.2, color="#3A3A3C", fontweight=weight, wrap=True)
            y -= 0.16 if idx == 0 else 0.145

        ax.text(0.05, 0.08, "提示：异常点不代表检测错误，建议结合原图复核。",
                transform=ax.transAxes, ha="left", va="bottom",
                fontsize=9.5, color="#8E8E93")

    def update_charts(self):
        self.figure.clear()
        df, selected_name = self._selected_dataframe()
        self._update_metrics(df)
        self.lbl_analysis_scope.setText(
            "全部样本汇总 · 类别构成、粒径分布与统计结论"
            if selected_name == "全部样本"
            else f"当前样本：{selected_name} · 类别构成、粒径分布与统计结论"
        )

        if df.empty:
            ax = self.figure.add_subplot(111)
            ax.set_facecolor("#FFFFFF")
            ax.text(0.5, 0.54, "暂无可分析的检测结果", ha="center", va="center",
                    color="#3A3A3C", fontsize=17, fontweight="semibold")
            ax.text(0.5, 0.46, "完成检测后，这里会展示类别构成和粒径分布。", ha="center", va="center",
                    color="#8E8E93", fontsize=12)
            ax.axis("off")
            self.canvas.draw_idle()
            return

        palette = ["#0A84FF", "#30B0C7", "#34C759", "#FF9F0A", "#AF52DE", "#FF375F"]
        # 顶部预留足够空间给子图标题，避免标题被 Figure 边界裁切。
        gs = self.figure.add_gridspec(
            2, 2, left=0.078, right=0.975, top=0.905, bottom=0.078,
            hspace=0.43, wspace=0.31
        )
        type_counts = df["Class"].value_counts().sort_values(ascending=True)
        sizes = df["Size(um)"].astype(float).to_numpy()

        # 1. 类别构成：扩大左侧边距，并缩短过长类别文本，避免与图形/范围文本重叠。
        ax1 = self.figure.add_subplot(gs[0, 0])
        display_names = [name if len(str(name)) <= 16 else str(name)[:15] + "…"
                         for name in type_counts.index]
        bar_colors = [palette[i % len(palette)] for i in range(len(type_counts))]
        bars = ax1.barh(display_names, type_counts.values, color=bar_colors, height=0.56)
        self._style_axis(ax1, "类别构成", "检出数量（个）", grid_axis="x")
        ax1.yaxis.grid(False)
        max_count = max(type_counts.max(), 1)
        ax1.set_xlim(0, max_count * 1.34)
        ax1.margins(y=0.14)
        for bar, value in zip(bars, type_counts.values):
            pct = value / len(df) * 100
            ax1.text(value + max_count * 0.028, bar.get_y() + bar.get_height()/2,
                     f"{int(value)} · {pct:.1f}%", va="center", ha="left",
                     fontsize=9.8, color="#3A3A3C", fontweight="semibold")

        # 2. 粒径直方图：按真实粒径区间统计，并将区间标签放在柱体中心。
        # 极端异常值单独汇总到末端“溢出区间”，避免主体分布被大量空区间压缩。
        ax2 = self.figure.add_subplot(gs[0, 1])
        q1_h, q3_h = np.percentile(sizes, [25, 75])
        iqr_h = q3_h - q1_h
        robust_upper = q3_h + 3.0 * iqr_h if iqr_h > 0 else float(np.max(sizes))
        has_overflow = float(np.max(sizes)) > robust_upper * 1.12
        main_sizes = sizes[sizes <= robust_upper] if has_overflow else sizes
        edges = self._histogram_edges(main_sizes)
        frequencies, _ = np.histogram(main_sizes, bins=edges)
        interval_labels = [f"{edges[i]:.0f}–{edges[i+1]:.0f}" for i in range(len(edges)-1)]
        if has_overflow:
            frequencies = np.append(frequencies, np.sum(sizes > robust_upper))
            interval_labels.append(f"> {robust_upper:.0f}")

        positions = np.arange(len(frequencies), dtype=float)
        ax2.bar(positions, frequencies, width=0.86, align="center",
                color="#0A84FF", alpha=0.86, edgecolor="#FFFFFF", linewidth=1.0)
        self._style_axis(ax2, "粒径分布直方图", "粒径区间（μm）", "频数", grid_axis="y")
        label_step = max(1, math.ceil(len(interval_labels) / 8))
        tick_ids = list(range(0, len(positions), label_step))
        if tick_ids and tick_ids[-1] != len(positions) - 1:
            tick_ids.append(len(positions) - 1)
        ax2.set_xticks([positions[i] for i in tick_ids])
        ax2.set_xticklabels([interval_labels[i] for i in tick_ids], rotation=28, ha="right")
        ax2.set_xlim(-0.62, len(positions) - 0.38)
        ax2.set_ylim(0, max(float(np.max(frequencies)) * 1.24, 1.0))
        if has_overflow:
            ax2.text(0.98, 0.96, "末柱为极端粒径汇总", transform=ax2.transAxes,
                     ha="right", va="top", fontsize=9, color="#8E8E93")

        # 3. 类别粒径范围：异常值显著时自动断轴。
        self._draw_size_range(gs[1, 0], df, palette)

        # 4. 文字分析：全部样本与单个样本统一使用，不再绘制样本检出量或累计分布。
        ax4 = self.figure.add_subplot(gs[1, 1])
        self._draw_summary(ax4, df, selected_name)

        self.canvas.draw_idle()


# ---------------------- 标定对话框 ----------------------
class CalibrationImageLabel(QLabel):
    """支持点击选点、拖拽调整、Ctrl+滚轮缩放"""
    point_updated = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._original_pixmap = None
        self.points = []
        self.drag_idx = -1
        self.setCursor(Qt.CrossCursor)
        self.setMouseTracking(True)
        self.mouse_over_point = -1
        self._zoom_level = 1.0

    def set_original_pixmap(self, pixmap):
        self._original_pixmap = pixmap
        self._zoom_level = 1.0
        self.update()

    def paintEvent(self, event):
        if self._original_pixmap is None or self._original_pixmap.isNull():
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#F1F2F4"))

        w_widget = self.width()
        h_widget = self.height()
        img_w = self._original_pixmap.width()
        img_h = self._original_pixmap.height()

        if w_widget <= 0 or h_widget <= 0 or img_w <= 0 or img_h <= 0:
            painter.end()
            return

        base_scale = min(w_widget / img_w, h_widget / img_h)
        scale = base_scale * self._zoom_level
        pw = int(img_w * scale)
        ph = int(img_h * scale)
        ox = (w_widget - pw) // 2
        oy = (h_widget - ph) // 2

        painter.drawPixmap(ox, oy, pw, ph, self._original_pixmap)

        drawn = []
        for i, (px, py) in enumerate(self.points):
            dx = int(px * scale)
            dy = int(py * scale)
            drawn.append((dx + ox, dy + oy))
            color = QColor("#34C759") if i == self.mouse_over_point else QColor("#0A84FF")
            painter.setBrush(QBrush(color))
            painter.setPen(QPen(Qt.white, 2))
            painter.drawEllipse(QPoint(dx + ox, dy + oy), 8, 8)
            painter.setPen(QPen(QColor("#1D1D1F"), 1))
            painter.drawText(dx + ox + 10, dy + oy - 5, f"P{i+1}")

        if len(drawn) == 2:
            painter.setPen(QPen(QColor("#FF453A"), 2, Qt.DashLine))
            painter.drawLine(drawn[0][0], drawn[0][1], drawn[1][0], drawn[1][1])
            mid_x = (drawn[0][0] + drawn[1][0]) // 2
            mid_y = (drawn[0][1] + drawn[1][1]) // 2
            pix_dist = math.sqrt((drawn[1][0] - drawn[0][0])**2 + (drawn[1][1] - drawn[0][1])**2)
            painter.setPen(QPen(QColor("#1D1D1F"), 2))
            font = painter.font()
            font.setPointSize(11)
            font.setBold(True)
            painter.setFont(font)
            painter.drawText(mid_x - 30, mid_y - 10, f"{pix_dist:.1f} px")

        # Show zoom level
        if self._zoom_level != 1.0:
            painter.setPen(QPen(QColor("#6E6E73"), 1))
            font2 = painter.font()
            font2.setPointSize(9)
            font2.setBold(False)
            painter.setFont(font2)
            painter.drawText(10, 20, f"Zoom: {self._zoom_level:.1f}x")

        painter.end()

    def _to_img_coords(self, event_pos):
        if self._original_pixmap is None or self._original_pixmap.isNull():
            return None
        w_widget = self.width()
        h_widget = self.height()
        img_w = self._original_pixmap.width()
        img_h = self._original_pixmap.height()

        base_scale = min(w_widget / img_w, h_widget / img_h)
        scale = base_scale * self._zoom_level
        pw = int(img_w * scale)
        ph = int(img_h * scale)
        ox = (w_widget - pw) // 2
        oy = (h_widget - ph) // 2

        dx = event_pos.x() - ox
        dy = event_pos.y() - oy
        if dx < 0 or dy < 0 or dx >= pw or dy >= ph:
            return None

        return (dx / scale, dy / scale)

    def wheelEvent(self, event):
        if event.modifiers() == Qt.ControlModifier and self._original_pixmap is not None:
            delta = event.angleDelta().y()
            if delta > 0:
                self._zoom_level = min(self._zoom_level * 1.15, 8.0)
            else:
                self._zoom_level = max(self._zoom_level / 1.15, 1.0)
            self.update()
            event.accept()
        else:
            super().wheelEvent(event)

    def mousePressEvent(self, event):
        if self._original_pixmap is None or event.button() != Qt.LeftButton:
            return
        img_pt = self._to_img_coords(event.pos())
        if img_pt is None:
            return
        ix, iy = img_pt

        w_widget = self.width()
        img_w = self._original_pixmap.width() if self._original_pixmap else 1
        base_scale = w_widget / img_w if img_w > 0 else 1
        scale_display = base_scale * self._zoom_level
        threshold = 15 / scale_display

        for i, (px, py) in enumerate(self.points):
            if math.hypot(ix - px, iy - py) < threshold:
                self.drag_idx = i
                return

        if len(self.points) < 2:
            self.points.append((ix, iy))
        else:
            dists = [math.hypot(ix - p[0], iy - p[1]) for p in self.points]
            idx = dists.index(min(dists))
            self.points[idx] = (ix, iy)

        self.point_updated.emit()
        self.update()

    def mouseMoveEvent(self, event):
        if self._original_pixmap is None:
            return

        if self.drag_idx >= 0:
            img_pt = self._to_img_coords(event.pos())
            if img_pt:
                self.points[self.drag_idx] = img_pt
                self.point_updated.emit()
                self.update()
        else:
            img_pt = self._to_img_coords(event.pos())
            if img_pt is None:
                if self.mouse_over_point != -1:
                    self.mouse_over_point = -1
                    self.update()
                return

            ix, iy = img_pt
            w_widget = self.width()
            img_w = self._original_pixmap.width() if self._original_pixmap else 1
            base_scale = w_widget / img_w if img_w > 0 else 1
            scale_display = base_scale * self._zoom_level
            threshold = 15 / scale_display

            old_hover = self.mouse_over_point
            self.mouse_over_point = -1
            for i, (px, py) in enumerate(self.points):
                if math.hypot(ix - px, iy - py) < threshold:
                    self.mouse_over_point = i
                    break

            if old_hover != self.mouse_over_point:
                self.update()

    def mouseReleaseEvent(self, event):
        self.drag_idx = -1

    def resizeEvent(self, event):
        self.update()
        super().resizeEvent(event)
def detect_scale_bar_points(image_bgr):
    """尝试自动识别标尺线段端点，返回 [(x1, y1), (x2, y2)] 或 None。"""
    if image_bgr is None or not hasattr(image_bgr, "shape"):
        return None
    try:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        if h < 20 or w < 20:
            return None

        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 45, 135)
        min_length = max(35, int(min(w, h) * 0.12))
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180, threshold=max(25, min_length // 3),
            minLineLength=min_length, maxLineGap=max(8, min_length // 12)
        )

        candidates = []
        if lines is not None:
            for item in lines[:, 0, :]:
                x1, y1, x2, y2 = map(int, item)
                dx, dy = x2 - x1, y2 - y1
                length = math.hypot(dx, dy)
                if length < min_length:
                    continue
                angle = abs(math.degrees(math.atan2(dy, dx))) % 180
                axis_distance = min(angle, abs(90 - angle), abs(180 - angle))
                # 标尺通常接近水平或垂直；越长、越接近轴向，得分越高。
                if axis_distance <= 15:
                    border_penalty = 0.78 if (min(x1, x2) < 3 or max(x1, x2) > w - 4 or
                                              min(y1, y2) < 3 or max(y1, y2) > h - 4) else 1.0
                    score = length * (1.0 - axis_distance / 40.0) * border_penalty
                    candidates.append((score, (x1, y1), (x2, y2)))

        # 轮廓法作为补充，适合实心黑/白标尺条。
        for invert in (False, True):
            threshold_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
            _, binary = cv2.threshold(blurred, 0, 255, threshold_type | cv2.THRESH_OTSU)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, w // 80), 3))
            closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                x, y, cw, ch = cv2.boundingRect(contour)
                long_side = max(cw, ch)
                short_side = max(1, min(cw, ch))
                aspect = long_side / short_side
                if long_side < min_length or aspect < 5.0:
                    continue
                if cw >= ch:
                    p1, p2 = (x, y + ch / 2), (x + cw, y + ch / 2)
                else:
                    p1, p2 = (x + cw / 2, y), (x + cw / 2, y + ch)
                score = long_side * min(aspect / 8.0, 1.6)
                candidates.append((score, p1, p2))

        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        best = candidates[0]
        # 对自动结果设置最低可信度，避免把短边框误认为标尺。
        if best[0] < min_length * 0.82:
            return None
        return [(float(best[1][0]), float(best[1][1])),
                (float(best[2][0]), float(best[2][1]))]
    except Exception:
        traceback.print_exc()
        return None


def fit_dialog_to_parent(dialog, parent, preferred_width, preferred_height, minimum_width, minimum_height):
    """让对话框适配父窗口和当前屏幕，避免在小屏幕上超出可用区域。"""
    try:
        if parent is not None and parent.width() > 0 and parent.height() > 0:
            available_w = parent.width()
            available_h = parent.height()
        else:
            screen = QApplication.primaryScreen()
            geometry = screen.availableGeometry() if screen else QRect(0, 0, preferred_width, preferred_height)
            available_w = geometry.width()
            available_h = geometry.height()
        target_w = max(minimum_width, min(preferred_width, int(available_w * 0.94)))
        target_h = max(minimum_height, min(preferred_height, int(available_h * 0.92)))
        dialog.setMinimumSize(minimum_width, minimum_height)
        dialog.resize(target_w, target_h)
    except Exception:
        dialog.resize(preferred_width, preferred_height)


class CalibrationDialog(QDialog):
    calibration_accepted = pyqtSignal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("尺度标定")
        self.setModal(True)
        fit_dialog_to_parent(self, parent, 1200, 920, 820, 650)
        self.setStyleSheet("""
            QDialog { background:#F5F5F7; color:#1D1D1F; }
            QLabel { color:#1D1D1F; font-size:15px; }
            QLabel#DialogTitle { font-size:22px; font-weight:700; }
            QLabel#DialogSub { color:#77777C; font-size:14px; }
            QLabel#ValueLabel { color:#1D1D1F; font-size:15px; font-weight:700; }
            QLabel#SourceIndex {
                min-width:28px; max-width:28px; min-height:28px; max-height:28px;
                border-radius:14px; background:#E8F2FF; color:#0A84FF;
                font-size:14px; font-weight:700;
            }
            QFrame#DialogCard { background:#FFFFFF; border:1px solid #DADADF; border-radius:12px; }
            QFrame#SourceCard { background:#FFFFFF; border:1px solid #DADADF; border-radius:12px; }
            QFrame#SourceCardActive { background:#F7FBFF; border:2px solid #0A84FF; border-radius:12px; }
            QPushButton {
                min-height:42px; padding:0 17px; border-radius:9px;
                border:1px solid #C8C8CE; background:#FFFFFF; color:#1D1D1F;
                font-size:15px; font-weight:600;
            }
            QPushButton:hover { background:#F0F0F3; }
            QPushButton#PrimaryBtn { background:#0A84FF; color:#FFFFFF; border:none; font-weight:700; }
            QPushButton#PrimaryBtn:hover { background:#0077ED; }
            QPushButton:disabled { color:#AEAEB2; background:#F0F0F2; border-color:#DEDEE2; }
            QComboBox, QDoubleSpinBox {
                min-height:40px; padding:0 10px; border:1px solid #C8C8CE;
                border-radius:9px; background:#FFFFFF; color:#1D1D1F; font-size:15px;
            }
            QComboBox QAbstractItemView { background:#FFFFFF; color:#1D1D1F; selection-background-color:#0A84FF; }
        """)

        self.calibration_ratio = None
        self.camera_thread = None
        self.camera_started = False
        self.frozen = False
        self.pixel_distance = 0
        self.image_path = None
        self.last_camera_frame = None
        self.current_source = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(14)

        title = QLabel("尺度标定")
        title.setObjectName("DialogTitle")
        subtitle = QLabel("先选择标定图片来源。系统会尝试自动识别标尺端点；识别失败时仍可手动调整两个端点。")
        subtitle.setObjectName("DialogSub")
        subtitle.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(subtitle)

        # 两种来源明确分组，避免所有按钮混在同一行。
        source_row = QHBoxLayout()
        source_row.setSpacing(14)

        self.import_card = QFrame()
        self.import_card.setObjectName("SourceCard")
        import_layout = QVBoxLayout(self.import_card)
        import_layout.setContentsMargins(17, 15, 17, 16)
        import_layout.setSpacing(8)
        import_head = QHBoxLayout()
        import_index = QLabel("1")
        import_index.setObjectName("SourceIndex")
        import_index.setAlignment(Qt.AlignCenter)
        import_title = QLabel("导入标定图片")
        import_title.setObjectName("ValueLabel")
        import_head.addWidget(import_index)
        import_head.addWidget(import_title)
        import_head.addStretch(1)
        import_layout.addLayout(import_head)
        import_desc = QLabel("适用于已经使用显微镜或相机拍好的标尺图像。")
        import_desc.setObjectName("DialogSub")
        import_desc.setWordWrap(True)
        import_layout.addWidget(import_desc)
        self.btn_load = QPushButton("选择标定图片…")
        self.btn_load.clicked.connect(self.load_image)
        import_layout.addWidget(self.btn_load)
        source_row.addWidget(self.import_card, 1)

        self.camera_card = QFrame()
        self.camera_card.setObjectName("SourceCard")
        camera_layout = QVBoxLayout(self.camera_card)
        camera_layout.setContentsMargins(17, 15, 17, 16)
        camera_layout.setSpacing(8)
        camera_head = QHBoxLayout()
        camera_index = QLabel("2")
        camera_index.setObjectName("SourceIndex")
        camera_index.setAlignment(Qt.AlignCenter)
        camera_title = QLabel("摄像头拍摄")
        camera_title.setObjectName("ValueLabel")
        camera_head.addWidget(camera_index)
        camera_head.addWidget(camera_title)
        camera_head.addStretch(1)
        camera_layout.addLayout(camera_head)
        camera_desc = QLabel("适用于现场对准标尺后直接拍摄并立即完成标定。")
        camera_desc.setObjectName("DialogSub")
        camera_desc.setWordWrap(True)
        camera_layout.addWidget(camera_desc)
        camera_actions = QHBoxLayout()
        camera_actions.setSpacing(8)
        self.combo_camera = QComboBox()
        self.combo_camera.addItems(["0（内置）", "1（外接 1）", "2（外接 2）"])
        self.combo_camera.setMinimumWidth(140)
        self.btn_camera = QPushButton("打开摄像头")
        self.btn_camera.clicked.connect(self.open_camera)
        self.btn_capture = QPushButton("拍摄标定图")
        self.btn_capture.setObjectName("PrimaryBtn")
        self.btn_capture.clicked.connect(self.capture_frame)
        self.btn_capture.setEnabled(False)
        camera_actions.addWidget(self.combo_camera)
        camera_actions.addWidget(self.btn_camera)
        camera_actions.addWidget(self.btn_capture)
        camera_layout.addLayout(camera_actions)
        source_row.addWidget(self.camera_card, 1)
        layout.addLayout(source_row)

        image_card = QFrame()
        image_card.setObjectName("DialogCard")
        image_layout = QVBoxLayout(image_card)
        image_layout.setContentsMargins(10, 10, 10, 10)
        self.image_label = CalibrationImageLabel()
        self.image_label.setStyleSheet("background:#F1F2F4; border-radius:9px;")
        self.image_label.point_updated.connect(self.on_points_changed)
        image_layout.addWidget(self.image_label)
        layout.addWidget(image_card, 1)

        self.lbl_hint = QLabel("请选择上方一种标定图片来源。")
        self.lbl_hint.setObjectName("DialogSub")
        self.lbl_hint.setWordWrap(True)
        layout.addWidget(self.lbl_hint)

        controls = QFrame()
        controls.setObjectName("DialogCard")
        grid = QGridLayout(controls)
        grid.setContentsMargins(16, 14, 16, 15)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(12)

        measure_title = QLabel("标尺参数")
        measure_title.setObjectName("ValueLabel")
        grid.addWidget(measure_title, 0, 0)
        self.lbl_real_dist = QLabel("标尺真实长度")
        self.lbl_real_dist.setObjectName("DialogSub")
        grid.addWidget(self.lbl_real_dist, 0, 1)
        self.spin_dist = QDoubleSpinBox()
        self.spin_dist.setRange(0.001, 100000)
        self.spin_dist.setValue(100)
        self.spin_dist.setSuffix(" μm")
        self.spin_dist.setDecimals(2)
        self.spin_dist.setMinimumWidth(160)
        self.spin_dist.valueChanged.connect(self._try_auto_calculate)
        grid.addWidget(self.spin_dist, 0, 2)
        self.lbl_px_dist = QLabel("像素距离：--")
        self.lbl_px_dist.setObjectName("ValueLabel")
        grid.addWidget(self.lbl_px_dist, 0, 3)
        self.lbl_ratio = QLabel("标定比例：--")
        self.lbl_ratio.setObjectName("ValueLabel")
        grid.addWidget(self.lbl_ratio, 0, 4)

        action_row = QHBoxLayout()
        action_row.addStretch(1)
        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_apply = QPushButton("应用标定")
        self.btn_apply.setObjectName("PrimaryBtn")
        self.btn_apply.clicked.connect(self.accept)
        self.btn_apply.setEnabled(False)
        action_row.addWidget(self.btn_cancel)
        action_row.addWidget(self.btn_apply)
        grid.addLayout(action_row, 1, 0, 1, 5)
        grid.setColumnStretch(3, 1)
        grid.setColumnStretch(4, 1)
        layout.addWidget(controls)

    def _set_source(self, source):
        self.current_source = source
        self.import_card.setObjectName("SourceCardActive" if source == "import" else "SourceCard")
        self.camera_card.setObjectName("SourceCardActive" if source == "camera" else "SourceCard")
        # 重设样式以立即刷新 objectName 对应的 QSS。
        self.import_card.style().unpolish(self.import_card)
        self.import_card.style().polish(self.import_card)
        self.camera_card.style().unpolish(self.camera_card)
        self.camera_card.style().polish(self.camera_card)

    def _reset_measurement(self):
        self.image_label.points = []
        self.pixel_distance = 0
        self.calibration_ratio = None
        self.btn_apply.setEnabled(False)
        self.lbl_px_dist.setText("像素距离：--")
        self.lbl_ratio.setText("标定比例：--")
        self.image_label.update()

    def _set_detected_points(self, points, auto=True):
        if not points or len(points) != 2:
            return False
        self.image_label.points = [(float(x), float(y)) for x, y in points]
        self.image_label.update()
        self.on_points_changed()
        if auto and self.calibration_ratio is not None:
            self.lbl_hint.setText("已自动识别标尺端点并完成比例计算；如端点不准确，可直接拖动蓝色端点修正。")
        return True

    def _try_auto_calculate(self, *_):
        if self.pixel_distance <= 0 or self.spin_dist.value() <= 0:
            self.calibration_ratio = None
            self.btn_apply.setEnabled(False)
            self.lbl_ratio.setText("标定比例：--")
            return
        real_dist = float(self.spin_dist.value())
        self.calibration_ratio = self.pixel_distance / real_dist
        self.lbl_ratio.setText(f"标定比例：{self.calibration_ratio:.6f} px/μm")
        self.btn_apply.setEnabled(True)

    def on_points_changed(self):
        pts = self.image_label.points
        if len(pts) == 2:
            (x1, y1), (x2, y2) = pts
            self.pixel_distance = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            self.lbl_px_dist.setText(f"像素距离：{self.pixel_distance:.2f} px")
            self._try_auto_calculate()
            if self.calibration_ratio is not None:
                self.lbl_hint.setText("端点位置已更新，标定比例已自动重新计算。")
        else:
            self.pixel_distance = 0
            self.calibration_ratio = None
            self.btn_apply.setEnabled(False)
            self.lbl_px_dist.setText("像素距离：--")
            self.lbl_ratio.setText("标定比例：--")
            self.lbl_hint.setText(f"已选 {len(pts)}/2 个端点，请在图像上补充选择。")

    def get_calibration_ratio(self):
        return self.calibration_ratio

    def get_pixel_distance(self):
        return self.pixel_distance

    def showEvent(self, event):
        # 不再自动打开摄像头，避免两种标定方式在进入窗口时混在一起。
        super().showEvent(event)

    def load_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择标尺图片", "", "图片文件 (*.jpg *.jpeg *.png *.bmp)")
        if not path:
            return
        image = cv2.imread(path)
        if image is None:
            QMessageBox.warning(self, "错误", "无法加载图片")
            return
        pixmap = QPixmap(path)
        if pixmap.isNull():
            QMessageBox.warning(self, "错误", "无法加载图片")
            return

        if self.camera_thread is not None:
            self.close_camera()
        self._set_source("import")
        self.image_path = path
        self.frozen = True
        self.image_label.set_original_pixmap(pixmap)
        self._reset_measurement()

        points = detect_scale_bar_points(image)
        if points:
            self._set_detected_points(points, auto=True)
        else:
            self.lbl_hint.setText("图片已导入，但未可靠识别到标尺线段。请在标尺两端各点击一次，比例会自动计算。")

    def open_camera(self):
        """打开/关闭摄像头。"""
        if self.camera_thread is not None:
            self.close_camera()
            return

        self._set_source("camera")
        self.frozen = False
        self.last_camera_frame = None
        self._reset_measurement()
        self.camera_thread = CameraThread(camera_id=self.combo_camera.currentIndex())
        self.camera_thread.frame_signal.connect(self.on_camera_frame)
        self.camera_thread.start()
        self.camera_started = True
        self.btn_camera.setText("关闭摄像头")
        self.btn_capture.setEnabled(True)
        self.lbl_hint.setText("摄像头已打开。对准标尺并保持清晰，然后点击“拍摄标定图”。按住ctrl+滑轮可缩放画面")

    def close_camera(self):
        if self.camera_thread is not None:
            self.camera_thread.stop()
            self.camera_thread.wait(1000)
            self.camera_thread = None
        self.frozen = False
        self.btn_camera.setText("打开摄像头")
        self.btn_capture.setEnabled(False)

    def on_camera_frame(self, frame):
        if self.camera_thread is None or self.frozen:
            return
        self.last_camera_frame = frame.copy()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        self.image_label.set_original_pixmap(QPixmap.fromImage(qimg))

    def capture_frame(self):
        """冻结当前帧，自动识别标尺端点并计算比例。"""
        if self.camera_thread is None or self.last_camera_frame is None:
            QMessageBox.warning(self, "提示", "尚未获取到摄像头画面")
            return
        self._set_source("camera")
        self.frozen = True
        frame = self.last_camera_frame.copy()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        self.image_label.set_original_pixmap(QPixmap.fromImage(qimg))
        self._reset_measurement()

        points = detect_scale_bar_points(frame)
        if points:
            self._set_detected_points(points, auto=True)
        else:
            self.lbl_hint.setText("拍摄完成，但未可靠识别到标尺线段。请在标尺两端各点击一次，比例会自动计算。")

    def reject(self):
        self.close_camera()
        super().reject()

    def accept(self):
        self.close_camera()
        super().accept()

    def closeEvent(self, event):
        self.close_camera()
        super().closeEvent(event)


class AnalysisPreparationThread(QThread):
    finished_signal = pyqtSignal(object, list)  # 返回 DataFrame 和 有效文件名列表
    error_signal = pyqtSignal(str)

    def __init__(self, temp_dir, image_list, class_names, calibration_ratio=None):
        super().__init__()
        self.temp_dir = temp_dir
        self.image_list = image_list
        self.class_names = class_names
        self.calibration_ratio = calibration_ratio
    def run(self):
        try:
            data = []
            valid_files = []

            for img_path in self.image_list:
                base_name = os.path.basename(img_path)
                valid_files.append(base_name)

                txt_path = os.path.join(self.temp_dir, os.path.splitext(base_name)[0] + '.txt')
                if not os.path.exists(txt_path):
                    continue

                img = cv2.imread(img_path)
                if img is None: continue
                h, w = img.shape[:2]

                try:
                    with open(txt_path, 'r', encoding="utf-8") as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) < 5: continue
                            cls_id = int(parts[0])
                            w_norm = float(parts[3])
                            h_norm = float(parts[4])
                            cls_name = self.class_names[cls_id] if cls_id in self.class_names else str(cls_id)
                            size_um = calculate_um_size(w_norm, h_norm, w, h, self.calibration_ratio)

                            data.append({
                                'Filename': base_name,
                                'Class': cls_name,
                                'Size(um)': size_um,
                                'Count': 1
                            })
                except Exception:
                    continue

            df = pd.DataFrame(data)
            self.finished_signal.emit(df, valid_files)
        except Exception as e:
            traceback.print_exc()
            self.error_signal.emit(str(e))

class CameraThread(QThread):
    frame_signal = pyqtSignal(object)

    def __init__(self, camera_id=0, parent=None):
        super().__init__(parent)
        self.camera_id = camera_id
        self.running = True

    def run(self):
        try:
            cap = cv2.VideoCapture(self.camera_id)
        except:
            return
        if not cap.isOpened():
            return
        while self.running and cap.isOpened():
            ret, frame = cap.read()
            if ret:
                self.frame_signal.emit(frame)
            self.msleep(30)
        cap.release()

    def stop(self):
        self.running = False

# ---------------------- 4. 检测线程 ----------------------


# ---------------------- 实时拍摄对话框 ----------------------
class CameraCaptureDialog(QDialog):
    def __init__(self, temp_dir, parent=None):
        super().__init__(parent)
        self.temp_dir = temp_dir
        self.captured_images = []
        self.camera_thread = None
        self.camera_started = False
        self.frozen = False
        self.last_frame = None

        self.setWindowTitle("相机采集")
        self.setModal(True)
        fit_dialog_to_parent(self, parent, 1320, 900, 760, 560)
        self.setStyleSheet("""
            QDialog { background:#F5F5F7; color:#1D1D1F; }
            QLabel { color:#1D1D1F; font-size:15px; }
            QLabel#DialogTitle { font-size:22px; font-weight:700; }
            QLabel#DialogSub { color:#77777C; font-size:14px; }
            QFrame#DialogCard { background:#FFFFFF; border:1px solid #DADADF; border-radius:12px; }
            QPushButton {
                min-height:42px; padding:0 18px; border-radius:9px;
                border:1px solid #C8C8CE; background:#FFFFFF; color:#1D1D1F;
                font-size:15px; font-weight:600;
            }
            QPushButton:hover { background:#F0F0F3; }
            QPushButton#PrimaryBtn { background:#0A84FF; color:#FFFFFF; border:none; font-weight:700; }
            QPushButton#PrimaryBtn:hover { background:#0077ED; }
            QComboBox {
                min-height:40px; padding:0 10px; border:1px solid #C8C8CE;
                border-radius:9px; background:#FFFFFF; color:#1D1D1F; font-size:15px;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(14)

        top = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        title = QLabel("相机采集")
        title.setObjectName("DialogTitle")
        self.lbl_info = QLabel("对准样本后拍照，可连续采集多张图像。")
        self.lbl_info.setObjectName("DialogSub")
        title_box.addWidget(title)
        title_box.addWidget(self.lbl_info)
        top.addLayout(title_box)
        top.addStretch(1)
        self.lbl_count = QLabel("已采集 0 张")
        self.lbl_count.setStyleSheet("font-size:16px;font-weight:700;color:#0A67C7;")
        top.addWidget(self.lbl_count)
        layout.addLayout(top)

        image_card = QFrame()
        image_card.setObjectName("DialogCard")
        image_layout = QVBoxLayout(image_card)
        image_layout.setContentsMargins(10, 10, 10, 10)
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.image_label.setStyleSheet("background:#ECEEF1;border-radius:9px;")
        image_layout.addWidget(self.image_label)
        layout.addWidget(image_card, 1)

        controls = QFrame()
        controls.setObjectName("DialogCard")
        ctrl_layout = QHBoxLayout(controls)
        ctrl_layout.setContentsMargins(16, 12, 16, 12)
        ctrl_layout.setSpacing(10)
        camera_label = QLabel("摄像头")
        camera_label.setObjectName("DialogSub")
        self.combo_camera = QComboBox()
        self.combo_camera.addItems(["0（内置）", "1（外接 1）", "2（外接 2）"])
        self.combo_camera.setMinimumWidth(100)
        self.combo_camera.setMaximumWidth(180)
        self.btn_capture = QPushButton("拍摄当前画面")
        self.btn_capture.setObjectName("PrimaryBtn")
        self.btn_capture.clicked.connect(self.capture_image)
        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_done = QPushButton("完成采集")
        self.btn_done.clicked.connect(self.accept)
        ctrl_layout.addWidget(camera_label)
        ctrl_layout.addWidget(self.combo_camera)
        ctrl_layout.addWidget(self.btn_capture)
        ctrl_layout.addStretch(1)
        ctrl_layout.addWidget(self.btn_cancel)
        ctrl_layout.addWidget(self.btn_done)
        layout.addWidget(controls)

    def showEvent(self, event):
        super().showEvent(event)
        if not self.camera_started:
            self.camera_started = True
            self.start_camera()

    def start_camera(self):
        self.camera_thread = CameraThread(camera_id=self.combo_camera.currentIndex(), parent=self)
        self.camera_thread.frame_signal.connect(self.on_frame)
        self.camera_thread.start()

    def stop_camera(self):
        if self.camera_thread is not None:
            self.camera_thread.stop()
            self.camera_thread.wait(1000)
            self.camera_thread = None

    def on_frame(self, frame):
        try:
            if self.camera_thread is None:
                return
            if self.last_frame is None and not self.isVisible():
                return
            self.last_frame = frame.copy()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
            pixmap = QPixmap.fromImage(qimg)
            scaled = pixmap.scaled(self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.image_label.setPixmap(scaled)
        except:
            pass

    def capture_image(self):
        if self.last_frame is None:
            QMessageBox.warning(self, "警告", "未获取到图像，请稍候")
            return
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filename = f"capture_{timestamp}.jpg"
        filepath = os.path.join(self.temp_dir, filename)
        cv2.imwrite(filepath, self.last_frame)
        self.captured_images.append(filepath)
        self.lbl_count.setText(f"已采集 {len(self.captured_images)} 张")
        self.lbl_info.setText(f"已采集 {len(self.captured_images)} 张，可继续拍摄或完成采集。")

    def get_captured_images(self):
        return self.captured_images

    def accept(self):
        self.stop_camera()
        super().accept()

    def reject(self):
        self.stop_camera()
        super().reject()

    def closeEvent(self, event):
        self.stop_camera()
        super().closeEvent(event)

class ParamSettingsDialog(QDialog):
    """统一设置智能识别与像素分割参数。"""

    def __init__(self, params, parent=None):
        super().__init__(parent)
        self.setWindowTitle("参数设置")
        self.setModal(True)
        self.setMinimumWidth(420)
        self.setStyleSheet("""
            QDialog { background:#F5F5F7; }
            QLabel { color:#1D1D1F; font-size:14px; }
            QLabel#ParamTitle { font-size:15px; font-weight:700; }
            QFrame#ModePanel {
                background:#FFFFFF; border:1.5px solid #C9C9D0; border-radius:10px;
            }
            QPushButton#PrimaryBtn {
                min-height:38px; padding:0 22px; border-radius:8px; border:none;
                background:#0A84FF; color:white; font-size:14px; font-weight:700;
            }
            QPushButton#PrimaryBtn:hover { background:#0077ED; }
            QPushButton#SecondaryBtn {
                min-height:38px; padding:0 20px; border-radius:8px;
                background:#FFFFFF; color:#1D1D1F; font-size:14px;
                border:1px solid #C9C9D0;
            }
            QComboBox, QDoubleSpinBox, QSpinBox {
                min-height:34px; padding:0 10px; border-radius:7px;
                border:1px solid #C9C9D0; background:#FFFFFF; font-size:14px;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(14)

        # 智能识别参数
        ai_group = QFrame()
        ai_group.setObjectName("ModePanel")
        ai_lay = QVBoxLayout(ai_group)
        ai_lay.setContentsMargins(14, 12, 14, 12)
        ai_lay.setSpacing(10)
        ai_title = QLabel("智能识别（模型）")
        ai_title.setObjectName("ParamTitle")
        ai_lay.addWidget(ai_title)
        conf_row = QHBoxLayout()
        conf_row.addWidget(QLabel("置信度阈值"))
        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setRange(0.01, 1.00)
        self.spin_conf.setSingleStep(0.05)
        self.spin_conf.setDecimals(2)
        self.spin_conf.setValue(float(params.get("conf", 0.35)))
        conf_row.addWidget(self.spin_conf, 1)
        ai_lay.addLayout(conf_row)
        iou_row = QHBoxLayout()
        iou_row.addWidget(QLabel("IoU 阈值"))
        self.spin_iou = QDoubleSpinBox()
        self.spin_iou.setRange(0.01, 1.00)
        self.spin_iou.setSingleStep(0.05)
        self.spin_iou.setDecimals(2)
        self.spin_iou.setValue(float(params.get("iou", 0.60)))
        iou_row.addWidget(self.spin_iou, 1)
        ai_lay.addLayout(iou_row)
        layout.addWidget(ai_group)

        # 像素分割参数
        seg_group = QFrame()
        seg_group.setObjectName("ModePanel")
        seg_lay = QVBoxLayout(seg_group)
        seg_lay.setContentsMargins(14, 12, 14, 12)
        seg_lay.setSpacing(10)
        seg_title = QLabel("像素分割（传统算法）")
        seg_title.setObjectName("ParamTitle")
        seg_lay.addWidget(seg_title)
        method_row = QHBoxLayout()
        method_row.addWidget(QLabel("分割方法"))
        self.combo_method = QComboBox()
        self.combo_method.addItems(TRADITIONAL_METHODS)
        self.combo_method.setCurrentIndex(int(params.get("seg_method", 0)))
        method_row.addWidget(self.combo_method, 1)
        seg_lay.addLayout(method_row)
        area_row = QHBoxLayout()
        area_row.addWidget(QLabel("最小面积 (px)"))
        self.spin_area = QSpinBox()
        self.spin_area.setRange(10, 100000)
        self.spin_area.setSingleStep(10)
        self.spin_area.setValue(int(params.get("min_area", 50)))
        area_row.addWidget(self.spin_area, 1)
        seg_lay.addLayout(area_row)

        # 各算法专属参数（选择不同算法时显示对应参数）
        seg_opts = params.get("seg_opts", {}) or {}
        self.seg_option_rows = {}   # method_key -> (容器 QWidget, 参数字典 {key: spin})

        def _add_opt_row(method_key, label, spin):
            """为某算法添加一行参数；spin 由调用方创建。"""
            if method_key not in self.seg_option_rows:
                self.seg_option_rows[method_key] = []
            w = QWidget()
            row = QHBoxLayout(w)
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(QLabel(label))
            row.addWidget(spin, 1)
            seg_lay.addWidget(w)
            self.seg_option_rows[method_key].append((w, spin))

        def _make_int_spin(default, lo, hi, step=1, suffix=""):
            s = QSpinBox()
            s.setRange(lo, hi)
            s.setSingleStep(step)
            s.setValue(int(default))
            if suffix:
                s.setSuffix(suffix)
            return s

        otsu_opts = seg_opts.get("otsu", TRADITIONAL_METHOD_OPTS["otsu"])
        adaptive_opts = seg_opts.get("adaptive", TRADITIONAL_METHOD_OPTS["adaptive"])
        hsv_opts = seg_opts.get("hsv_green", TRADITIONAL_METHOD_OPTS["hsv_green"])
        canny_opts = seg_opts.get("canny", TRADITIONAL_METHOD_OPTS["canny"])

        _add_opt_row("otsu", "形态学核大小", _make_int_spin(otsu_opts.get("kernel", 5), 3, 15, 2, " px"))
        _add_opt_row("adaptive", "邻域块大小", _make_int_spin(adaptive_opts.get("block_size", 31), 11, 99, 2, " px"))
        _add_opt_row("adaptive", "阈值常数 C", _make_int_spin(adaptive_opts.get("c", 10), -50, 50))
        _add_opt_row("hsv_green", "H 最小值", _make_int_spin(hsv_opts.get("h_min", 35), 0, 179))
        _add_opt_row("hsv_green", "H 最大值", _make_int_spin(hsv_opts.get("h_max", 90), 0, 179))
        _add_opt_row("hsv_green", "S 最小值", _make_int_spin(hsv_opts.get("s_min", 40), 0, 255))
        _add_opt_row("hsv_green", "V 最小值", _make_int_spin(hsv_opts.get("v_min", 40), 0, 255))
        _add_opt_row("canny", "低阈值", _make_int_spin(canny_opts.get("low", 50), 0, 255))
        _add_opt_row("canny", "高阈值", _make_int_spin(canny_opts.get("high", 150), 0, 255))
        _add_opt_row("canny", "形态学核大小", _make_int_spin(canny_opts.get("kernel", 7), 3, 15, 2, " px"))
        self._seg_option_map = {
            "otsu": {"形态学核大小": "kernel"},
            "adaptive": {"邻域块大小": "block_size", "阈值常数 C": "c"},
            "hsv_green": {"H 最小值": "h_min", "H 最大值": "h_max",
                          "S 最小值": "s_min", "V 最小值": "v_min"},
            "canny": {"低阈值": "low", "高阈值": "high", "形态学核大小": "kernel"},
        }
        self.combo_method.currentIndexChanged.connect(self._sync_seg_option_visibility)
        self._sync_seg_option_visibility()
        layout.addWidget(seg_group)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_cancel = QPushButton("取消")
        btn_cancel.setObjectName("SecondaryBtn")
        btn_cancel.clicked.connect(self.reject)
        btn_ok = QPushButton("保存")
        btn_ok.setObjectName("PrimaryBtn")
        btn_ok.clicked.connect(self.accept)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_ok)
        layout.addLayout(btn_row)

    def get_params(self):
        return {
            "conf": self.spin_conf.value(),
            "iou": self.spin_iou.value(),
            "seg_method": self.combo_method.currentIndex(),
            "min_area": self.spin_area.value(),
            "seg_opts": self._collect_seg_opts(),
        }

    def _sync_seg_option_visibility(self):
        """根据当前算法显示对应参数行。"""
        if not hasattr(self, "seg_option_rows"):
            return
        method_key = TRADITIONAL_METHOD_KEYS[self.combo_method.currentIndex()]
        for mkey, rows in self.seg_option_rows.items():
            visible = (mkey == method_key)
            for w, spin in rows:
                w.setVisible(visible)
                spin.setEnabled(visible)

    def _collect_seg_opts(self):
        """收集每个算法当前保存的参数值。"""
        opts = {}
        for method_key, rows in self.seg_option_rows.items():
            opts[method_key] = {}
            for w, spin in rows:
                label = w.layout().itemAt(0).widget().text()
                key = self._seg_option_map.get(method_key, {}).get(label)
                if key:
                    opts[method_key][key] = spin.value()
        return opts


class DetectionThread(QThread):
    progress_signal = pyqtSignal(int, str)  # 进度(0-100), 状态文字
    finished_signal = pyqtSignal(dict, bool)  # class_names, 是否生成了物化信息表
    error_signal = pyqtSignal(str)

    def __init__(self, model_path, image_paths, temp_dir,
                 confidence_threshold=0.35, iou_threshold=0.60,
                 calibration_ratio=None):
        super().__init__()
        self.model_path = model_path
        self.image_paths = image_paths
        self.temp_dir = temp_dir
        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        # 标定比例单位：px/μm；换算成 μm/px 用于物化信息表
        ratio = float(calibration_ratio) if calibration_ratio else None
        self.um_per_px = (1.0 / ratio) if (ratio and ratio > 0) else 1.2
        self.is_running = True

    def run(self):
        try:
            self.progress_signal.emit(1, "正在加载模型…")
            model = YOLO(self.model_path)
            class_names = model.names
            total_images = len(self.image_paths)
            device = "cpu"
            if DETECTION_DEVICE == "auto":
                import torch
                device = 0 if torch.cuda.is_available() else "cpu"
            else:
                device = DETECTION_DEVICE
            predict_args = {
                "conf": self.confidence_threshold,
                "iou": self.iou_threshold,
                "device": device,
                "save": False,
                "verbose": False,
            }
            particle_rows = []

            for i, img_path in enumerate(self.image_paths):
                if not self.is_running: break
                results = model.predict(source=img_path, **predict_args)
                result = results[0]
                base_name = os.path.basename(img_path)
                stem = os.path.splitext(base_name)[0]
                txt_path = os.path.join(self.temp_dir, stem + ".txt")
                img_height, img_width = result.orig_shape

                masks = getattr(result, "masks", None)
                mask_objects = []
                img_rgb = None
                if masks is not None and result.boxes is not None and len(result.boxes):
                    img_bgr = cv2.imread(img_path)
                    if img_bgr is not None:
                        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

                with open(txt_path, "w", encoding="utf-8") as f:
                    for j, box in enumerate(result.boxes):
                        cls_id = int(box.cls.item())
                        conf = box.conf.item()
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        cx = (x1 + x2) / 2 / img_width
                        cy = (y1 + y2) / 2 / img_height
                        w = (x2 - x1) / img_width
                        h = (y2 - y1) / img_height

                        # 收集掩膜多边形与物化特征（分割模型用掩膜，检测模型用检测框近似）
                        morph_label = ""
                        if img_rgb is not None:
                            if masks is not None and len(masks.data) > j:
                                feat = compute_particle_features(
                                    result, j, img_rgb, class_names[cls_id], self.um_per_px
                                )
                                if feat is not None:
                                    morph_label = feat["形态类别"]
                                mask_objects.append({
                                    "cls": cls_id,
                                    "conf": float(conf),
                                    "polygons": mask_polygons_by_index(masks, j),
                                    "morph": morph_label,
                                })
                            else:
                                feat = compute_box_features(
                                    box.xyxy[0].tolist(), img_rgb, class_names[cls_id],
                                    self.um_per_px, img_height, img_width
                                )
                                if feat is not None:
                                    morph_label = feat["形态类别"]
                            if feat is not None:
                                feat.update({
                                    "样品编号": SAMPLE_INFO["样品编号"],
                                    "图片批次": BATCH_ID,
                                    "图片序号": image_serial(img_path),
                                    "颗粒序号": j + 1,
                                    "全局颗粒ID": f"G{len(particle_rows) + 1}",
                                })
                                particle_rows.append(feat)
                        line = f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {conf:.6f}"
                        if morph_label:
                            line += f" {morph_label}"
                        f.write(line + "\n")

                if mask_objects:
                    masks_path = os.path.join(self.temp_dir, stem + "_masks.json")
                    with open(masks_path, "w", encoding="utf-8") as f:
                        json.dump(mask_objects, f, ensure_ascii=False)

                self.progress_signal.emit(
                    int((i + 1) / total_images * 100),
                    f"识别中 {i + 1}/{total_images}：{os.path.basename(img_path)}"
                )

            has_table = False
            if particle_rows:
                image_format = os.path.splitext(self.image_paths[0])[1].lstrip(".").upper()
                build_physico_excel(particle_rows, self.temp_dir,
                                    len(self.image_paths), image_format)
                _save_particle_payload(self.temp_dir, particle_rows,
                                       len(self.image_paths), image_format)
                has_table = True

            self.finished_signal.emit(class_names, has_table)
        except Exception as e:
            traceback.print_exc()
            self.error_signal.emit(str(e))

    def stop(self):
        self.is_running = False


class TraditionalSegmentationThread(QThread):
    """不调用模型，用传统图像算法做像素分割，输出与智能识别一致的标注与表格。"""
    progress_signal = pyqtSignal(int, str)  # 进度(0-100), 状态文字
    finished_signal = pyqtSignal(dict, bool)  # class_names, 是否生成了物化信息表
    error_signal = pyqtSignal(str)

    def __init__(self, image_paths, temp_dir, method="otsu", min_area=50,
                 calibration_ratio=None, opts=None):
        super().__init__()
        self.image_paths = image_paths
        self.temp_dir = temp_dir
        self.method = method
        self.min_area = int(min_area)
        self.opts = opts or {}
        ratio = float(calibration_ratio) if calibration_ratio else None
        self.um_per_px = (1.0 / ratio) if (ratio and ratio > 0) else 1.2
        self.is_running = True

    def run(self):
        try:
            class_names = dict(TRADITIONAL_CLASSES)
            total_images = len(self.image_paths)
            particle_rows = []

            for i, img_path in enumerate(self.image_paths):
                if not self.is_running:
                    break
                img_bgr = cv2.imread(img_path)
                stem = os.path.splitext(os.path.basename(img_path))[0]
                if img_bgr is not None:
                    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                    img_h, img_w = img_bgr.shape[:2]
                    objects = traditional_segment(img_bgr, self.method, self.min_area, self.opts)

                    txt_path = os.path.join(self.temp_dir, stem + ".txt")
                    mask_objects = []
                    with open(txt_path, "w", encoding="utf-8") as f:
                        for n_obj, obj in enumerate(objects, start=1):
                            cls_id = obj["cls"]
                            conf = obj["conf"]
                            x1, y1, x2, y2 = obj["xyxy"]
                            cx = (x1 + x2) / 2 / img_w
                            cy = (y1 + y2) / 2 / img_h
                            bw = (x2 - x1) / img_w
                            bh = (y2 - y1) / img_h
                            feat = particle_features_from_mask(
                                obj["mask_bool"], img_rgb, class_names[cls_id],
                                self.um_per_px
                            )
                            morph_label = ""
                            if feat is not None:
                                morph_label = feat["形态类别"]
                            mask_objects.append({
                                "cls": cls_id,
                                "conf": conf,
                                "polygons": obj["polygons"],
                                "morph": morph_label,
                            })
                            if feat is not None:
                                feat.update({
                                    "样品编号": SAMPLE_INFO["样品编号"],
                                    "图片批次": BATCH_ID,
                                    "图片序号": image_serial(img_path),
                                    "颗粒序号": n_obj,
                                    "全局颗粒ID": f"G{len(particle_rows) + 1}",
                                })
                                particle_rows.append(feat)
                            line = f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {conf:.6f}"
                            if morph_label:
                                line += f" {morph_label}"
                            f.write(line + "\n")

                    if mask_objects:
                        with open(os.path.join(self.temp_dir, stem + "_masks.json"),
                                  "w", encoding="utf-8") as f:
                            json.dump(mask_objects, f, ensure_ascii=False)
                else:
                    # 图片读取失败时清空旧结果，避免残留
                    with open(os.path.join(self.temp_dir, stem + ".txt"), "w", encoding="utf-8") as f:
                        pass

                self.progress_signal.emit(
                    int((i + 1) / total_images * 100),
                    f"分割中 {i + 1}/{total_images}：{os.path.basename(img_path)}"
                )

            has_table = False
            if particle_rows:
                image_format = os.path.splitext(self.image_paths[0])[1].lstrip(".").upper()
                build_physico_excel(particle_rows, self.temp_dir,
                                    len(self.image_paths), image_format)
                _save_particle_payload(self.temp_dir, particle_rows,
                                       len(self.image_paths), image_format)
                has_table = True

            self.finished_signal.emit(class_names, has_table)
        except Exception as e:
            traceback.print_exc()
            self.error_signal.emit(str(e))

    def stop(self):
        self.is_running = False


# ---------------------- 导出进度弹窗 ----------------------
class SaveProgressDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("处理进度")
        self.setFixedSize(440, 180)
        self.setWindowModality(Qt.ApplicationModal)
        # 移除关闭按钮，防止用户在中途强制关闭导致数据损坏
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowCloseButtonHint)

        # 单独为进度弹窗设置明亮主题的样式，确保黑色字体
        self.setStyleSheet("""
            QDialog {
                background-color: #f5f5f5;
            }
            QLabel {
                color: #000000;
                font-size: 14px;
                font-weight: bold;
            }
            QProgressBar {
                min-height: 28px;
                max-height: 28px;
                color: #000000;
                text-align: center;
                border: 1px solid #b3b3b3;
                border-radius: 5px;
                background-color: #e0e0e0;
                font-size: 13px;
                font-weight: bold;
            }
            QProgressBar::chunk {
                background-color: #007acc;
                border-radius: 4px;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 22)
        layout.setSpacing(14)

        self.lbl_status = QLabel("正在处理...")
        self.lbl_status.setAlignment(Qt.AlignCenter)
        self.lbl_status.setMinimumHeight(24)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setAlignment(Qt.AlignCenter)
        self.progress_bar.setFixedHeight(28)

        layout.addStretch(1)
        layout.addWidget(self.lbl_status)
        layout.addWidget(self.progress_bar)
        layout.addStretch(1)


# ---------------------- 保存线程 ----------------------



def _save_annotated_result_images(image_list, temp_dir, class_names,
                                  calibration_ratio, output_dir,
                                  morph_labels=False):
    """保存逐张检测标注图，返回成功保存的文件路径列表。"""
    import re as _re
    import os as _os
    import cv2 as _cv2

    _os.makedirs(output_dir, exist_ok=True)
    saved_paths = []
    used_names = set()

    for index, image_path in enumerate(image_list, start=1):
        image = _cv2.imread(image_path)
        if image is None:
            continue
        base_name = _os.path.basename(image_path)
        txt_path = _os.path.join(
            temp_dir, _os.path.splitext(base_name)[0] + ".txt"
        )
        annotated, _ = draw_boxes_on_image(
            image, txt_path, class_names, calibration_ratio, morph_labels
        )
        masks_json = _os.path.join(
            temp_dir, _os.path.splitext(base_name)[0] + "_masks.json"
        )
        annotated = overlay_masks_on_image(annotated, masks_json, class_names)

        stem = _os.path.splitext(base_name)[0]
        safe_stem = _re.sub(r'[\\/:*?"<>|]+', "_", stem).strip(" ._") or f"sample_{index}"
        candidate = f"{index:03d}_{safe_stem}_标注.png"
        suffix = 2
        while candidate.lower() in used_names:
            candidate = f"{index:03d}_{safe_stem}_标注_{suffix}.png"
            suffix += 1
        used_names.add(candidate.lower())
        output_path = _os.path.join(output_dir, candidate)

        success, encoded = _cv2.imencode(".png", annotated)
        if not success:
            continue
        # 使用 tofile，兼容 Windows 中文路径。
        encoded.tofile(output_path)
        saved_paths.append(output_path)

    return saved_paths


def _generate_docx_report(image_list, temp_dir, class_names, calibration_ratio,
                          root_save_path, model_name="未注明",
                          confidence_threshold=0.35, iou_threshold=0.60,
                          morph_labels=False):
    """生成结构规范、适用于政府业务研判场景的微塑料检测技术报告。"""
    import os as _os
    import math as _math
    import cv2 as _cv2
    import numpy as _np
    import pandas as _pd
    from datetime import datetime
    from io import BytesIO

    from docx import Document
    from docx.shared import Cm, Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
    from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
    from docx.enum.section import WD_SECTION_START
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    now = datetime.now()
    report_no = f"MP-{now:%Y%m%d-%H%M%S}"
    report_filename = "微塑料检测分析报告.docx"
    report_path = _os.path.join(root_save_path, report_filename)
    _os.makedirs(root_save_path, exist_ok=True)

    ACCENT = "1F4E79"
    ACCENT_LIGHT = "D9E2F3"
    LIGHT_GRAY = "F2F2F2"
    MID_GRAY = "D9D9D9"
    TEXT_GRAY = RGBColor(0, 0, 0)

    def _class_name(class_id):
        if isinstance(class_names, dict):
            return class_names.get(class_id, str(class_id))
        if isinstance(class_names, (list, tuple)) and 0 <= class_id < len(class_names):
            return class_names[class_id]
        return str(class_id)

    raw_data = []
    image_records = []
    for img_path in image_list:
        base_name = _os.path.basename(img_path)
        image = _cv2.imread(img_path)
        if image is None:
            image_records.append({"path": img_path, "name": base_name, "readable": False})
            continue
        height, width = image.shape[:2]
        image_records.append({
            "path": img_path,
            "name": base_name,
            "readable": True,
            "width": width,
            "height": height,
        })
        txt_path = _os.path.join(temp_dir, _os.path.splitext(base_name)[0] + ".txt")
        if not _os.path.exists(txt_path):
            continue
        try:
            with open(txt_path, "r", encoding="utf-8") as file:
                for line in file:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    class_id = int(parts[0])
                    width_norm = float(parts[3])
                    height_norm = float(parts[4])
                    confidence = float(parts[5]) if len(parts) >= 6 else _np.nan
                    raw_data.append({
                        "Filename": base_name,
                        "Class": _class_name(class_id),
                        "Size(um)": calculate_um_size(
                            width_norm, height_norm, width, height, calibration_ratio
                        ),
                        "Confidence": confidence,
                    })
        except Exception as exc:
            __import__("sys").stderr.write(f"Read detection data failed ({base_name}): {exc}\n")

    df = _pd.DataFrame(raw_data, columns=["Filename", "Class", "Size(um)", "Confidence"])
    total_images = len(image_list)
    valid_images = sum(1 for item in image_records if item.get("readable"))
    total_particles = len(df)

    if total_particles:
        class_counts = df["Class"].value_counts()
        dominant_class = str(class_counts.index[0])
        dominant_count = int(class_counts.iloc[0])
        dominant_pct = dominant_count / total_particles * 100
        sizes = df["Size(um)"].astype(float)
        size_mean = float(sizes.mean())
        size_median = float(sizes.median())
        size_q1 = float(sizes.quantile(0.25))
        size_q3 = float(sizes.quantile(0.75))
        size_min = float(sizes.min())
        size_max = float(sizes.max())
        iqr = size_q3 - size_q1
        outlier_mask = ((sizes < size_q1 - 1.5 * iqr) | (sizes > size_q3 + 1.5 * iqr)) if iqr > 0 else _pd.Series(False, index=sizes.index)
        outlier_count = int(outlier_mask.sum())
        detected_sample_count = int(df["Filename"].nunique())
        confidence_values = df["Confidence"].dropna().astype(float)
        mean_confidence = float(confidence_values.mean()) if not confidence_values.empty else None
    else:
        class_counts = _pd.Series(dtype=int)
        dominant_class = "无"
        dominant_count = 0
        dominant_pct = 0.0
        size_mean = size_median = size_q1 = size_q3 = size_min = size_max = 0.0
        outlier_count = 0
        detected_sample_count = 0
        mean_confidence = None

    document = Document()
    document.core_properties.title = "微塑料检测分析报告"
    document.core_properties.subject = "微塑料图像检测与统计分析"
    document.core_properties.keywords = "微塑料, 图像检测, 技术报告, 业务研判"
    document.core_properties.comments = "本报告由微塑料智能检测与分析系统自动生成。"

    section = document.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.7)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(2.8)
    section.right_margin = Cm(2.6)
    section.header_distance = Cm(0.5)
    section.footer_distance = Cm(1.2)
    section.different_first_page_header_footer = False

    def _clear_font_theme_attributes(fonts):
        for attr_name in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            key = qn(f"w:{attr_name}")
            if key in fonts.attrib:
                del fonts.attrib[key]

    def set_run_font(run, east_asia="FangSong_GB2312", size=Pt(12), bold=None,
                     color=None, italic=None, latin_font="Times New Roman"):
        run.font.name = latin_font
        run.font.size = size
        if bold is not None:
            run.font.bold = bold
        if italic is not None:
            run.font.italic = italic
        if color is not None:
            run.font.color.rgb = color
        r_pr = run._element.get_or_add_rPr()
        fonts = r_pr.get_or_add_rFonts()
        _clear_font_theme_attributes(fonts)
        fonts.set(qn("w:eastAsia"), east_asia)
        fonts.set(qn("w:ascii"), latin_font)
        fonts.set(qn("w:hAnsi"), latin_font)
        fonts.set(qn("w:cs"), latin_font)
        return run

    def set_style_font(style, east_asia, size, bold=False,
                       latin_font="Times New Roman"):
        style.font.name = latin_font
        style.font.size = size
        style.font.bold = bold
        r_pr = style.element.get_or_add_rPr()
        fonts = r_pr.get_or_add_rFonts()
        _clear_font_theme_attributes(fonts)
        fonts.set(qn("w:eastAsia"), east_asia)
        fonts.set(qn("w:ascii"), latin_font)
        fonts.set(qn("w:hAnsi"), latin_font)
        fonts.set(qn("w:cs"), latin_font)

    normal = document.styles["Normal"]
    set_style_font(normal, "FangSong_GB2312", Pt(12), False)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(0)

    heading1 = document.styles["Heading 1"]
    set_style_font(heading1, "SimHei", Pt(16), True, latin_font="SimHei")
    heading1.font.color.rgb = RGBColor(0, 0, 0)
    heading1.paragraph_format.space_before = Pt(14)
    heading1.paragraph_format.space_after = Pt(8)
    heading1.paragraph_format.keep_with_next = True

    heading2 = document.styles["Heading 2"]
    set_style_font(heading2, "SimHei", Pt(14), True, latin_font="SimHei")
    heading2.font.color.rgb = RGBColor(0, 0, 0)
    heading2.paragraph_format.space_before = Pt(10)
    heading2.paragraph_format.space_after = Pt(6)
    heading2.paragraph_format.keep_with_next = True

    heading3 = document.styles["Heading 3"]
    set_style_font(heading3, "SimHei", Pt(12), True, latin_font="SimHei")
    heading3.font.color.rgb = RGBColor(0, 0, 0)
    heading3.paragraph_format.space_before = Pt(8)
    heading3.paragraph_format.space_after = Pt(4)
    heading3.paragraph_format.keep_with_next = True

    def add_field(paragraph, field_code):
        run = paragraph.add_run()
        begin = OxmlElement("w:fldChar")
        begin.set(qn("w:fldCharType"), "begin")
        instruction = OxmlElement("w:instrText")
        instruction.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        instruction.text = field_code
        separate = OxmlElement("w:fldChar")
        separate.set(qn("w:fldCharType"), "separate")
        text = OxmlElement("w:t")
        text.text = "1"
        end = OxmlElement("w:fldChar")
        end.set(qn("w:fldCharType"), "end")
        run._r.extend([begin, instruction, separate, text, end])
        set_run_font(run, "SimSun", Pt(9), color=TEXT_GRAY)

    # 报告不设置页眉，仅保留页码页脚。
    footer = section.footer
    footer_p = footer.paragraphs[0]
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(footer_p.add_run("第 "), "SimSun", Pt(9), color=TEXT_GRAY)
    add_field(footer_p, "PAGE")
    set_run_font(footer_p.add_run(" 页  共 "), "SimSun", Pt(9), color=TEXT_GRAY)
    add_field(footer_p, "NUMPAGES")
    set_run_font(footer_p.add_run(" 页"), "SimSun", Pt(9), color=TEXT_GRAY)

    def set_cell_shading(cell, fill):
        tc_pr = cell._tc.get_or_add_tcPr()
        shading = tc_pr.find(qn("w:shd"))
        if shading is None:
            shading = OxmlElement("w:shd")
            tc_pr.append(shading)
        shading.set(qn("w:fill"), fill)

    def set_cell_margins(cell, top=80, start=90, bottom=80, end=90):
        tc = cell._tc
        tc_pr = tc.get_or_add_tcPr()
        tc_mar = tc_pr.first_child_found_in("w:tcMar")
        if tc_mar is None:
            tc_mar = OxmlElement("w:tcMar")
            tc_pr.append(tc_mar)
        for margin_name, margin_value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
            node = tc_mar.find(qn(f"w:{margin_name}"))
            if node is None:
                node = OxmlElement(f"w:{margin_name}")
                tc_mar.append(node)
            node.set(qn("w:w"), str(margin_value))
            node.set(qn("w:type"), "dxa")

    def repeat_header(row):
        tr_pr = row._tr.get_or_add_trPr()
        tbl_header = OxmlElement("w:tblHeader")
        tbl_header.set(qn("w:val"), "true")
        tr_pr.append(tbl_header)

    def set_table_borders(table, color="A6A6A6", size="6"):
        tbl_pr = table._tbl.tblPr
        borders = tbl_pr.first_child_found_in("w:tblBorders")
        if borders is None:
            borders = OxmlElement("w:tblBorders")
            tbl_pr.append(borders)
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            tag = borders.find(qn(f"w:{edge}"))
            if tag is None:
                tag = OxmlElement(f"w:{edge}")
                borders.append(tag)
            tag.set(qn("w:val"), "single")
            tag.set(qn("w:sz"), size)
            tag.set(qn("w:color"), color)

    def _set_border_node(parent, edge, value="nil", size="0", color="000000"):
        node = parent.find(qn(f"w:{edge}"))
        if node is None:
            node = OxmlElement(f"w:{edge}")
            parent.append(node)
        node.set(qn("w:val"), value)
        node.set(qn("w:sz"), size)
        node.set(qn("w:space"), "0")
        node.set(qn("w:color"), color)

    def remove_table_borders(table):
        tbl_pr = table._tbl.tblPr
        borders = tbl_pr.first_child_found_in("w:tblBorders")
        if borders is None:
            borders = OxmlElement("w:tblBorders")
            tbl_pr.append(borders)
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            _set_border_node(borders, edge, "nil", "0", "000000")

    def set_three_line_table(table):
        """Apply a standard black three-line table: top, header rule and bottom."""
        tbl_pr = table._tbl.tblPr
        borders = tbl_pr.first_child_found_in("w:tblBorders")
        if borders is None:
            borders = OxmlElement("w:tblBorders")
            tbl_pr.append(borders)
        _set_border_node(borders, "top", "single", "12", "000000")
        _set_border_node(borders, "bottom", "single", "12", "000000")
        for edge in ("left", "right", "insideH", "insideV"):
            _set_border_node(borders, edge, "nil", "0", "000000")
        if table.rows:
            for cell in table.rows[0].cells:
                tc_pr = cell._tc.get_or_add_tcPr()
                tc_borders = tc_pr.first_child_found_in("w:tcBorders")
                if tc_borders is None:
                    tc_borders = OxmlElement("w:tcBorders")
                    tc_pr.append(tc_borders)
                _set_border_node(tc_borders, "bottom", "single", "8", "000000")

    def set_row_cant_split(row):
        tr_pr = row._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        tr_pr.append(cant_split)

    def set_cell_text(cell, text, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER,
                      size=Pt(9.5), font="SimSun", color=RGBColor(0, 0, 0)):
        cell.text = ""
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_margins(cell)
        p = cell.paragraphs[0]
        p.alignment = align
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.15
        set_run_font(p.add_run(str(text)), font, size, bold=bold, color=color)

    def add_table_caption(text):
        p = document.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.keep_with_next = True
        set_run_font(p.add_run(text), "SimSun", Pt(10), bold=True)

    def add_formal_table(caption, headers, rows, widths=None, font_size=Pt(9.5)):
        if caption:
            add_table_caption(caption)
        table = document.add_table(rows=1, cols=len(headers))
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        table.style = None
        repeat_header(table.rows[0])
        for index, header_text in enumerate(headers):
            cell = table.rows[0].cells[index]
            set_cell_shading(cell, "FFFFFF")
            set_cell_text(cell, header_text, bold=True, size=Pt(9.5),
                          font="SimHei", color=RGBColor(0, 0, 0))
            if widths and index < len(widths):
                cell.width = widths[index]
        set_row_cant_split(table.rows[0])
        for row_values in rows:
            row = table.add_row()
            set_row_cant_split(row)
            cells = row.cells
            for column_index, value in enumerate(row_values):
                set_cell_shading(cells[column_index], "FFFFFF")
                alignment = WD_ALIGN_PARAGRAPH.LEFT if column_index == 1 and len(headers) > 2 else WD_ALIGN_PARAGRAPH.CENTER
                set_cell_text(cells[column_index], value, align=alignment,
                              size=font_size, color=RGBColor(0, 0, 0))
                if widths and column_index < len(widths):
                    cells[column_index].width = widths[column_index]
        set_three_line_table(table)
        spacer = document.add_paragraph()
        spacer.paragraph_format.space_after = Pt(2)
        return table

    def add_body(text, first_indent=True, bold_prefix=None, color=RGBColor(0, 0, 0)):
        p = document.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_after = Pt(4)
        if first_indent:
            p.paragraph_format.first_line_indent = Cm(0.85)
        if bold_prefix and text.startswith(bold_prefix):
            set_run_font(p.add_run(bold_prefix), "FangSong_GB2312", Pt(12), bold=True, color=color)
            set_run_font(p.add_run(text[len(bold_prefix):]), "FangSong_GB2312", Pt(12), color=color)
        else:
            set_run_font(p.add_run(text), "FangSong_GB2312", Pt(12), color=color)
        return p

    def add_bullet(text):
        p = document.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.85)
        p.paragraph_format.first_line_indent = Cm(-0.45)
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_after = Pt(3)
        set_run_font(p.add_run("（一）"), "FangSong_GB2312", Pt(12), bold=True)
        set_run_font(p.add_run(text), "FangSong_GB2312", Pt(12))
        return p

    figure_index = 0

    def add_figure(image_stream, caption, width=Cm(15.5)):
        nonlocal figure_index
        figure_index += 1
        image_stream.seek(0)
        document.add_picture(image_stream, width=width)
        picture_paragraph = document.paragraphs[-1]
        picture_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        picture_paragraph.paragraph_format.space_after = Pt(2)
        picture_paragraph.paragraph_format.keep_with_next = True
        p = document.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(8)
        p.paragraph_format.keep_together = True
        set_run_font(p.add_run(f"图 {figure_index}  {caption}"), "SimSun", Pt(9.5))

    def add_heading(text, level=1):
        p = document.add_heading(text, level=level)
        p.paragraph_format.keep_with_next = True
        size_map = {1: Pt(16), 2: Pt(14), 3: Pt(12)}
        heading_size = size_map.get(level, Pt(12))
        for run in p.runs:
            set_run_font(
                run, "SimHei", heading_size, bold=True,
                color=RGBColor(0, 0, 0), latin_font="SimHei"
            )
        return p

    def configure_matplotlib_fonts():
        from matplotlib import font_manager
        preferred_fonts = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Noto Sans CJK JP"]
        selected_font = None
        for font_name in preferred_fonts:
            try:
                font_manager.findfont(font_name, fallback_to_default=False)
                selected_font = font_name
                break
            except Exception:
                continue
        if selected_font is None:
            noto_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
            if _os.path.exists(noto_path):
                selected_font = font_manager.FontProperties(fname=noto_path).get_name()
        matplotlib.rcParams["font.sans-serif"] = [selected_font or "DejaVu Sans"]
        matplotlib.rcParams["axes.unicode_minus"] = False

    def make_overall_chart(data_frame):
        """生成克制、正式的总体类别构成与粒径分布图。"""
        configure_matplotlib_fonts()
        figure = Figure(figsize=(11.2, 5.8), facecolor="#F5F7FA")
        FigureCanvasAgg(figure)
        grid = figure.add_gridspec(
            1, 2, width_ratios=[1.02, 1.18],
            left=0.075, right=0.965, top=0.88, bottom=0.19, wspace=0.27,
        )

        navy = "#244A6B"
        blue = "#4F7FA6"
        light_blue = "#A9C3D8"
        orange = "#B96A2C"
        green = "#4F7B66"
        grid_color = "#DDE2E7"
        text_color = "#000000"
        muted = "#000000"

        def style_panel(ax):
            ax.set_facecolor("#FFFFFF")
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#D6DCE2")
                spine.set_linewidth(0.8)
            ax.tick_params(axis="both", labelsize=8.8, colors=muted, length=0)
            ax.set_axisbelow(True)

        counts = data_frame["Class"].value_counts().sort_values(ascending=True)
        ax1 = figure.add_subplot(grid[0, 0])
        style_panel(ax1)
        bar_colors = [blue] * len(counts)
        if bar_colors:
            bar_colors[-1] = navy
        bars = ax1.barh(counts.index, counts.values, color=bar_colors, height=0.56)
        ax1.set_title("类别构成", loc="left", fontsize=12.5, fontweight="bold",
                      color=text_color, pad=14)
        ax1.text(1.0, 1.035, f"共 {len(data_frame)} 个目标 · {len(counts)} 个类别",
                 transform=ax1.transAxes, ha="right", va="bottom",
                 fontsize=8.5, color=muted)
        ax1.set_xlabel("检出数量（个）", fontsize=9.2, color=muted, labelpad=8)
        ax1.grid(axis="x", linestyle="-", linewidth=0.7, color=grid_color)
        ax1.yaxis.grid(False)
        max_value = max(int(counts.max()), 1)
        ax1.set_xlim(0, max_value * 1.33)
        ax1.margins(y=0.16)
        for bar, value in zip(bars, counts.values):
            ax1.text(
                value + max_value * 0.025,
                bar.get_y() + bar.get_height() / 2,
                f"{int(value)}  |  {value / len(data_frame) * 100:.1f}%",
                va="center", ha="left", fontsize=8.7,
                color=text_color, fontweight="semibold",
            )

        ax2 = figure.add_subplot(grid[0, 1])
        style_panel(ax2)
        values = data_frame["Size(um)"].astype(float).to_numpy()
        if len(values) <= 3:
            bin_edges = 3
        else:
            bin_edges = _np.histogram_bin_edges(values, bins="fd")
            if len(bin_edges) - 1 < 5:
                bin_edges = _np.histogram_bin_edges(values, bins=5)
            elif len(bin_edges) - 1 > 12:
                bin_edges = _np.histogram_bin_edges(values, bins=12)
        counts_hist, edges, patches = ax2.hist(
            values, bins=bin_edges, color=light_blue,
            edgecolor=navy, linewidth=0.75, alpha=0.95,
        )
        mean_value = float(_np.mean(values))
        median_value = float(_np.median(values))
        ax2.axvline(mean_value, color=orange, linewidth=1.8,
                    label=f"均值 {mean_value:.1f} μm")
        ax2.axvline(median_value, color=green, linewidth=1.8, linestyle="--",
                    label=f"中位数 {median_value:.1f} μm")
        ax2.set_title("粒径分布", loc="left", fontsize=12.5, fontweight="bold",
                      color=text_color, pad=14)
        ax2.text(1.0, 1.035, f"范围 {values.min():.1f}—{values.max():.1f} μm",
                 transform=ax2.transAxes, ha="right", va="bottom",
                 fontsize=8.5, color=muted)
        ax2.set_xlabel("粒径（μm）", fontsize=9.2, color=muted, labelpad=8)
        ax2.set_ylabel("频数（个）", fontsize=9.2, color=muted, labelpad=7)
        ax2.grid(axis="y", linestyle="-", linewidth=0.7, color=grid_color)
        ax2.xaxis.grid(False)
        legend = ax2.legend(frameon=False, fontsize=8.4, loc="upper right")
        for text in legend.get_texts():
            text.set_color(muted)

        q1 = float(_np.percentile(values, 25))
        q3 = float(_np.percentile(values, 75))
        summary = (
            f"粒径中位数 {median_value:.1f} μm    |    "
            f"四分位范围 {q1:.1f}—{q3:.1f} μm    |    "
            f"主要类别 {counts.index[-1]}（{counts.iloc[-1] / len(data_frame) * 100:.1f}%）"
        )
        figure.text(
            0.52, 0.075, summary, ha="center", va="center",
            fontsize=9.1, color=text_color,
            bbox=dict(boxstyle="round,pad=0.55", facecolor="#FFFFFF",
                      edgecolor="#D6DCE2", linewidth=0.8),
        )
        stream = BytesIO()
        figure.savefig(stream, dpi=190, facecolor=figure.get_facecolor())
        stream.seek(0)
        figure.clear()
        return stream

    def make_boxplot_chart(data_frame):
        configure_matplotlib_fonts()
        classes = list(data_frame["Class"].value_counts().index)
        values_by_class = [
            data_frame.loc[data_frame["Class"] == class_name, "Size(um)"].astype(float).to_numpy()
            for class_name in classes
        ]
        figure = Figure(figsize=(10.8, 4.6), facecolor="white")
        FigureCanvasAgg(figure)
        ax = figure.add_subplot(111)
        boxplot = ax.boxplot(
            values_by_class,
            labels=classes,
            patch_artist=True,
            widths=0.52,
            showmeans=True,
            medianprops=dict(color="white", linewidth=1.8),
            meanprops=dict(marker="o", markerfacecolor="white", markeredgecolor="#1F1F1F", markersize=4),
            whiskerprops=dict(color="#7F7F7F", linewidth=1.0),
            capprops=dict(color="#7F7F7F", linewidth=1.0),
            flierprops=dict(marker="o", markerfacecolor="#B4C6E7", markeredgecolor="none", markersize=3, alpha=0.7),
        )
        colors = ["#1F4E79", "#8497B0", "#5B9BD5", "#A5A5A5", "#70AD47", "#8064A2"]
        for index, patch in enumerate(boxplot["boxes"]):
            patch.set_facecolor(colors[index % len(colors)])
            patch.set_edgecolor(colors[index % len(colors)])
            patch.set_alpha(0.92)

        all_values = data_frame["Size(um)"].astype(float).to_numpy()
        if len(all_values) >= 4:
            lower = float(_np.percentile(all_values, 1))
            upper = float(_np.percentile(all_values, 99))
            span = upper - lower
            if span > 0:
                ax.set_ylim(max(0, lower - span * 0.12), upper + span * 0.18)
        ax.set_title("不同类别粒径分布", loc="left", fontsize=12, fontweight="bold", color="#000000", pad=12)
        ax.set_ylabel("粒径（μm）", fontsize=9.5, color="#000000")
        ax.tick_params(axis="both", labelsize=9, colors="#404040", length=0)
        ax.grid(axis="y", linestyle="--", linewidth=0.7, color="#D9D9D9")
        ax.set_axisbelow(True)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#D9D9D9")
        if outlier_count:
            ax.text(0.99, 0.98, f"注：主体坐标范围按 1%—99% 分位展示，极端值 {outlier_count} 个见统计表。",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#000000")
        figure.subplots_adjust(left=0.10, right=0.97, top=0.90, bottom=0.20)
        stream = BytesIO()
        figure.savefig(stream, dpi=180, bbox_inches="tight", facecolor="white")
        stream.seek(0)
        figure.clear()
        return stream

    def make_annotated_montage():
        """生成无缝、近似方形且尽量少空白格的检测标注图拼图。"""
        readable_records = [item for item in image_records if item.get("readable")]
        image_count = len(readable_records)
        if image_count == 0:
            return None, (0, 0)

        # 在接近正方形的前提下优先减少空白单元格。
        best_layout = None
        for rows_candidate in range(1, int(_math.ceil(_math.sqrt(image_count))) + 1):
            cols_candidate = int(_math.ceil(image_count / rows_candidate))
            empty_cells = rows_candidate * cols_candidate - image_count
            shape_penalty = abs(rows_candidate - cols_candidate)
            score = (shape_penalty, empty_cells, rows_candidate * cols_candidate)
            if best_layout is None or score < best_layout[0]:
                best_layout = (score, rows_candidate, cols_candidate)
        _, rows, columns = best_layout
        if rows > columns:
            rows, columns = columns, rows

        ratios = []
        for item in readable_records:
            width = max(int(item.get("width", 1)), 1)
            height = max(int(item.get("height", 1)), 1)
            ratios.append(width / height)
        median_ratio = float(_np.median(ratios)) if ratios else 4 / 3
        median_ratio = min(max(median_ratio, 0.75), 1.8)
        cell_width = 900
        cell_height = max(500, int(cell_width / median_ratio))
        montage = _np.full(
            (rows * cell_height, columns * cell_width, 3),
            255, dtype=_np.uint8,
        )

        def fit_cover(image, target_width, target_height):
            source_h, source_w = image.shape[:2]
            scale = max(
                target_width / max(source_w, 1),
                target_height / max(source_h, 1),
            )
            resized_w = max(target_width, int(round(source_w * scale)))
            resized_h = max(target_height, int(round(source_h * scale)))
            interpolation = _cv2.INTER_AREA if scale < 1 else _cv2.INTER_CUBIC
            resized = _cv2.resize(
                image, (resized_w, resized_h), interpolation=interpolation
            )
            x0 = max(0, (resized_w - target_width) // 2)
            y0 = max(0, (resized_h - target_height) // 2)
            return resized[y0:y0 + target_height, x0:x0 + target_width]

        for index, item in enumerate(readable_records):
            image = _cv2.imread(item["path"])
            if image is None:
                continue
            txt_path = _os.path.join(
                temp_dir, _os.path.splitext(item["name"])[0] + ".txt"
            )
            annotated, _ = draw_boxes_on_image(
                image, txt_path, class_names, calibration_ratio, morph_labels
            )
            masks_json = _os.path.join(
                temp_dir, _os.path.splitext(item["name"])[0] + "_masks.json"
            )
            annotated = overlay_masks_on_image(annotated, masks_json, class_names)
            tile = fit_cover(annotated, cell_width, cell_height)
            row = index // columns
            column = index % columns
            y0 = row * cell_height
            x0 = column * cell_width
            montage[y0:y0 + cell_height, x0:x0 + cell_width] = tile

        max_output_width = 3400
        if montage.shape[1] > max_output_width:
            resize_scale = max_output_width / montage.shape[1]
            montage = _cv2.resize(
                montage,
                (max_output_width, int(montage.shape[0] * resize_scale)),
                interpolation=_cv2.INTER_AREA,
            )
        success, buffer = _cv2.imencode(".png", montage)
        if not success:
            return None, (rows, columns)
        return BytesIO(buffer.tobytes()), (rows, columns)

    # -------------------- 封面 --------------------
    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p.paragraph_format.space_after = Pt(48)

    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(18)
    set_run_font(p.add_run("微塑料检测分析报告"), "SimHei", Pt(28), bold=True)

    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(42)

    cover_rows = [
        ["报告编号", report_no],
        ["项目名称", "微塑料图像检测与统计分析"],
        ["委托/使用单位", ""],
        ["样品来源", ""],
        ["检测对象", f"图像样本 {total_images} 份"],
        ["检测模型", model_name or "未注明"],
        ["报告日期", now.strftime("%Y年%m月%d日")],
    ]
    cover_table = document.add_table(rows=0, cols=2)
    cover_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cover_table.autofit = False
    for index, (label, value) in enumerate(cover_rows):
        cells = cover_table.add_row().cells
        set_cell_shading(cells[0], "FFFFFF")
        set_cell_text(cells[0], label, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=Pt(11), font="SimHei")
        set_cell_text(cells[1], value, align=WD_ALIGN_PARAGRAPH.LEFT, size=Pt(11), font="FangSong_GB2312")
        cells[0].width = Cm(4.0)
        cells[1].width = Cm(11.5)
    set_table_borders(cover_table, color="000000", size="8")

    for _ in range(3):
        document.add_paragraph()
    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(p.add_run("微塑料智能检测与分析系统"), "SimSun", Pt(12), bold=True)
    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(p.add_run(now.strftime("%Y年%m月")), "SimSun", Pt(12))
    document.add_page_break()

    # -------------------- 摘要 --------------------
    add_heading("摘要", 1)
    if total_particles:
        abstract = (
            f"本次任务共接收图像样本 {total_images} 份，其中可读取图像 {valid_images} 份，"
            f"在当前模型与参数条件下共识别疑似微塑料目标 {total_particles} 个，涉及 {len(class_counts)} 个类别。"
            f"主要类别为“{dominant_class}”，检出 {dominant_count} 个，占全部目标的 {dominant_pct:.1f}%。"
            f"粒径中位数为 {size_median:.1f} μm，四分位范围为 {size_q1:.1f}—{size_q3:.1f} μm，"
            f"总体范围为 {size_min:.1f}—{size_max:.1f} μm。"
        )
        if outlier_count:
            abstract += f"按四分位距规则识别粒径异常值 {outlier_count} 个，相关目标需结合原图复核。"
    else:
        abstract = (
            f"本次任务共接收图像样本 {total_images} 份，其中可读取图像 {valid_images} 份。"
            "在当前模型、图像和参数条件下未识别到疑似微塑料目标。未检出结果不等同于样品中不存在微塑料，"
            "仍应结合采样代表性、图像质量和确认性检测进行判断。"
        )
    add_body(abstract)

    summary_rows = [
        ["图像样本数", f"{total_images} 份"],
        ["有效图像数", f"{valid_images} 份"],
        ["检出目标总数", f"{total_particles} 个"],
        ["有检出样本数", f"{detected_sample_count} 份"],
        ["主要类别", f"{dominant_class}" + (f"（{dominant_pct:.1f}%）" if total_particles else "")],
        ["平均粒径", f"{size_mean:.1f} μm" if total_particles else "--"],
        ["中位粒径", f"{size_median:.1f} μm" if total_particles else "--"],
        ["标定状态", f"已标定，{calibration_ratio:.6f} px/μm" if calibration_ratio else "未采用实测标定，使用默认换算关系"],
    ]
    if mean_confidence is not None:
        summary_rows.append(["平均置信度", f"{mean_confidence:.3f}"])
    add_formal_table("表 1  检测结果摘要", ["项目", "结果"], summary_rows,
                     widths=[Cm(5.0), Cm(10.5)], font_size=Pt(10.5))
    document.add_page_break()

    # -------------------- 一、检测依据与方法 --------------------
    add_heading("一、检测依据与方法", 1)
    add_heading("（一）检测依据", 2)
    add_body("1. 用户提供的样本图像、标定图像及相关参数。", first_indent=False)
    add_body("2. 微塑料智能检测与分析系统内部算法流程及当前模型配置。", first_indent=False)
    add_body("3. 适用标准或技术文件：", first_indent=False)

    add_heading("（二）检测方法", 2)
    method_rows = [
        ["图像输入", "导入已有样本图像或通过摄像头采集图像"],
        ["尺度标定", f"采用实测标定比例 {calibration_ratio:.6f} px/μm" if calibration_ratio else "未采用实测标定，粒径按软件默认换算关系估算"],
        ["目标检测", f"采用 {model_name or '当前配置模型'} 进行目标识别；置信度阈值 {confidence_threshold:.2f}，IoU 阈值 {iou_threshold:.2f}"],
        ["粒径计算", "依据目标外接框宽、高计算等效粒径，并换算为微米"],
        ["统计分析", "按样本和类别统计数量、比例、均值、中位数、四分位数及范围"],
    ]
    add_formal_table("表 2  检测技术路线", ["环节", "方法说明"], method_rows,
                     widths=[Cm(3.2), Cm(12.3)], font_size=Pt(10))

    add_heading("（三）主要参数", 2)
    parameter_rows = [
        ["检测模型", model_name or "未注明"],
        ["置信度阈值", f"{confidence_threshold:.2f}"],
        ["IoU 阈值", f"{iou_threshold:.2f}"],
        ["计算设备", "CPU"],
        ["标定比例", f"{calibration_ratio:.6f} px/μm" if calibration_ratio else "默认换算关系"],
    ]
    add_formal_table("表 3  主要检测参数", ["参数", "设置"], parameter_rows,
                     widths=[Cm(5.0), Cm(10.5)], font_size=Pt(10))

    # -------------------- 二、检测结果 --------------------
    add_heading("二、检测结果", 1)
    add_heading("（一）样品与检测信息", 2)
    sample_rows = []
    for index, item in enumerate(image_records, start=1):
        sample_name = item["name"]
        sub_df = df[df["Filename"] == sample_name] if total_particles else _pd.DataFrame()
        count = len(sub_df)
        if count:
            sub_counts = sub_df["Class"].value_counts()
            main_class = str(sub_counts.index[0])
            avg_size = f"{sub_df['Size(um)'].astype(float).mean():.1f}"
            result_note = "已检出"
        else:
            main_class = "--"
            avg_size = "--"
            result_note = "未检出" if item.get("readable") else "图像无法读取"
        sample_rows.append([index, sample_name, count, main_class, avg_size, result_note])
    add_formal_table(
        "表 4  样品与检测信息",
        ["序号", "样本文件", "检出数量（个）", "主要类别", "平均粒径（μm）", "备注"],
        sample_rows,
        widths=[Cm(1.2), Cm(5.0), Cm(2.3), Cm(2.2), Cm(2.5), Cm(2.3)],
        font_size=Pt(9),
    )

    add_heading("（二）总体统计", 2)
    if total_particles:
        overall_rows = []
        for class_name, count in class_counts.items():
            class_sizes = df.loc[df["Class"] == class_name, "Size(um)"].astype(float)
            overall_rows.append([
                class_name,
                int(count),
                f"{count / total_particles * 100:.1f}%",
                f"{class_sizes.mean():.1f}",
                f"{class_sizes.median():.1f}",
                f"{class_sizes.quantile(0.25):.1f}—{class_sizes.quantile(0.75):.1f}",
                f"{class_sizes.min():.1f}—{class_sizes.max():.1f}",
            ])
        add_formal_table(
            "表 5  各类别检测统计",
            ["类别", "数量（个）", "占比", "平均粒径（μm）", "中位粒径（μm）", "四分位范围（μm）", "最小—最大（μm）"],
            overall_rows,
            widths=[Cm(2.5), Cm(1.7), Cm(1.5), Cm(2.2), Cm(2.2), Cm(2.6), Cm(2.7)],
            font_size=Pt(8.5),
        )

    try:
        montage_stream, montage_layout = make_annotated_montage()
        if montage_stream is not None:
            add_figure(
                montage_stream,
                "样本检测标注图拼图",
                width=Cm(15.6),
            )
    except Exception as exc:
        add_body(f"样本检测标注图拼图生成失败：{exc}", first_indent=False,
                 color=RGBColor(0, 0, 0))

    if total_particles:
        add_figure(make_overall_chart(df), "总体类别构成与粒径分布")
        add_figure(make_boxplot_chart(df), "不同类别粒径分布（主体范围）")
    else:
        add_body("在当前模型、图像和参数条件下未识别到疑似微塑料目标，因此不生成类别和粒径统计图。")

    add_heading("（三）综合分析", 2)
    if total_particles:
        analysis_text = (
            f"本次共识别疑似微塑料目标 {total_particles} 个，主要类别为“{dominant_class}”，"
            f"占比 {dominant_pct:.1f}%。粒径平均值为 {size_mean:.1f} μm，中位数为 {size_median:.1f} μm，"
            f"四分位范围为 {size_q1:.1f}—{size_q3:.1f} μm。"
        )
        if abs(size_mean - size_median) > max(1.0, 0.15 * max(size_median, 1.0)):
            direction = "右偏" if size_mean > size_median else "左偏"
            analysis_text += f"平均值与中位数存在一定差异，粒径分布呈现一定的{direction}特征。"
        if outlier_count:
            analysis_text += f"按四分位距规则识别异常粒径目标 {outlier_count} 个，应结合标注图逐一复核。"
        add_body(analysis_text)
    else:
        add_body("本次未检出疑似微塑料目标。该结果仅反映当前图像和算法条件，不能排除因目标尺寸过小、成像质量不足、类别不在模型范围内等因素导致的漏检。")

    # -------------------- 三、质量控制与有效性说明 --------------------
    add_heading("三、质量控制与有效性说明", 1)
    qc_items = [
        "图像可读性检查：对导入图像进行读取验证。本次可读取图像数量为 " + str(valid_images) + " 份。",
        (f"尺度控制：本次采用实测标定比例 {calibration_ratio:.6f} px/μm。" if calibration_ratio else
         "尺度控制：本次未采用实测标定，粒径结果属于估算值，使用时应重点关注其不确定性。"),
        "算法结果复核：对高密度目标、边缘目标、遮挡目标和异常大粒径目标，应回到原始图像进行人工复核。",
        "模型适用性：模型只能识别其训练类别和相近视觉特征，超出训练范围的目标可能漏检或误检。",
        "结果解释：未检出不代表样品中不存在微塑料；检出结果也不等同于材质已经通过光谱确认。",
    ]
    for index, item in enumerate(qc_items, start=1):
        p = document.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.85)
        p.paragraph_format.first_line_indent = Cm(-0.45)
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_after = Pt(4)
        set_run_font(p.add_run(f"{index}. "), "FangSong_GB2312", Pt(12), bold=True)
        set_run_font(p.add_run(item), "FangSong_GB2312", Pt(12))

    # -------------------- 四、结论 --------------------
    add_heading("四、结论", 1)
    if total_particles:
        detection_rate = detected_sample_count / max(valid_images, 1) * 100
        top_items = []
        for class_name, count in class_counts.head(3).items():
            top_items.append(f"“{class_name}”{int(count)} 个（{count / total_particles * 100:.1f}%）")
        add_body(
            f"（一）本次共接收图像样本 {total_images} 份，其中可读取图像 {valid_images} 份。"
            f"在 {model_name or '当前配置模型'}、置信度阈值 {confidence_threshold:.2f}、IoU 阈值 {iou_threshold:.2f} "
            f"以及本次尺度标定条件下，共识别疑似微塑料目标 {total_particles} 个；"
            f"有检出样本 {detected_sample_count} 份，占有效图像的 {detection_rate:.1f}%。"
        )
        add_body(
            f"（二）类别构成方面，检出数量居前的类别为{'、'.join(top_items)}。"
            f"其中“{dominant_class}”为主要类别，占全部检出目标的 {dominant_pct:.1f}%，"
            "表明本批图像中的疑似目标类别构成具有一定集中性。"
        )
        skew_text = "总体分布相对集中"
        if abs(size_mean - size_median) > max(1.0, 0.15 * max(size_median, 1.0)):
            skew_text = "总体分布呈一定右偏特征" if size_mean > size_median else "总体分布呈一定左偏特征"
        add_body(
            f"（三）粒径统计方面，目标粒径范围为 {size_min:.1f}—{size_max:.1f} μm，"
            f"平均值为 {size_mean:.1f} μm，中位数为 {size_median:.1f} μm，"
            f"四分位范围为 {size_q1:.1f}—{size_q3:.1f} μm，{skew_text}。"
            + (f"按四分位距规则识别异常粒径目标 {outlier_count} 个。" if outlier_count else "未识别到明显异常粒径目标。")
        )
        confidence_sentence = (
            f"检出目标平均置信度为 {mean_confidence:.3f}。" if mean_confidence is not None
            else "部分检测记录未包含可用于汇总的置信度数据。"
        )
        add_body(
            f"（四）{confidence_sentence}本报告所述数量、类别和粒径结论，"
            "仅反映本次提交图像在当前模型、阈值、尺度标定及图像质量条件下的算法识别结果；"
            "目标的实际材质属性不在本次图像识别结论范围内。"
        )
    else:
        add_body(
            f"（一）本次共接收图像样本 {total_images} 份，其中可读取图像 {valid_images} 份。"
            f"在 {model_name or '当前配置模型'}、置信度阈值 {confidence_threshold:.2f}、"
            f"IoU 阈值 {iou_threshold:.2f} 及本次尺度标定条件下，未识别到疑似微塑料目标。"
        )
        add_body(
            "（二）本次未检出结论仅适用于本次提交图像及当前算法配置，"
            "其含义为图像中未出现达到当前模型识别条件和阈值要求的目标，"
            "不表示对应实物样品中绝对不存在微塑料。"
        )
        add_body(
            "（三）本报告未对目标材质进行光谱或化学确认，结论范围限于图像筛查结果。"
        )

    # -------------------- 附件：单样本结果 --------------------
    document.add_page_break()
    add_heading("附件一  单样本检测结果", 1)
    add_body(
        "本附件按样本逐页展示样本信息、分类统计和检测标注图。",
        first_indent=False,
    )
    if not image_records:
        add_body("无可供展示的样本图像。")

    for index, item in enumerate(image_records, start=1):
        sample_name = item["name"]
        sample_heading = add_heading(f"附件 1-{index}  {sample_name}", 2)
        if index > 1:
            sample_heading.paragraph_format.page_break_before = True
        sub_df = (
            df[df["Filename"] == sample_name]
            if total_particles else _pd.DataFrame(columns=df.columns)
        )

        sample_info_rows = [
            ["样本文件", sample_name],
            ["图像状态", "可读取" if item.get("readable") else "无法读取"],
            ["检出数量", f"{len(sub_df)} 个"],
        ]
        if len(sub_df):
            sample_counts = sub_df["Class"].value_counts()
            sample_info_rows.extend([
                ["主要类别", str(sample_counts.index[0])],
                ["平均粒径", f"{sub_df['Size(um)'].astype(float).mean():.1f} μm"],
                ["中位粒径", f"{sub_df['Size(um)'].astype(float).median():.1f} μm"],
            ])
        info_table = add_formal_table(
            None, ["项目", "结果"], sample_info_rows,
            widths=[Cm(4.2), Cm(10.8)], font_size=Pt(9.2),
        )
        if len(sub_df):
            class_rows = []
            for class_name, count in sub_df["Class"].value_counts().items():
                class_sizes = sub_df.loc[
                    sub_df["Class"] == class_name, "Size(um)"
                ].astype(float)
                class_rows.append([
                    class_name,
                    int(count),
                    f"{count / len(sub_df) * 100:.1f}%",
                    f"{class_sizes.mean():.1f}",
                    f"{class_sizes.min():.1f}—{class_sizes.max():.1f}",
                ])
            class_table = add_formal_table(
                f"表 A{index}  {sample_name} 分类统计",
                ["类别", "数量（个）", "占比", "平均粒径（μm）", "最小—最大（μm）"],
                class_rows,
                widths=[Cm(3.4), Cm(2.0), Cm(1.8), Cm(3.1), Cm(3.7)],
                font_size=Pt(8.5),
            )
        else:
            empty_table = add_formal_table(
                f"表 A{index}  {sample_name} 分类统计",
                ["检测结果", "说明"],
                [["未检出", "当前模型与阈值条件下未检出疑似目标"]],
                widths=[Cm(3.4), Cm(11.6)], font_size=Pt(9),
            )

        if item.get("readable"):
            try:
                image = _cv2.imread(item["path"])
                txt_path = _os.path.join(
                    temp_dir, _os.path.splitext(sample_name)[0] + ".txt"
                )
                annotated_image, _ = draw_boxes_on_image(
                    image, txt_path, class_names, calibration_ratio, morph_labels
                )
                max_width = 1800
                if annotated_image.shape[1] > max_width:
                    scale = max_width / annotated_image.shape[1]
                    annotated_image = _cv2.resize(
                        annotated_image,
                        (max_width, int(annotated_image.shape[0] * scale)),
                        interpolation=_cv2.INTER_AREA,
                    )
                success, buffer = _cv2.imencode(".png", annotated_image)
                if success:
                    # Smaller width keeps both tables and the image on one page.
                    add_figure(
                        BytesIO(buffer.tobytes()),
                        f"{sample_name} 检测标注图",
                        width=Cm(10.2),
                    )
            except Exception as exc:
                add_body(f"检测标注图生成失败：{exc}", first_indent=False,
                         color=RGBColor(0, 0, 0))

    document.save(report_path)
    __import__("sys").stderr.write(f"DOCX SAVED: {report_path}\n")
    return report_path

def _make_result_dir(root_save_path):
    """在保存根目录下创建带时间戳的结果文件夹。"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_dir = os.path.join(root_save_path, f"result_{timestamp}")
    counter = 2
    while os.path.exists(result_dir):
        result_dir = os.path.join(root_save_path, f"result_{timestamp}_{counter}")
        counter += 1
    os.makedirs(result_dir, exist_ok=True)
    return result_dir


def _save_particle_payload(out_dir, rows, image_count, image_format):
    """保存颗粒特征，供信息提取时用最新样品信息重建 Table S1。"""
    payload = {
        "image_count": image_count,
        "image_format": image_format,
        "rows": rows,
    }
    with open(os.path.join(out_dir, "particle_features.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)


class ExtractionThread(QThread):
    """信息提取：标注结果图 + Table S1 提取结果表 + 数量统计表。"""
    progress_signal = pyqtSignal(int, str)
    finished_signal = pyqtSignal(str)
    error_signal = pyqtSignal(str)

    def __init__(self, image_list, temp_dir, class_names, root_save_path,
                 calibration_ratio=None, morph_labels=False):
        super().__init__()
        self.image_list = image_list
        self.temp_dir = temp_dir
        self.class_names = class_names
        self.root_save_path = root_save_path
        self.calibration_ratio = calibration_ratio
        self.morph_labels = morph_labels

    def run(self):
        try:
            result_dir = _make_result_dir(self.root_save_path)
            annotated_dir = os.path.join(result_dir, "标注结果图")
            os.makedirs(annotated_dir, exist_ok=True)

            self.progress_signal.emit(20, "保存标注结果图...")
            _save_annotated_result_images(
                self.image_list, self.temp_dir, self.class_names,
                self.calibration_ratio, annotated_dir, self.morph_labels
            )

            self.progress_signal.emit(55, "生成 Table S1 提取结果表...")
            payload_path = os.path.join(self.temp_dir, "particle_features.json")
            if os.path.exists(payload_path):
                try:
                    with open(payload_path, "r", encoding="utf-8") as f:
                        payload = json.load(f)
                    build_physico_excel(
                        payload["rows"], result_dir,
                        payload.get("image_count", 0),
                        payload.get("image_format", "")
                    )
                except Exception:
                    traceback.print_exc()
            else:
                excel_src = os.path.join(self.temp_dir, TABLE_FILE)
                if os.path.exists(excel_src):
                    try:
                        shutil.copy2(excel_src, os.path.join(result_dir, TABLE_FILE))
                    except Exception:
                        traceback.print_exc()

            self.progress_signal.emit(75, "生成数量统计表...")
            build_stats_excel(
                self.image_list, self.temp_dir, self.class_names,
                os.path.join(result_dir, "统计表格.xlsx")
            )

            self.progress_signal.emit(100, "信息提取完成！")
            self.finished_signal.emit(result_dir)
        except Exception as e:
            traceback.print_exc()
            self.error_signal.emit(str(e))


class ReportThread(QThread):
    """报告自动生成：基于检测结果生成 Word 分析报告。"""
    progress_signal = pyqtSignal(int, str)
    finished_signal = pyqtSignal(str)
    error_signal = pyqtSignal(str)

    def __init__(self, image_list, temp_dir, class_names, root_save_path,
                 calibration_ratio=None, model_name="未注明",
                 confidence_threshold=0.35, iou_threshold=0.60,
                 morph_labels=False):
        super().__init__()
        self.image_list = image_list
        self.temp_dir = temp_dir
        self.class_names = class_names
        self.root_save_path = root_save_path
        self.calibration_ratio = calibration_ratio
        self.model_name = model_name
        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        self.morph_labels = morph_labels

    def run(self):
        import matplotlib
        matplotlib.use("Agg")
        try:
            result_dir = _make_result_dir(self.root_save_path)
            self.progress_signal.emit(30, "生成检测分析报告...")
            _generate_docx_report(
                self.image_list, self.temp_dir, self.class_names, self.calibration_ratio,
                result_dir, self.model_name,
                self.confidence_threshold, self.iou_threshold, self.morph_labels
            )
            self.progress_signal.emit(100, "报告生成完成！")
            self.finished_signal.emit(result_dir)
        except Exception as e:
            traceback.print_exc()
            self.error_signal.emit(str(e))
# ---------------------- 6. 主程序 ----------------------

# ---------------------- 5. 自定义组件 ----------------------
class ElidedLabel(QLabel):
    """固定单行高度，在空间不足时使用省略号，并通过工具提示保留完整内容。"""

    def __init__(self, text="", parent=None):
        super().__init__(parent)
        self._full_text = ""
        self.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.setWordWrap(False)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setText(text)

    def setText(self, text):
        self._full_text = str(text or "")
        self.setToolTip(self._full_text)
        self.refresh_elide()

    def fullText(self):
        return self._full_text

    def refresh_elide(self):
        available = max(self.width() - 4, 1)
        metrics = QFontMetrics(self.font())
        QLabel.setText(self, metrics.elidedText(self._full_text, Qt.ElideRight, available))

    def resizeEvent(self, event):
        self.refresh_elide()
        super().resizeEvent(event)


class ResizableImageLabel(QLabel):
    """浅色样本画布，并为未载入状态提供一致的欢迎界面。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self._pixmap = None
        self.empty_title = "尚未载入样本"
        self.empty_subtitle = "完成标定后，可导入图片或使用相机采集。"
        self.setMinimumSize(320, 220)

    def set_empty_state(self, title, subtitle):
        self._pixmap = None
        self.empty_title = title
        self.empty_subtitle = subtitle
        self.update()

    def set_original_pixmap(self, pixmap):
        self._pixmap = pixmap if pixmap and not pixmap.isNull() else None
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#F1F2F4"))

        visual_scale = max(0.76, min(1.34, min(self.width() / 900.0, self.height() / 600.0)))
        ui = lambda value: max(1, int(round(value * visual_scale)))

        if self._pixmap is not None:
            margin = ui(18)
            target = self.rect().adjusted(margin, margin, -margin, -margin)
            scaled = self._pixmap.scaled(target.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            x = target.x() + (target.width() - scaled.width()) // 2
            y = target.y() + (target.height() - scaled.height()) // 2
            painter.drawPixmap(x, y, scaled)
            painter.end()
            return

        cx = self.width() // 2
        cy = self.height() // 2 - ui(24)
        painter.setPen(QPen(QColor("#B8B8BE"), ui(2)))
        painter.setBrush(QBrush(QColor("#FAFAFB")))
        painter.drawRoundedRect(cx - ui(38), cy - ui(34), ui(76), ui(62), ui(10), ui(10))
        painter.drawLine(cx - ui(24), cy + ui(12), cx - ui(7), cy - ui(6))
        painter.drawLine(cx - ui(7), cy - ui(6), cx + ui(7), cy + ui(5))
        painter.drawLine(cx + ui(7), cy + ui(5), cx + ui(24), cy - ui(13))
        painter.setBrush(QBrush(QColor("#D6D6DB")))
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(cx + ui(13), cy - ui(21), ui(8), ui(8))

        side_margin = max(ui(40), 24)
        painter.setPen(QColor("#2C2C2E"))

        # 使用像素字号并根据字体真实高度计算绘制区域，避免高 DPI 环境下
        # “尚未载入样本”被固定高度矩形上下裁切。
        title_font = QFont("PingFang SC")
        title_font.setPixelSize(max(16, ui(18)))
        title_font.setBold(True)
        painter.setFont(title_font)
        title_metrics = QFontMetrics(title_font)
        title_height = title_metrics.height() + ui(10)
        title_rect = QRect(
            side_margin,
            cy + ui(44),
            self.width() - side_margin * 2,
            title_height,
        )
        painter.drawText(
            title_rect,
            Qt.AlignHCenter | Qt.AlignVCenter,
            self.empty_title,
        )

        painter.setPen(QColor("#85858B"))
        subtitle_font = QFont("PingFang SC")
        subtitle_font.setPixelSize(max(12, ui(13)))
        subtitle_font.setBold(False)
        painter.setFont(subtitle_font)
        subtitle_metrics = QFontMetrics(subtitle_font)
        subtitle_height = max(ui(54), subtitle_metrics.height() * 2 + ui(10))
        subtitle_rect = QRect(
            side_margin,
            title_rect.bottom() + ui(6),
            self.width() - side_margin * 2,
            subtitle_height,
        )
        painter.drawText(
            subtitle_rect,
            Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap,
            self.empty_subtitle,
        )
        painter.end()

    def resizeEvent(self, event):
        self.update()
        super().resizeEvent(event)


class MicroplasticApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("微塑料智能检测与分析系统")
        self.resize(1720, 1080)
        self.setMinimumSize(1024, 680)
        self.setStyleSheet(STYLESHEET)

        self.image_list = []
        self.current_index = 0
        self.temp_dir = None
        self.class_names = {}
        self.captured_images = []
        self.is_detected = False
        self.analysis_ready = False
        self.has_excel_table = False
        self.calibration_ratio = None
        self.current_model = ""
        self.run_model_name = ""   # 最近一次实际执行的检测/分割方式（用于报告等下游）
        self.detection_params = {
            "conf": 0.35,       # 置信度阈值
            "iou": 0.60,        # IoU 阈值
            "seg_method": 0,    # 像素分割方法（对应 TRADITIONAL_METHODS 索引）
            "min_area": 50,     # 像素分割最小面积
            "seg_opts": {k: dict(v) for k, v in TRADITIONAL_METHOD_OPTS.items()},
        }

        self.init_temp_dir()
        self.init_ui()

    def init_temp_dir(self):
        self.temp_dir = tempfile.mkdtemp(prefix="yolo_temp_")

    def closeEvent(self, event):
        if os.path.exists(self.temp_dir):
            try:
                shutil.rmtree(self.temp_dir, ignore_errors=True)
            except:
                pass
        event.accept()

    def init_ui(self):
        self.main_container = QWidget()
        self.setCentralWidget(self.main_container)
        root = QVBoxLayout(self.main_container)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        title_bar = QFrame()
        title_bar.setObjectName("TitleBar")
        self.title_bar = title_bar
        title_layout = QHBoxLayout(title_bar)
        self.title_layout = title_layout
        title_layout.setContentsMargins(24, 10, 24, 10)
        title_layout.setSpacing(14)
        self.btn_params = QPushButton("参数设置")
        self.btn_params.setObjectName("ToolbarBtn")
        self.btn_params.setToolTip("设置智能识别与像素分割参数（置信度、IoU、分割方法、最小面积）")
        self.btn_params.clicked.connect(self.open_param_settings)
        title_layout.addWidget(self.btn_params)
        title_layout.addStretch(1)
        root.addWidget(title_bar)

        progress_row = QHBoxLayout()
        progress_row.setContentsMargins(16, 6, 16, 6)
        progress_row.setSpacing(10)
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setAlignment(Qt.AlignCenter)
        self.progress_bar.setFixedHeight(18)
        self.progress_bar.setVisible(False)
        self.lbl_progress = QLabel("准备中…")
        self.lbl_progress.setObjectName("SecondaryText")
        self.lbl_progress.setVisible(False)
        progress_row.addWidget(self.progress_bar, 1)
        progress_row.addWidget(self.lbl_progress)
        root.addLayout(progress_row)

        body = QWidget()
        body_layout = QHBoxLayout(body)
        self.body_layout = body_layout
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(0)

        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        self.sidebar = sidebar
        side_layout = QVBoxLayout(sidebar)
        self.side_layout = side_layout
        side_layout.setContentsMargins(16, 18, 16, 18)
        side_layout.setSpacing(16)
        workflow_title = QLabel("检测流程")
        workflow_title.setObjectName("PageTitle")
        self.workflow_title = workflow_title
        workflow_sub = QLabel("按顺序完成六个阶段")
        workflow_sub.setObjectName("SecondaryText")
        self.workflow_subtitle = workflow_sub
        side_layout.addWidget(workflow_title)
        side_layout.addWidget(workflow_sub)
        side_layout.addSpacing(4)
        self.step_cards = []
        self.step_subtitles = []

        self.card_calibration = QFrame()
        self.card_calibration.setObjectName("ActiveStepCard")
        c1 = QVBoxLayout(self.card_calibration)
        self.card_layouts = [c1]
        c1.setContentsMargins(16, 14, 16, 15)
        c1.setSpacing(7)
        idx1 = QLabel("01  标定")
        idx1.setObjectName("StepIndex")
        self.step1_status = QLabel("未完成")
        self.step1_status.setObjectName("StepStatus")
        self.btn_calibrate = QPushButton("开始标定")
        self.btn_calibrate.setObjectName("PrimaryBtn")
        self.btn_calibrate.clicked.connect(self.open_calibration)
        c1.addWidget(idx1); c1.addWidget(self.step1_status); c1.addWidget(self.btn_calibrate)
        side_layout.addWidget(self.card_calibration)
        self.step_cards.append(self.card_calibration)

        self.card_input = QFrame()
        self.card_input.setObjectName("StepCard")
        c2 = QVBoxLayout(self.card_input)
        self.card_layouts.append(c2)
        c2.setContentsMargins(16, 14, 16, 15)
        c2.setSpacing(7)
        idx2 = QLabel("02  数据输入")
        idx2.setObjectName("StepIndex")
        self.step2_status = QLabel("等待标定")
        self.step2_status.setObjectName("StepStatus")
        input_row = QHBoxLayout()
        input_row.setSpacing(4)
        self.btn_capture = QPushButton("拍摄")
        self.btn_capture.setObjectName("InputBtn")
        self.btn_capture.setToolTip("打开相机拍摄样品照片")
        self.btn_capture.clicked.connect(self.open_camera_capture)
        arrow1 = QLabel("→")
        arrow1.setObjectName("SecondaryText")
        arrow1.setAlignment(Qt.AlignCenter)
        self.btn_save_photos = QPushButton("图片保存")
        self.btn_save_photos.setObjectName("InputBtn")
        self.btn_save_photos.setToolTip("将拍摄的照片保存到指定文件夹")
        self.btn_save_photos.clicked.connect(self.save_captured_photos)
        arrow2 = QLabel("→")
        arrow2.setObjectName("SecondaryText")
        arrow2.setAlignment(Qt.AlignCenter)
        self.btn_import = QPushButton("导入图片")
        self.btn_import.setObjectName("InputBtn")
        self.select_menu = QMenu(self)
        self.action_select_file = self.select_menu.addAction("选择图片…")
        self.action_select_file.triggered.connect(self.select_file)
        self.action_select_folder = self.select_menu.addAction("选择文件夹…")
        self.action_select_folder.triggered.connect(self.select_folder)
        self.btn_import.setMenu(self.select_menu)
        self.btn_capture.setEnabled(False)
        self.btn_save_photos.setEnabled(False)
        self.btn_import.setEnabled(False)
        input_row.addWidget(self.btn_capture, 1)
        input_row.addWidget(arrow1)
        input_row.addWidget(self.btn_save_photos, 1)
        input_row.addWidget(arrow2)
        input_row.addWidget(self.btn_import, 1)
        c2.addWidget(idx2); c2.addWidget(self.step2_status); c2.addLayout(input_row)
        side_layout.addWidget(self.card_input)
        self.step_cards.append(self.card_input)

        self.card_detection = QFrame()
        self.card_detection.setObjectName("StepCard")
        c3 = QVBoxLayout(self.card_detection)
        self.card_layouts.append(c3)
        c3.setContentsMargins(16, 14, 16, 15)
        c3.setSpacing(8)
        idx3 = QLabel("03  检测")
        idx3.setObjectName("StepIndex")
        self.step3_status = QLabel("等待样本")
        self.step3_status.setObjectName("StepStatus")

        # 智能识别与像素分割：左右并排的两个同级面板
        mode_row = QHBoxLayout()
        mode_row.setSpacing(10)

        ai_panel = QFrame()
        ai_panel.setObjectName("ModePanel")
        ai_lay = QVBoxLayout(ai_panel)
        ai_lay.setContentsMargins(10, 10, 10, 10)
        ai_lay.setSpacing(8)
        ai_title = QLabel("智能识别")
        ai_title.setObjectName("ModeTitle")
        self.radio_fluo = QRadioButton("荧光")
        self.radio_fluo.setChecked(True)
        self.radio_vis = QRadioButton("可见光")
        for rb in (self.radio_fluo, self.radio_vis):
            rb.toggled.connect(self.on_mode_changed)
        self.btn_detect_ai = QPushButton("开始智能识别")
        self.btn_detect_ai.setObjectName("PrimaryBtn")
        self.btn_detect_ai.clicked.connect(self.start_detection_ai)
        self.btn_detect_ai.setEnabled(False)
        ai_lay.addWidget(ai_title)
        ai_lay.addWidget(self.radio_fluo)
        ai_lay.addWidget(self.radio_vis)
        ai_lay.addWidget(self.btn_detect_ai)
        mode_row.addWidget(ai_panel, 1)

        seg_panel = QFrame()
        seg_panel.setObjectName("ModePanel")
        seg_lay = QVBoxLayout(seg_panel)
        seg_lay.setContentsMargins(10, 10, 10, 10)
        seg_lay.setSpacing(8)
        seg_title = QLabel("像素分割")
        seg_title.setObjectName("ModeTitle")
        self.btn_detect_seg = QPushButton("开始像素分割")
        self.btn_detect_seg.setObjectName("SecondaryBtn")
        self.btn_detect_seg.clicked.connect(self.start_detection_seg)
        self.btn_detect_seg.setEnabled(False)
        seg_lay.addWidget(seg_title)
        seg_lay.addWidget(self.btn_detect_seg)
        mode_row.addWidget(seg_panel, 1)

        c3.addWidget(idx3)
        c3.addWidget(self.step3_status)
        c3.addLayout(mode_row)
        side_layout.addWidget(self.card_detection)
        self.step_cards.append(self.card_detection)

        self.card_results = QFrame()
        self.card_results.setObjectName("StepCard")
        c4 = QVBoxLayout(self.card_results)
        self.card_layouts.append(c4)
        c4.setContentsMargins(16, 14, 16, 15)
        c4.setSpacing(8)
        idx4 = QLabel("04  信息提取")
        idx4.setObjectName("StepIndex")
        self.step4_status = QLabel("等待检测")
        self.step4_status.setObjectName("StepStatus")
        self.btn_extract = QPushButton("信息提取")
        self.btn_extract.setObjectName("SecondaryBtn")
        self.btn_extract.clicked.connect(self.extract_results)
        self.btn_extract.setEnabled(False)
        self.btn_analyze = QPushButton("查看结果分析")
        self.btn_analyze.setObjectName("AnalysisBtn")
        self.btn_analyze.clicked.connect(self.toggle_analysis)
        self.btn_analyze.setEnabled(False)
        c4.addWidget(idx4)
        c4.addWidget(self.step4_status); c4.addWidget(self.btn_extract); c4.addWidget(self.btn_analyze)
        side_layout.addWidget(self.card_results)
        self.step_cards.append(self.card_results)

        self.card_report = QFrame()
        self.card_report.setObjectName("StepCard")
        c5 = QVBoxLayout(self.card_report)
        self.card_layouts.append(c5)
        c5.setContentsMargins(16, 14, 16, 15)
        c5.setSpacing(8)
        idx5 = QLabel("05  报告自动生成")
        idx5.setObjectName("StepIndex")
        self.step5_status = QLabel("等待检测")
        self.step5_status.setObjectName("StepStatus")
        self.btn_generate_report = QPushButton("生成报告")
        self.btn_generate_report.setObjectName("SecondaryBtn")
        self.btn_generate_report.clicked.connect(self.generate_report)
        self.btn_generate_report.setEnabled(False)
        c5.addWidget(idx5)
        c5.addWidget(self.step5_status); c5.addWidget(self.btn_generate_report)
        side_layout.addWidget(self.card_report)
        self.step_cards.append(self.card_report)

        # 06 信息编码：预留模块（后续开发），当前不提供填写表单
        self.card_info_code = QFrame()
        self.card_info_code.setObjectName("StepCard")
        c6 = QVBoxLayout(self.card_info_code)
        self.card_layouts.append(c6)
        c6.setContentsMargins(16, 14, 16, 15)
        c6.setSpacing(7)
        idx6 = QLabel("06  信息编码")
        idx6.setObjectName("StepIndex")
        self.step6_status = QLabel("预留模块")
        self.step6_status.setObjectName("StepStatus")
        c6.addWidget(idx6); c6.addWidget(self.step6_status)
        side_layout.addWidget(self.card_info_code)
        self.step_cards.append(self.card_info_code)
        side_layout.addStretch(1)
        self.sidebar_scroll = QScrollArea()
        self.sidebar_scroll.setObjectName("SidebarScroll")
        self.sidebar_scroll.setWidgetResizable(True)
        self.sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.sidebar_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.sidebar_scroll.setFrameShape(QFrame.NoFrame)
        self.sidebar_scroll.setWidget(sidebar)
        body_layout.addWidget(self.sidebar_scroll)

        center = QWidget()
        self.center_widget = center
        center_layout = QVBoxLayout(center)
        self.center_layout = center_layout
        center_layout.setContentsMargins(20, 18, 20, 16)
        center_layout.setSpacing(12)
        head = QHBoxLayout()
        view_box = QVBoxLayout()
        view_box.setSpacing(2)
        view_title = QLabel("样本复核区")
        view_title.setObjectName("PageTitle")
        view_sub = QLabel("逐张查看原图与检测标注")
        view_sub.setObjectName("SecondaryText")
        self.view_subtitle = view_sub
        view_box.addWidget(view_title)
        view_box.addWidget(view_sub)
        head.addLayout(view_box)
        head.addStretch(1)
        self.lbl_file_info = QLabel("尚未载入样本")
        self.lbl_file_info.setObjectName("FileInfo")
        self.lbl_file_info.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.lbl_file_info.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        head.addWidget(self.lbl_file_info)
        center_layout.addLayout(head)

        canvas_card = QFrame()
        canvas_card.setObjectName("CanvasCard")
        canvas_layout = QVBoxLayout(canvas_card)
        canvas_layout.setContentsMargins(0, 0, 0, 0)
        canvas_layout.setSpacing(0)
        self.image_label = ResizableImageLabel()
        canvas_layout.addWidget(self.image_label, 1)
        footer = QFrame()
        footer.setObjectName("ViewerFooter")
        self.viewer_footer = footer
        footer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        footer.setFixedHeight(58)
        footer_layout = QHBoxLayout(footer)
        self.footer_layout = footer_layout
        footer_layout.setContentsMargins(16, 10, 16, 10)
        footer_layout.setSpacing(10)
        self.stats_title = QLabel("当前结果")
        self.stats_title.setObjectName("StatsTitle")
        self.stats_title.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.stats_title.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.stats_title.setMinimumWidth(58)
        self.stats_title.setMaximumWidth(72)
        self.lbl_stats = ElidedLabel("请先完成尺度标定")
        self.lbl_stats.setObjectName("StatsText")
        self.lbl_stats.setMinimumWidth(120)
        self.lbl_stats.setFixedHeight(38)
        self.btn_prev = QPushButton("‹")
        self.btn_prev.setObjectName("NavBtn")
        self.btn_prev.setMinimumSize(30, 30)
        self.btn_prev.setMaximumSize(46, 46)
        self.btn_prev.clicked.connect(self.show_prev_image)
        self.btn_prev.setEnabled(False)
        self.btn_next = QPushButton("›")
        self.btn_next.setObjectName("NavBtn")
        self.btn_next.setMinimumSize(30, 30)
        self.btn_next.setMaximumSize(46, 46)
        self.btn_next.clicked.connect(self.show_next_image)
        self.btn_next.setEnabled(False)
        footer_layout.addWidget(self.stats_title)
        footer_layout.addWidget(self.lbl_stats, 1)
        footer_layout.addWidget(self.btn_prev)
        footer_layout.addWidget(self.btn_next)
        canvas_layout.addWidget(footer)
        center_layout.addWidget(canvas_card, 1)
        body_layout.addWidget(center, 1)

        # 任务信息：横向放在中间区域顶部（不再占用右侧空间）
        top_info = QFrame()
        top_info.setObjectName("InfoCard")
        top_info.setMinimumHeight(56)
        self.top_info_layout = QHBoxLayout(top_info)
        top_info_layout = self.top_info_layout
        top_info_layout.setContentsMargins(16, 10, 16, 10)
        top_info_layout.setSpacing(14)
        info_title = QLabel("任务信息")
        info_title.setObjectName("PageTitle")
        top_info_layout.addWidget(info_title)
        self.info_cards = []

        def _make_metric_card(caption, value):
            card = QFrame()
            card.setObjectName("InfoCard")
            card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            lay = QVBoxLayout(card)
            lay.setContentsMargins(12, 8, 12, 8)
            lay.setSpacing(2)
            n = QLabel(caption)
            n.setObjectName("MetricName")
            v = QLabel(value)
            v.setObjectName("MetricValue")
            v.setWordWrap(True)
            lay.addWidget(n)
            lay.addWidget(v)
            top_info_layout.addWidget(card, 1)
            self.info_cards.append(card)
            return v

        self.metric_calibration = _make_metric_card("标定状态", "未标定")
        self.metric_samples = _make_metric_card("样本数量", "0 张")
        self.metric_model = _make_metric_card("当前模型", self.current_model)
        guidance_card = QFrame()
        guidance_card.setObjectName("InfoCard")
        guidance_card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        guide_layout = QVBoxLayout(guidance_card)
        guide_layout.setContentsMargins(12, 8, 12, 8)
        guide_layout.setSpacing(2)
        guide_name = QLabel("下一步")
        guide_name.setObjectName("MetricName")
        self.lbl_guidance = QLabel("先完成尺度标定，再输入同一倍率下的样本。")
        self.lbl_guidance.setObjectName("StatsText")
        self.lbl_guidance.setWordWrap(True)
        guide_layout.addWidget(guide_name)
        guide_layout.addWidget(self.lbl_guidance)
        top_info_layout.addWidget(guidance_card, 2)
        self.info_cards.append(guidance_card)
        center_layout.insertWidget(0, top_info)
        root.addWidget(body, 1)

        self.analysis_panel = AnalysisDashboard(self.main_container)
        self.analysis_panel.hide()
        self.analysis_panel.btn_back.clicked.connect(self.toggle_analysis)
        effect = QGraphicsOpacityEffect(self.analysis_panel)
        effect.setOpacity(1.0)
        self.analysis_panel.setGraphicsEffect(effect)
        self.set_workflow_step(1, "先完成尺度标定，再输入同一倍率下的样本。")
        self._responsive_key = None
        QTimer.singleShot(0, self.apply_responsive_layout)

    def _refresh_style(self, widget):
        widget.style().unpolish(widget)
        widget.style().polish(widget)
        widget.update()

    def set_workflow_step(self, step, guidance=None):
        for index, card in enumerate(self.step_cards, start=1):
            if index < step:
                card.setObjectName("CompletedStepCard")
            elif index == step:
                card.setObjectName("ActiveStepCard")
            else:
                card.setObjectName("StepCard")
            self._refresh_style(card)

        # 每个阶段只保留一个主按钮，避免多个蓝色按钮同时争夺注意力。
        self.btn_calibrate.setObjectName("PrimaryBtn" if step == 1 else "SecondaryBtn")
        self.btn_detect_ai.setObjectName("PrimaryBtn" if step == 3 else "SecondaryBtn")
        self.btn_detect_seg.setObjectName("PrimaryBtn" if step == 3 else "SecondaryBtn")
        self.btn_extract.setObjectName("PrimaryBtn" if step == 4 else "SecondaryBtn")
        self.btn_generate_report.setObjectName("PrimaryBtn" if step == 5 else "SecondaryBtn")
        self._refresh_style(self.btn_calibrate)
        self._refresh_style(self.btn_detect_ai)
        self._refresh_style(self.btn_detect_seg)
        self._refresh_style(self.btn_extract)
        self._refresh_style(self.btn_generate_report)
        if guidance:
            self.lbl_guidance.setText(guidance)

    # ---------------------- 逻辑 ----------------------
    @staticmethod
    def _clamp(value, minimum, maximum):
        return max(minimum, min(maximum, value))

    def _responsive_stylesheet(self, scale, compact=False):
        """根据窗口尺寸生成覆盖样式，基础视觉保持不变。"""
        px = lambda value: max(1, int(round(value * scale)))
        small = compact
        return STYLESHEET + f"""
        QMainWindow, QWidget {{ font-size:{px(15)}px; }}
        QLabel#BrandTitle {{ font-size:{px(21)}px; }}
        QLabel#BrandSub {{ font-size:{px(13)}px; }}
        QLabel#PageTitle {{ font-size:{px(20)}px; }}
        QLabel#SectionTitle {{ font-size:{px(17)}px; }}
        QLabel#StepIndex {{ font-size:{px(13)}px; }}
        QLabel#StepTitle {{ font-size:{px(17)}px; }}
        QLabel#StepSub, QLabel#SecondaryText, QLabel#FileInfo {{ font-size:{px(13)}px; }}
        QLabel#StepStatus, QLabel#MetricName, QLabel#StatsTitle {{ font-size:{px(13)}px; }}
        QLabel#MetricValue {{ font-size:{px(18)}px; }}
        QLabel#StatsText {{ font-size:{px(15)}px; }}
        QLabel#StatusBadge {{ border-radius:{px(12)}px; padding:{px(5)}px {px(12)}px; font-size:{px(13)}px; }}
        QFrame#StepCard, QFrame#InfoCard, QFrame#CanvasCard, QFrame#AnalysisMetricCard,
        QFrame#ActiveStepCard, QFrame#CompletedStepCard {{ border-radius:{px(12)}px; }}
        QPushButton#PrimaryBtn, QPushButton#AnalysisBtn {{
            min-height:{px(44)}px; padding:0 {px(20)}px; border-radius:{px(9)}px; font-size:{px(15)}px;
        }}
        QPushButton#SecondaryBtn, QPushButton#ToolbarBtn, QPushButton#MainBtn,
        QPushButton#SubBtn, QPushButton#InputBtn {{
            min-height:{px(42)}px; padding:0 {px(16)}px; border-radius:{px(9)}px; font-size:{px(15)}px;
        }}
        QPushButton#NavBtn {{ border-radius:{px(18)}px; font-size:{px(23)}px; }}
        QComboBox, QDoubleSpinBox, QSpinBox {{
            min-height:{px(40)}px; padding:0 {px(11)}px; border-radius:{px(9)}px; font-size:{px(15)}px;
        }}
        QScrollArea#SidebarScroll {{ background:#EFEFF2; border:none; }}
        QScrollArea#SidebarScroll > QWidget > QWidget {{ background:#EFEFF2; }}
        QScrollBar:vertical {{ width:{px(8)}px; background:transparent; margin:{px(4)}px 0; }}
        QScrollBar::handle:vertical {{ background:#C7C7CC; border-radius:{px(4)}px; min-height:{px(28)}px; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height:0; }}
        """

    def apply_responsive_layout(self):
        if not hasattr(self, "analysis_panel"):
            return
        w = max(self.width(), 1)
        h = max(self.height(), 1)
        ratio = min(w / 1720.0, h / 1080.0)
        scale = self._clamp(ratio, 0.78, 1.16)
        # 以 0.04 为步长刷新，避免拖动窗口时持续重建样式表。
        scale_bucket = round(scale / 0.04) * 0.04
        mode = "large" if w >= 1560 else ("medium" if w >= 1250 else ("compact" if w >= 1080 else "small"))
        key = (mode, scale_bucket, h < 760)
        if key != getattr(self, "_responsive_key", None):
            self._responsive_key = key
            self.setStyleSheet(self._responsive_stylesheet(scale_bucket, mode in ("compact", "small")))

        px = lambda value: max(1, int(round(value * scale)))
        title_h = self._clamp(px(52), 44, 60)
        self.title_bar.setFixedHeight(title_h)
        self.title_layout.setContentsMargins(px(24), px(10), px(24), px(10))
        self.title_layout.setSpacing(px(14))

        if mode == "large":
            sidebar_w = self._clamp(int(w * 0.22), 360, 420)
            show_secondary = True
        elif mode == "medium":
            sidebar_w = self._clamp(int(w * 0.24), 320, 370)
            show_secondary = True
        elif mode == "compact":
            sidebar_w = self._clamp(int(w * 0.25), 290, 330)
            show_secondary = h >= 760
        else:
            sidebar_w = self._clamp(int(w * 0.28), 265, 300)
            show_secondary = False

        self.sidebar_scroll.setFixedWidth(sidebar_w)
        self.sidebar.setMinimumWidth(0)

        self.workflow_subtitle.setVisible(show_secondary)
        self.view_subtitle.setVisible(show_secondary)
        for label in self.step_subtitles:
            label.setVisible(show_secondary)

        side_margin = self._clamp(px(16), 10, 20)
        side_vmargin = self._clamp(px(18), 10, 22)
        side_spacing = self._clamp(px(16), 10, 18)
        self.side_layout.setContentsMargins(side_margin, side_vmargin, side_margin, side_vmargin)
        self.side_layout.setSpacing(side_spacing)

        card_h_margin = self._clamp(px(16), 10, 18)
        card_v_margin = self._clamp(px(14), 8, 16)
        card_spacing = self._clamp(px(8), 5, 10)
        for layout in self.card_layouts:
            layout.setContentsMargins(card_h_margin, card_v_margin, card_h_margin, card_v_margin)
            layout.setSpacing(card_spacing)

        center_h = self._clamp(px(20), 10, 24)
        center_top = self._clamp(px(18), 10, 22)
        center_bottom = self._clamp(px(16), 9, 20)
        self.center_layout.setContentsMargins(center_h, center_top, center_h, center_bottom)
        self.center_layout.setSpacing(self._clamp(px(12), 7, 15))
        footer_h = self._clamp(px(58), 52, 70)
        self.viewer_footer.setFixedHeight(footer_h)
        footer_vmargin = self._clamp(px(8), 6, 10)
        self.footer_layout.setContentsMargins(px(16), footer_vmargin, px(16), footer_vmargin)
        self.footer_layout.setSpacing(px(10))
        self.stats_title.setMinimumWidth(self._clamp(px(58), 52, 72))
        self.stats_title.setMaximumWidth(self._clamp(px(72), 64, 88))
        self.lbl_stats.setFixedHeight(max(24, footer_h - 2 * footer_vmargin))
        self.lbl_stats.refresh_elide()
        nav_size = self._clamp(px(36), 30, 44)
        self.btn_prev.setFixedSize(nav_size, nav_size)
        self.btn_next.setFixedSize(nav_size, nav_size)

        # 顶部任务信息条
        ti_margin = self._clamp(px(16), 10, 20)
        self.top_info_layout.setContentsMargins(ti_margin, px(10), ti_margin, px(10))
        self.top_info_layout.setSpacing(self._clamp(px(14), 8, 16))

        # 小窗口降低画布最小尺寸，避免左右栏把中心区域挤出窗口。
        min_canvas_w = 300 if mode == "small" else (360 if mode == "compact" else 440)
        min_canvas_h = 210 if h < 760 else 280
        self.image_label.setMinimumSize(min_canvas_w, min_canvas_h)

        if hasattr(self.analysis_panel, "apply_responsive_layout"):
            self.analysis_panel.apply_responsive_layout(self._analysis_panel_width(w), h, scale)

        if self.analysis_panel.isVisible():
            target_w = self._analysis_panel_width(w)
            self.analysis_panel.setGeometry(w - target_w, 0, target_w, self.main_container.height())

    def _analysis_panel_width(self, width):
        if width < 1120:
            return width
        if width < 1450:
            return int(width * 0.82)
        return int(width * 0.72)

    def resizeEvent(self, event):
        self.apply_responsive_layout()
        super().resizeEvent(event)

    def toggle_analysis(self):
        """切换分析面板动画（数据已在后台加载完毕）"""
        try:
            w = self.main_container.width()
            h = self.main_container.height()
            target_w = self._analysis_panel_width(w)
            ratio = min(max(w, 1) / 1720.0, max(h, 1) / 1080.0)
            panel_scale = self._clamp(ratio, 0.78, 1.16)
            self.analysis_panel.apply_responsive_layout(target_w, h, panel_scale)

            self.anim = QPropertyAnimation(self.analysis_panel, b"geometry")
            self.anim.setDuration(400)
            self.anim.setEasingCurve(QEasingCurve.OutCubic)

            if self.analysis_panel.isVisible():
                start_rect = self.analysis_panel.geometry()
                end_rect = QRect(w, 0, target_w, h)
                self.anim.setStartValue(start_rect)
                self.anim.setEndValue(end_rect)
                self.anim.finished.connect(self.analysis_panel.hide)
                self.anim.start()
            else:
                self.analysis_panel.show()
                self.analysis_panel.raise_()
                start_rect = QRect(w, 0, target_w, h)
                end_rect = QRect(w - target_w, 0, target_w, h)
                self.anim.setStartValue(start_rect)
                self.anim.setEndValue(end_rect)
                self.anim.start()
        except Exception as e:
            traceback.print_exc()
            QMessageBox.critical(self, "系统错误", f"无法打开分析面板: {str(e)}")

    def select_file(self):
        if not self.calibration_ratio:
            QMessageBox.information(self, "请先标定", "请先完成尺度标定，再导入样本。")
            return
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "选择图片文件",
            "",
            "图片文件 (*.jpg *.jpeg *.png *.bmp)"
        )
        if files:
            self.image_list = files
            self._process_loaded_data()

    def select_folder(self):
        if not self.calibration_ratio:
            QMessageBox.information(self, "请先标定", "请先完成尺度标定，再导入样本。")
            return
        folder = QFileDialog.getExistingDirectory(self, "选择图片所在文件夹")
        if folder:
            self.image_list = []
            valid_exts = ('.jpg', '.jpeg', '.png', '.bmp')
            for f in os.listdir(folder):
                if f.lower().endswith(valid_exts):
                    self.image_list.append(os.path.join(folder, f))

            self.image_list.sort()
            if self.image_list:
                self._process_loaded_data()
            else:
                QMessageBox.warning(self, "警告", "文件夹无有效图片！")


    def _process_loaded_data(self):
        if not self.image_list:
            return
        self.current_index = 0
        self.is_detected = False
        self.analysis_ready = False
        self.btn_analyze.setText("查看结果分析")
        self.step2_status.setText(f"已载入 {len(self.image_list)} 张")
        self.step3_status.setText("可开始检测")
        self.step4_status.setText("等待检测")
        self.step5_status.setText("等待检测")
        self.set_workflow_step(3, "确认检测模型后开始运行。检测完成后请逐张复核标注结果。")
        self.set_ui_busy(False)
        self.check_nav_buttons()
        self.show_image_raw(self.image_list[0])
        self.update_file_info()

    def check_nav_buttons(self):
        has_imgs = len(self.image_list) > 0
        self.btn_prev.setEnabled(has_imgs and self.current_index > 0)
        self.btn_next.setEnabled(has_imgs and self.current_index < len(self.image_list) - 1)

    def on_mode_changed(self):
        """智能识别模型（荧光/可见光）切换。"""
        self.current_model = "智能识别-荧光" if self.radio_fluo.isChecked() else "智能识别-可见光"
        self.run_model_name = self.current_model
        self.metric_model.setText(self.current_model)
        print(f"检测模式切换为: {self.current_model}")

    def open_param_settings(self):
        """打开统一参数设置对话框。"""
        dialog = ParamSettingsDialog(self.detection_params, self)
        if dialog.exec_() == QDialog.Accepted:
            self.detection_params.update(dialog.get_params())
            QMessageBox.information(self, "参数已保存", "检测参数已更新，将在下次检测时生效。")

    def open_camera_capture(self):
        if not self.calibration_ratio:
            QMessageBox.information(self, "请先标定", "请先完成尺度标定，再采集样本。")
            return
        dialog = CameraCaptureDialog(self.temp_dir, self)
        if dialog.exec_() == QDialog.Accepted:
            captured = dialog.get_captured_images()
            if captured:
                self.captured_images = captured
                self.step2_status.setText(f"已拍摄 {len(captured)} 张")
                self.btn_save_photos.setEnabled(True)
                QMessageBox.information(
                    self, "拍摄完成",
                    f"已拍摄 {len(captured)} 张照片。\n"
                    "可点击“图片保存”保存到本地，再通过“导入图片”加入分析列表。"
                )

    def save_captured_photos(self):
        """把拍摄的照片保存到用户选择的文件夹。"""
        if not self.captured_images:
            QMessageBox.information(self, "提示", "请先点击“拍摄”采集照片。")
            return
        save_dir = QFileDialog.getExistingDirectory(self, "选择照片保存位置")
        if not save_dir:
            return
        # 自动创建带时间戳的文件夹，避免照片零散保存
        folder_name = "拍摄图片_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = os.path.join(save_dir, folder_name)
        os.makedirs(save_dir, exist_ok=True)
        saved = []
        for p in self.captured_images:
            if not os.path.exists(p):
                continue
            dst = os.path.join(save_dir, os.path.basename(p))
            base, ext = os.path.splitext(dst)
            counter = 1
            while os.path.exists(dst):
                dst = f"{base}_{counter}{ext}"
                counter += 1
            shutil.copy2(p, dst)
            saved.append(dst)
        self.captured_images = saved
        self.step2_status.setText(f"已保存 {len(saved)} 张")
        QMessageBox.information(
            self, "保存完成",
            f"已保存 {len(saved)} 张照片到新建文件夹：\n{save_dir}\n\n"
            "点击“导入图片”可将它们加入分析列表。"
        )

    def open_calibration(self):
        dialog = CalibrationDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            ratio = dialog.get_calibration_ratio()
            if ratio is None or ratio <= 0:
                QMessageBox.warning(self, "标定失败", "标定比例无效，请重新标定。")
                return
            self.calibration_ratio = ratio
            self.is_detected = False
            self.analysis_ready = False
            self.btn_calibrate.setText("重新标定")
            self.step1_status.setText("已完成")
            self.step2_status.setText("可拍摄或导入图片")
            self.metric_calibration.setText(f"{ratio:.3f} px/μm")
            if self.image_list:
                self.step3_status.setText("可开始检测")
                self.step4_status.setText("等待检测")
                self.step5_status.setText("等待检测")
                self.set_workflow_step(3, "标定已更新。请重新执行检测，以保证尺寸计算一致。")
            else:
                self.set_workflow_step(2, "拍摄样品照片并保存，或直接导入已有图片。")
                self.image_label.set_empty_state("标定已完成", "拍摄并保存照片，或导入已有图片。")
                self.lbl_stats.setText("等待输入样本")
            self.set_ui_busy(False)
            QMessageBox.information(self, "标定成功",
                f"标定比例：{ratio:.4f} px/μm\n后续检测将使用该比例计算真实粒径。")

    def _check_detection_ready(self):
        """检测前的通用检查。"""
        if not self.calibration_ratio:
            QMessageBox.information(self, "请先标定", "检测前必须先完成尺度标定。")
            return False
        if not self.image_list:
            QMessageBox.information(self, "尚无样本", "请先拍摄/保存图片或导入已有图片。")
            return False
        return True

    def _begin_thread(self, thread):
        """启动检测线程并连接信号。"""
        self._clear_previous_results()
        self.analysis_ready = False
        self.step3_status.setText("正在运行")
        self.set_ui_busy(True)
        self.thread = thread
        self.thread.progress_signal.connect(self.update_detection_progress)
        self.thread.finished_signal.connect(self.on_detection_finished)
        self.thread.error_signal.connect(self.on_detection_error)
        self.thread.start()

    def _clear_previous_results(self):
        """清除上一次检测/分割的残留结果，避免新旧结果叠加显示。"""
        for name in os.listdir(self.temp_dir):
            if (name.endswith(".txt")
                    or name.endswith("_masks.json")
                    or name == "particle_features.json"
                    or name == TABLE_FILE):
                try:
                    os.remove(os.path.join(self.temp_dir, name))
                except OSError:
                    pass

    def update_detection_progress(self, val, text):
        """更新检测/分割进度条与状态文字。"""
        self.progress_bar.setValue(val)
        self.lbl_progress.setText(text)

    def start_detection_ai(self):
        """智能识别：调用荧光 / 可见光模型。"""
        if not self._check_detection_ready():
            return
        model_key = "荧光检测" if self.radio_fluo.isChecked() else "可见光检测"
        model_path = MODELS.get(model_key, "")
        if not model_path or not os.path.exists(model_path):
            QMessageBox.critical(self, "错误", f"模型文件未找到：{model_path}")
            return
        self.current_model = "智能识别-荧光" if self.radio_fluo.isChecked() else "智能识别-可见光"
        self.metric_model.setText(self.current_model)
        self.set_workflow_step(3, f"{model_key}模型正在处理样本，完成后自动准备统计分析。")
        self._begin_thread(DetectionThread(
            model_path, self.image_list, self.temp_dir,
            self.detection_params["conf"], self.detection_params["iou"],
            self.calibration_ratio
        ))

    def start_detection_seg(self):
        """像素分割：传统算法，不调用模型。"""
        if not self._check_detection_ready():
            return
        self.current_model = "像素分割（传统算法）"
        self.run_model_name = self.current_model
        self.metric_model.setText(self.current_model)
        method_key = TRADITIONAL_METHOD_KEYS[self.detection_params["seg_method"]]
        self.set_workflow_step(3, "正在用传统算法进行像素分割，完成后自动准备统计分析。")
        self._begin_thread(TraditionalSegmentationThread(
            self.image_list, self.temp_dir, method_key,
            self.detection_params["min_area"], self.calibration_ratio,
            self.detection_params["seg_opts"].get(method_key, {})
        ))

    def on_detection_error(self, error_message):
        self.step3_status.setText("检测失败")
        self.set_workflow_step(3, "请检查模型文件、样本格式和运行环境后重新检测。")
        self.set_ui_busy(False)
        QMessageBox.critical(self, "检测失败", error_message)

    def set_ui_busy(self, busy):
        self.progress_bar.setVisible(busy)
        self.lbl_progress.setVisible(busy)
        self.btn_calibrate.setEnabled(not busy)
        for rb in (self.radio_fluo, self.radio_vis):
            rb.setEnabled(not busy)
        self.btn_params.setEnabled(not busy)
        if busy:
            self.btn_capture.setEnabled(False)
            self.btn_save_photos.setEnabled(False)
            self.btn_import.setEnabled(False)
            self.btn_detect_ai.setEnabled(False)
            self.btn_detect_seg.setEnabled(False)
            self.btn_analyze.setEnabled(False)
            self.btn_extract.setEnabled(False)
            self.btn_generate_report.setEnabled(False)
            self.progress_bar.setValue(0)
            self.lbl_progress.setText("准备中…")
            return
        calibrated = self.calibration_ratio is not None and self.calibration_ratio > 0
        has_samples = bool(self.image_list)
        self.btn_capture.setEnabled(calibrated)
        self.btn_save_photos.setEnabled(calibrated and bool(self.captured_images))
        self.btn_import.setEnabled(calibrated)
        self.btn_detect_ai.setEnabled(calibrated and has_samples)
        self.btn_detect_seg.setEnabled(calibrated and has_samples)
        self.btn_analyze.setEnabled(self.is_detected and self.analysis_ready)
        self.btn_extract.setEnabled(self.is_detected)
        self.btn_generate_report.setEnabled(self.is_detected)

    def on_detection_finished(self, class_names, has_table=False):
        self.class_names = class_names
        self.is_detected = True
        self.has_excel_table = has_table
        self.step3_status.setText("检测完成")
        if has_table:
            self.step4_status.setText("可进行信息提取")
            self.set_workflow_step(4, "已生成 Table S1 提取结果表，可执行信息提取；请先逐张复核标注。")
        else:
            self.step4_status.setText("可进行信息提取")
            self.set_workflow_step(4, "检测完成，可执行信息提取；请先逐张复核标注。")
        self.step5_status.setText("可生成报告")
        self.set_ui_busy(False)
        self.check_nav_buttons()

        # --- 触发后台自动分析 ---
        self.btn_analyze.setEnabled(False)
        self.btn_analyze.setText("正在准备分析…")

        self.analysis_thread = AnalysisPreparationThread(self.temp_dir, self.image_list, self.class_names, self.calibration_ratio)
        self.analysis_thread.finished_signal.connect(self.on_analysis_prepared)
        self.analysis_thread.error_signal.connect(self.on_analysis_error)
        self.analysis_thread.start()

        self.update_display()

    def on_analysis_prepared(self, df, file_names):
        """后台数据分析完成的回调"""
        self.analysis_panel.apply_prepared_data(df, file_names)
        self.analysis_ready = True
        self.btn_analyze.setText("查看结果分析")
        self.step4_status.setText("分析已就绪")
        self.set_workflow_step(4, "先复核当前样本标注，再执行信息提取或查看统计分析。")
        self.set_ui_busy(False)

    def on_analysis_error(self, err_msg):
        """后台分析出错的回调"""
        self.analysis_ready = False
        self.btn_analyze.setText("分析准备失败")
        self.step4_status.setText("分析准备失败")
        QMessageBox.warning(self, "分析警告", f"后台处理分析数据失败: {err_msg}")



    def update_display(self):
        if not self.image_list:
            return
        path = self.image_list[self.current_index]
        img = cv2.imread(path)
        if img is None:
            return

        base_name = os.path.basename(path)
        txt_path = os.path.join(self.temp_dir, os.path.splitext(base_name)[0] + '.txt')

        if self.is_detected:
            use_morph = bool(self.run_model_name) and self.run_model_name != "像素分割（传统算法）"
            img, stats = draw_boxes_on_image(
                img, txt_path, self.class_names, self.calibration_ratio, use_morph
            )
            masks_json = os.path.join(
                self.temp_dir, os.path.splitext(base_name)[0] + "_masks.json"
            )
            img = overlay_masks_on_image(img, masks_json, self.class_names)
            self.lbl_stats.setText(stats)
        else:
            self.lbl_stats.setText('样本已载入，等待检测')

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = img_rgb.shape
        q_img = QImage(img_rgb.data, w, h, ch * w, QImage.Format_RGB888)
        self.image_label.set_original_pixmap(QPixmap.fromImage(q_img))
        self.update_file_info()
        self.check_nav_buttons()

    def show_image_raw(self, path):
        self.update_display()

    def update_file_info(self):
        if not self.image_list:
            self.lbl_file_info.setText("尚未载入样本")
            self.metric_samples.setText("0 张")
            return
        name = os.path.basename(self.image_list[self.current_index])
        self.lbl_file_info.setText(f"{name}  ·  {self.current_index + 1} / {len(self.image_list)}")
        self.metric_samples.setText(f"{len(self.image_list)} 张")

    def show_next_image(self):
        if self.current_index < len(self.image_list) - 1:
            self.current_index += 1
            self.update_display()

    def show_prev_image(self):
        if self.current_index > 0:
            self.current_index -= 1
            self.update_display()

    def extract_results(self):
        """信息提取：Table S1 提取结果表 + 标注结果图 + 数量统计表。"""
        if not self.is_detected:
            return
        save_dir = QFileDialog.getExistingDirectory(self, "选择信息提取结果的保存位置")
        if not save_dir:
            return
        self.save_dialog = SaveProgressDialog(self)
        use_morph = bool(self.run_model_name) and self.run_model_name != "像素分割（传统算法）"
        self.extract_thread = ExtractionThread(
            self.image_list, self.temp_dir, self.class_names, save_dir,
            self.calibration_ratio, use_morph
        )
        self.extract_thread.progress_signal.connect(self.update_save_progress)
        self.extract_thread.finished_signal.connect(self.on_extract_finished)
        self.extract_thread.error_signal.connect(self.on_save_error)
        self.extract_thread.start()
        self.save_dialog.exec_()

    def generate_report(self):
        """报告自动生成：生成 Word 分析报告。"""
        if not self.is_detected:
            return
        save_dir = QFileDialog.getExistingDirectory(self, "选择报告保存位置")
        if not save_dir:
            return
        self.save_dialog = SaveProgressDialog(self)
        use_morph = bool(self.run_model_name) and self.run_model_name != "像素分割（传统算法）"
        self.report_thread = ReportThread(
            self.image_list, self.temp_dir, self.class_names, save_dir,
            self.calibration_ratio, self.run_model_name or self.current_model,
            self.detection_params["conf"], self.detection_params["iou"],
            use_morph
        )
        self.report_thread.progress_signal.connect(self.update_save_progress)
        self.report_thread.finished_signal.connect(self.on_report_finished)
        self.report_thread.error_signal.connect(self.on_save_error)
        self.report_thread.start()
        self.save_dialog.exec_()

    def update_save_progress(self, val, text):
        self.save_dialog.progress_bar.setValue(val)
        self.save_dialog.lbl_status.setText(text)

    def on_save_error(self, error_msg):
        self.save_dialog.reject()
        QMessageBox.critical(self, "导出失败", f"发生错误: {error_msg}")

    def on_extract_finished(self, result_dir):
        self.save_dialog.accept()
        QMessageBox.information(
            self, "信息提取完成",
            f"提取结果已保存至：\n{result_dir}\n\n"
            "包含：Table S1 提取结果表、标注结果图、数量统计表"
        )

    def on_report_finished(self, result_dir):
        self.save_dialog.accept()
        QMessageBox.information(
            self, "报告生成完成",
            f"分析报告已保存至：\n{result_dir}"
        )



def global_excepthook(exc_type, exc_value, exc_traceback):
    traceback.print_exception(exc_type, exc_value, exc_traceback)
    sys.stderr.write(f"Unhandled exception: {exc_value}\n")

sys.excepthook = global_excepthook

if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyle('Fusion')   # 加这一行
    window = MicroplasticApp()
    window.show()
    sys.exit(app.exec_())
