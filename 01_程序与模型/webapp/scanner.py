# -*- coding: utf-8 -*-
"""扫描引擎：抓帧 - NPU 推理 - 成对保存(原图+标注图) - 最近帧缓存
双模式，输出目录分区 out/vis、out/ir：
    可见光 vis  → YOLO11-seg 分割模型 models_0825/vis_seg.om
                  （双输出 out0 检测头 + out1 proto masks，出框 + 掩膜）
    荧光   ir   → YOLO11s 检测模型 model_3/model3_fluo.om
                  （单输出 (1,6,8400)，2 类 Fiber/Particle，只出框）

为什么荧光不用 models_0825/fluo_seg.om：
    经字节级比对，models_0825/fluo_seg.onnx 与 vis_seg.onnx 全长仅 6 字节不同
    （都在文件末尾的导出元数据里），.om 也只差偏移 84 处的内嵌模型名。
    即 fluo_seg 是 vis_seg 改名，不是荧光模型。
    实测同一荧光图：两者最高分 0.060（0 检出）；而 model3_fluo.om 最高分 0.68~0.82
    （conf 0.25 下 8~9 个检出）。故荧光模式改用 model_3。
"""

import json
import os
import sys
import threading
import time
from datetime import datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # 只为类型标注，运行时不导入（避免循环依赖）
    from camera import CaptureSource

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
# 板端识别总开关
#   2026-11-21：默认关（识别交给 PC 端 MicroplasticDetector）。
#   2026-11-28：改为默认开——PC 端把 16 张拼成大图后再识别会被压缩约 4.9 倍，
#                颗粒从 12px 压到 2.5px，实测整图检出 2 个 / 切 4×4 块 52 个。
#                改由板端在原分辨率逐帧识别，PC 只做拼接+统计。
#   回退：SCAN_INFER=0
_INFER_ENABLED = os.environ.get("SCAN_INFER", "1").strip().lower() not in (
    "0",
    "false",
    "off",
    "no",
)

# 通道/预处理开关（2026-11-28）
#   本相机白平衡异常：荧光图 BGR 均值约 [254.6, 153.9, 2.8]，R 通道≈3。
#   旧代码固定做 BGR→RGB，等于送一张「红通道全黑」的图，实测恒 0 检出。
#   实测（conf 0.25）：rgb 0 / bgr 0 / gray 206 / g3 262 / clahe 最高。
#   取值：auto(默认) | rgb | bgr | gray | g3 | clahe
#     auto = 看**原图**判：R<20 且 B>200（荧光异常白平衡）走 g3，否则走 rgb。
#     必须看原图，别看完 letterbox 后带灰边(114)的画布——灰边会把均值拉回中性。
_CSC_ENV = os.environ.get("SCAN_CSC", "auto").strip().lower()

_INFER_DIR = os.path.join(_HERE, "inference")
if _INFER_DIR not in sys.path:
    sys.path.insert(0, _INFER_DIR)

from infer_batch import YOLOInference  # noqa: E402
from infer_seg_acl import SegInference  # noqa: E402
from nms_utils import nms_xyxy  # noqa: E402
from traditional_segment import segment_in_box  # noqa: E402
from yolo_postprocess import _get_class_names, draw_detections  # noqa: E402
from yolo_postprocess import postprocess as det_postprocess  # noqa: E402
from yolo_seg_postprocess import CLASS_NAMES_SEG, draw_seg, seg_postprocess  # noqa: E402

# 检测模型类别的中文名（画标签用）
DET_CLASS_NAMES_CN = {
    "model_3": ["纤维", "颗粒"],
}

# 2026-11-29（用户要求）：荧光扫描的画面上只画框，不写类别/置信度。
# 现场看的是“有没有框住颗粒”，写字会挡住颗粒；类别与分数都在落盘 json 里，
# PC 端照样能读到。要恢复文字标签：export SCAN_LABEL=1。
_SHOW_LABEL = os.environ.get("SCAN_LABEL", "0").strip().lower() not in ("0", "false", "")
_BOX_COLOR = None if _SHOW_LABEL else (0, 215, 255)  # 统一黄色框，不按类别分色

# 依赖 infer_seg_acl 已把 CANN toolkit 路径加入 sys.path
import acl  # noqa: E402

# 双模型配置表
#   kind: 'seg' = 分割模型（双输出，出掩膜）；'det' = 检测模型（单输出，只出框）
MODEL_TABLE = {
    "vis": {
        "model_path": "models_0825/vis_seg.om",
        "model_key": "vis_seg",
        "kind": "seg",
        "label": "可见光",
        "prefix": "vis",
    },
    "ir": {
        "model_path": "model_3/model3_fluo.om",
        "model_key": "model_3",
        "kind": "det",
        "label": "荧光",
        "prefix": "ir",
        # 荧光：模型只出框；逐框局部分割（Otsu）已关——2026-11-29 决定把
        # 掩膜/面积交给 PC 软件做（同一套阈值在 PC 上算，口径只留一处）。
        # 想恢复板端逐框分割：export SCAN_SEG=1（每帧多约 600ms）。
        "box_segment": os.environ.get("SCAN_SEG", "0").strip().lower() not in ("0", "false", ""),
        # 分块推理：整图缩到 640 会把小颗粒糊掉，切成 640 小块分别推理再跨块去重。
        # 实拍 1280x720 实测检出 20 → 45（2.2 倍）。小块之间必须重叠，
        # 重叠区的重复框由 nms_xyxy 全局去重消除。
        "tile": 640,
        "overlap": 128,
    },
}


def _resolve_csc(bgr):
    """决定通道处理模式。auto 必须看**原图**：letterbox 后的灰边(114)会把均值拉回中性。"""
    if _CSC_ENV != "auto":
        return _CSC_ENV
    r_mean = float(bgr[:, :, 2].mean())
    b_mean = float(bgr[:, :, 0].mean())
    return "g3" if (r_mean < 20 and b_mean > 200) else "rgb"


def _apply_csc(canvas, mode):
    """把 BGR 画布变成「模型想看的 3 通道」。与 tools/detect_offline.py 的 apply_mode 一致。"""
    if mode == "rgb":
        return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    if mode == "bgr":
        return canvas
    if mode == "gray":
        return cv2.cvtColor(cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if mode == "g3":
        return cv2.cvtColor(canvas[:, :, 1], cv2.COLOR_GRAY2BGR)
    if mode == "clahe":
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    raise ValueError("未知 SCAN_CSC: %s" % mode)


def _tile_starts(total, tile, step):
    """算出分块在某一维上的起点，保证覆盖到最右边/最下边（末块贴边）"""
    if total <= tile:
        return [0]
    starts = list(range(0, total - tile + 1, step))
    if starts[-1] != total - tile:
        starts.append(total - tile)
    return starts


# 2026-11-29（用户要求）：染色后的微塑料都是小颗粒，但模型训练集含 Fiber 类，
# 会把「连成一片的亮点 / 贴着计数板框线的颗粒串」判成纤维，给出长条大框。
# 处理：长宽比超阈值的框，沿长边切成边长=短边的正方形子框（相邻重叠），
# 让画面上全是小方框。框只用于定位，面积由 PC 掩膜算，所以拆框不丢信息；
# 子框之间的重叠由 PC 端 Voronoi / IoU 去重收口。要关：export SCAN_SPLIT=0。
_SPLIT_LONG = os.environ.get("SCAN_SPLIT", "1").strip().lower() not in ("0", "false", "")
try:
    _SPLIT_ASPECT = float(os.environ.get("SCAN_SPLIT_ASPECT", "1.5") or 1.5)
except ValueError:
    _SPLIT_ASPECT = 1.5
try:
    _SIGNAL_GAP = float(os.environ.get("SCAN_SIGNAL_GAP", "35") or 35)
except ValueError:
    _SIGNAL_GAP = 35.0


def _split_by_signal(frame, box, aspect=1.5, min_side=8, gap=35.0):
    """把一个框按亮度剖面切成「真的有点」的方框段。

    为什么不等分：计数板底边是连续亮线，等分会切出一排空框（框住线但没颗粒），
    PC 端会把空框算成颗粒。这里沿长边求每列(行)的 p95 亮度，只给超过
    背景+gap 的连续区间各出一个方框（边长取框的短边 → 保证是正方形）。
    整条都没信号 → 返回空（该框丢弃）；正常近方框 → 原样返回。
    """
    x1, y1, x2, y2 = (float(v) for v in box)
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return []
    side = min(w, h)
    long_ = max(w, h)
    if frame is None or side < min_side or long_ / side <= aspect:
        return [[x1, y1, x2, y2]]
    H, W = frame.shape[:2]
    ix1, iy1 = max(0, int(x1)), max(0, int(y1))
    ix2, iy2 = min(W, int(np.ceil(x2))), min(H, int(np.ceil(y2)))
    if ix2 - ix1 < 4 or iy2 - iy1 < 4:
        return []
    roi = frame[iy1:iy2, ix1:ix2, 1]  # 荧光：G 通道
    thr = float(np.percentile(roi, 50)) + gap
    if w >= h:
        profile = np.percentile(roi, 95, axis=0)  # 每列
    else:
        profile = np.percentile(roi, 95, axis=1)  # 每行
    hot = profile > thr
    segs = []
    i = 0
    n = int(len(hot))
    while i < n:
        if not hot[i]:
            i += 1
            continue
        j = i
        while j < n and hot[j]:
            j += 1
        segs.append((i, j))
        i = j
    if not segs:
        return []  # 整条没信号：空框丢掉
    half = side / 2.0
    outs = []
    for a, b in segs:
        center = (a + b) / 2.0
        if w >= h:
            sx = x1 + center
            outs.append([sx - half, y1, sx + half, y2])
        else:
            sy = y1 + center
            outs.append([x1, sy - half, x2, sy + half])
    return outs


def split_long_boxes(boxes, scores, clses, max_aspect=1.5, min_side=8, frame=None, gap=35.0):
    """长条框按亮度信号切成小方框；空框丢弃；正常框原样保留。

    染色后的微塑料都是小颗粒，但模型训练集含 Fiber 类，会把「连成一串的亮点 /
    贴着计数板框线的颗粒」判成纤维给出长条大框。框只用于定位（面积由 PC 掩膜算），
    所以切成方框不丢信息；子框重叠部分由 PC 端 Voronoi/IoU 去重收口。
    开关：SCAN_SPLIT=0 关闭；SCAN_SPLIT_ASPECT / SCAN_SIGNAL_GAP 可调。
    """
    if not boxes:
        return boxes, scores, clses
    out_b, out_s, out_c = [], [], []
    for bb, sc, cl in zip(boxes, scores, clses):
        for sub in _split_by_signal(frame, bb, aspect=max_aspect, min_side=min_side, gap=gap):
            out_b.append(sub)
            out_s.append(sc)
            out_c.append(cl)
    return out_b, out_s, out_c


class ScanEngine:
    """单例扫描引擎：后台线程循环抓帧-推理-保存"""

    def __init__(
        self,
        mode="vis",
        camera=None,
        out_root="out",
        interval=0.5,
        conf=0.25,
        iou=0.45,
        tile=None,
        overlap=None,
        max_frames=0,
    ):
        self.mode = mode
        # camera 必传（app.py 通过 create_camera() 给），标成非 Optional 后
        # 各处 self.camera.read()/name 不用再加断言
        self.camera: CaptureSource = camera
        self.out_root = out_root
        self.interval = interval
        self.conf = conf
        self.iou = iou
        # tile / overlap 为 None 时取当前模式的配置；显式传 0 可关掉分块
        self.tile = tile
        self.overlap = overlap
        self.max_frames = max_frames  # 0=无限

        # 具体类型见 _make_infer()（YOLOInference 或 SegInference，两者 API 不同），
        # 这里用 Any 免得每次访问都要断言
        self.infer: Any = None
        self._thread = None
        self.mask_areas = []
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._capture_lock = threading.Lock()  # 逐格抓拍互斥（避免两格同时推理）
        self._camera_open = False
        self._latest_annotated = None
        self.running = False
        self.preview = False
        # 识别预览（2026-11-29）：preview=True 时是否也跑推理。
        # 与 "连拍" 的区别：预览只出框、**不落盘、不计入扫描计数**，用来看现场情况。
        self.live_infer = False
        self.live_det = 0
        self.live_ms = 0.0
        self.frames_done = 0
        self.total_det = 0
        self.last_infer_ms = 0.0
        self.last_error = ""
        self.results = []
        self._seq = 0

    # ---------- 模式 ----------
    @property
    def cfg(self):
        return MODEL_TABLE[self.mode]

    @property
    def model_path(self):
        return os.path.join(_HERE, self.cfg["model_path"])

    @property
    def model_key(self):
        return self.cfg["model_key"]

    @property
    def out_dir(self):
        return os.path.join(self.out_root, self.mode)

    @property
    def label(self):
        return self.cfg["label"]

    def set_mode(self, mode):
        if mode not in MODEL_TABLE:
            return False, "未知模式: {}".format(mode)
        if mode == self.mode:
            return True, "已是{}".format(self.label)
        if self._thread is not None and self._thread.is_alive():
            return False, "请先停止扫描再切换模式"
        # 不 cleanup infer（ACL init/finalize 进程级只能一次）：
        # 模型切换在 _ensure_model 里用 unload+load 完成，保留 ACL context
        self.mode = mode
        self.results = []
        self.frames_done = 0
        self.total_det = 0
        return True, "已切换到{}".format(self.label)

    # ---------- 模型装载 ----------
    @property
    def kind(self):
        return self.cfg.get("kind", "seg")

    def _make_infer(self):
        """按 kind 创建推理器（不 init，init 只允许做一次进程级 acl.init）"""
        if self.kind == "det":
            return YOLOInference(self.model_path)
        return SegInference(self.model_path)

    def _free_device_mem(self, infer):
        """释放某推理器占用的模型与设备内存，保留 ACL context"""
        try:
            acl.mdl.unload(infer.model_id)
        except Exception:  # noqa: BLE001
            pass
        infer.model_id = None
        if getattr(infer, "input_ptr", None) is not None:
            acl.rt.free(infer.input_ptr)
            infer.input_ptr = None
        ptrs = getattr(infer, "output_ptrs", None)
        if ptrs:
            for ptr in ptrs:
                if ptr is not None:
                    acl.rt.free(ptr)
            infer.output_ptrs = []
        if getattr(infer, "output_ptr", None) is not None:
            acl.rt.free(infer.output_ptr)
            infer.output_ptr = None
        if getattr(infer, "desc", None) is not None:
            try:
                acl.mdl.destroy_desc(infer.desc)
            except Exception:  # noqa: BLE001
                pass
            infer.desc = None

    def _ensure_model(self):
        # 确保当前线程绑定 ACL context，且加载的是当前 mode 的模型
        if self.infer is None:
            self.infer = self._make_infer()
            self.infer.init()  # 首次：进程级 acl.init + 创建 context
            self._kind = self.kind
            return
        # ACL context 线程私有：新线程绑定已建 context
        acl.rt.set_context(self.infer.context)

        if getattr(self, "_kind", "seg") != self.kind:
            # 类型切换（分割 <-> 检测）：旧对象整体弃用，换新对象并复用同一 context
            ctx = self.infer.context
            device_id = self.infer.device_id
            self._free_device_mem(self.infer)
            new = self._make_infer()
            new.context = ctx
            new.device_id = device_id
            new.model_path = self.model_path
            new._load_model()
            new._alloc_memory()
            self.infer = new
            self._kind = self.kind
            return

        if self.infer.model_path != self.model_path:
            # 同类型换模型：unload 旧 + load 新 + 重分配内存（保留 ACL context）
            self._free_device_mem(self.infer)
            self.infer.model_path = self.model_path
            self.infer._load_model()
            self.infer._alloc_memory()

    def _tile_infer_det(self, frame, conf):
        """分块推理（检测模型）。返回 (boxes, scores, clses)，坐标已在原图。

        小块之间留 overlap 的重叠，保证跨切口的颗粒完整出现在至少一块里；
        重叠区被相邻两块重复检出的框，最后用 nms_xyxy 全局去重消除。
        """
        H, W = frame.shape[:2]
        mode = _resolve_csc(frame)
        tile = self.tile
        if tile is None:
            tile = int(self.cfg.get("tile", 0) or 0)
        tile = int(tile)
        overlap = self.overlap
        if overlap is None:
            overlap = int(self.cfg.get("overlap", 0) or 0)
        overlap = int(overlap)
        if tile <= 0 or (H <= tile and W <= tile):
            # 图比小块还小：直接整图推理
            img, ratio, (dw, dh) = self.infer._letterbox(frame, (640, 640))
            img = _apply_csc(img, mode).transpose(2, 0, 1)
            img = np.ascontiguousarray(img).astype(np.float32) / 255.0
            out, ms = self.infer.inference(np.expand_dims(img, 0))
            b, s, c = det_postprocess(
                out,
                frame.shape[:2],
                ratio,
                dw,
                dh,
                conf_thres=conf,
                iou_thres=self.iou,
                model_key=self.cfg.get("model_key"),
            )
            if _SPLIT_LONG:
                b, s, c = split_long_boxes(b, s, c, _SPLIT_ASPECT, frame=frame, gap=_SIGNAL_GAP)
            return b, s, c, ms

        step = max(1, tile - overlap)
        xs = _tile_starts(W, tile, step)
        ys = _tile_starts(H, tile, step)
        mb, ms_, mc = [], [], []
        total_ms = 0.0
        for y0 in ys:
            for x0 in xs:
                block = np.ascontiguousarray(frame[y0 : y0 + tile, x0 : x0 + tile])
                if block.shape[0] != tile or block.shape[1] != tile:
                    pad = np.full((tile, tile, 3), 114, np.uint8)
                    pad[: block.shape[0], : block.shape[1]] = block
                    block = pad
                ten = (
                    np.ascontiguousarray(_apply_csc(block, mode).transpose(2, 0, 1)).astype(
                        np.float32
                    )
                    / 255.0
                )
                out, one_ms = self.infer.inference(np.expand_dims(ten, 0))
                total_ms += one_ms
                b, s, c = det_postprocess(
                    out,
                    (tile, tile),
                    1.0,
                    0,
                    0,
                    conf_thres=conf,
                    iou_thres=self.iou,
                    model_key=self.cfg.get("model_key"),
                )
                for (bx1, by1, bx2, by2), sc, cl in zip(b, s, c):
                    ox1, oy1 = max(0.0, bx1 + x0), max(0.0, by1 + y0)
                    ox2, oy2 = min(float(W), bx2 + x0), min(float(H), by2 + y0)
                    if ox2 > ox1 and oy2 > oy1:
                        mb.append([ox1, oy1, ox2, oy2])
                        ms_.append(sc)
                        mc.append(cl)
        if not mb:
            return [], [], [], total_ms
        # 跨块全局去重（按类别，与 ultralytics 默认一致）
        keep = nms_xyxy(mb, ms_, iou_thres=self.iou, clses=mc)
        ob = [mb[i] for i in keep]
        ob_s = [ms_[i] for i in keep]
        ob_c = [mc[i] for i in keep]
        if _SPLIT_LONG:
            ob, ob_s, ob_c = split_long_boxes(
                ob, ob_s, ob_c, _SPLIT_ASPECT, frame=frame, gap=_SIGNAL_GAP
            )
        return ob, ob_s, ob_c, total_ms

    def _infer_frame(self, frame):
        """单帧推理 + 画标注。返回 (annotated, boxes, scores, clses, infer_ms)。

        _loop（连续抓拍）与 capture_once（逐格抓拍）共用这一段，
        保证两条路径出来的是同一套结果，不会出现「预览能识别、扫描不行」。
        调用前必须先 _ensure_model() 并在当前线程 set_context。
        """
        annotated = frame.copy()
        if self.kind == "det":
            # 检测模型：分块推理（小块 640 + 跨块去重），小颗粒不再被缩糊
            boxes, scores, clses, infer_ms = self._tile_infer_det(frame, self.conf)
            det_names = DET_CLASS_NAMES_CN.get(self.cfg.get("model_key")) or _get_class_names(
                model_key=self.cfg.get("model_key")
            )
            if self.cfg.get("box_segment"):
                # 逐框局部分割，得到每个颗粒的精确掩膜（用于粒径/面积）
                h_img, w_img = annotated.shape[:2]
                masks = np.zeros((len(boxes), h_img, w_img), dtype=np.uint8)
                areas = []
                for idx, bb in enumerate(boxes):
                    m, area, _cnt = segment_in_box(frame, bb, pad=3)
                    areas.append(area)
                    if m is not None:
                        masks[idx] = m.astype(np.uint8)
                draw_seg(annotated, boxes, scores, clses, masks, class_names=det_names)
                self.mask_areas = areas
            else:
                # 不做逐框分割：面积/掩膜交给 PC（json 的 areas 会是空数组，
                # 不要用框面积充数——框比颗粒大 30~50%，粒径会虚高）。
                self.mask_areas = []
                draw_detections(
                    annotated,
                    boxes,
                    scores,
                    clses,
                    class_names=det_names,
                    show_label=_SHOW_LABEL,
                    box_color=_BOX_COLOR,
                )
        else:
            # 分割模型：双输出 out0 检测头 + out1 proto masks
            img, ratio, (dw, dh) = self.infer._letterbox(frame, (640, 640))
            img = _apply_csc(img, _resolve_csc(frame)).transpose(2, 0, 1)
            img = np.ascontiguousarray(img).astype(np.float32) / 255.0
            out0, out1, infer_ms = self.infer.inference(np.expand_dims(img, 0))
            boxes, scores, clses, masks = seg_postprocess(
                out0,
                out1,
                annotated.shape[:2],
                ratio,
                dw,
                dh,
                conf_thres=self.conf,
                iou_thres=self.iou,
            )
            draw_seg(annotated, boxes, scores, clses, masks, class_names=CLASS_NAMES_SEG)
        return annotated, boxes, scores, clses, infer_ms

    def _infer_frame_lite(self, frame):
        """实时预览专用：只出框，不做逐框局部分割（快约 5 倍）。

        与 _infer_frame 的唯一差别：det 模型跳过 segment_in_box。
        实测 1280x720 单帧：带分割 221ms、只检测 37ms。
        预览只是「看有没有检出」，面积/粒径那类精确值交给扫描落盘那一路算，
        不要为了预览去算 mask。
        """
        annotated = frame.copy()
        if self.kind != "det":
            # 分割模型本来就只有一次前向，直接复用完整路径
            annotated, boxes, _scores, _clses, infer_ms = self._infer_frame(frame)
            return annotated, boxes, infer_ms
        boxes, scores, clses, infer_ms = self._tile_infer_det(frame, self.conf)
        det_names = DET_CLASS_NAMES_CN.get(self.cfg.get("model_key")) or _get_class_names(
            model_key=self.cfg.get("model_key")
        )
        draw_detections(
            annotated,
            boxes,
            scores,
            clses,
            class_names=det_names,
            show_label=_SHOW_LABEL,
            box_color=_BOX_COLOR,
        )
        return annotated, boxes, infer_ms

    def capture_once(self, row=None, col=None, tag=None, flush=4, flush_gap=0.06, out_dir=None):
        """抓一帧 → 推理 → 按格命名落盘（给截物台逐格扫描用）。

        文件名：grid_r01_c01.jpg / grid_r01_c01_mark.jpg（tag 可覆盖）。
        先连读 flush 帧（帧间停 flush_gap）丢掉相机缓冲里的旧画面，
        否则容易把上一格或运动中的拖影拍进来。
        返回 dict（det / areas / orig / mark / infer_ms / size），
        异常直接抛出，由 StageController 记进进度 JSON 的 error 字段。
        """
        with self._capture_lock:
            if _INFER_ENABLED:
                self._ensure_model()
                acl.rt.set_context(self.infer.context)
            if not self._camera_open:
                self.camera.open()
                self._camera_open = True
            frame = None
            for i in range(max(1, int(flush))):
                if i:
                    time.sleep(max(0.0, float(flush_gap)))
                frame = self.camera.read()
                if frame is None:
                    time.sleep(0.05)
            if frame is None:
                raise RuntimeError("读帧失败，检查摄像头连接")
            # 读帧后立即显示（不用等推理完成），这样用户扫描时能实时看摄像头
            with self._lock:
                self._latest_annotated = frame.copy()
            if _INFER_ENABLED:
                annotated, boxes, scores, clses, infer_ms = self._infer_frame(frame)
            else:
                annotated, boxes, scores, clses, infer_ms = frame, [], [], [], 0.0
            out_dir = out_dir or self.out_dir
            os.makedirs(out_dir, exist_ok=True)
            if tag is None:
                if row is not None and col is not None:
                    tag = "grid_r{:02d}_c{:02d}".format(int(row), int(col))
                else:
                    tag = "shot_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            orig_path = os.path.join(out_dir, tag + ".jpg")
            mark_path = os.path.join(out_dir, tag + "_mark.jpg")
            self._save_jpeg(orig_path, frame)
            if _INFER_ENABLED:
                self._save_jpeg(mark_path, annotated)
                # 推理完成后更新为标注图（带框）
                with self._lock:
                    self._latest_annotated = annotated
            else:
                mark_path = orig_path  # 不识别：不另存标注图，mark 指向原图
            areas = [int(a) for a in getattr(self, "mask_areas", [])] if _INFER_ENABLED else []
            self.frames_done += 1
            self.total_det += len(boxes)
            self.last_infer_ms = infer_ms
            self.last_error = ""
            h_img, w_img = frame.shape[:2]
            info = {
                "det": int(len(boxes)),
                "areas": areas,
                "orig": os.path.basename(orig_path),
                "mark": os.path.basename(mark_path),
                "infer_ms": round(float(infer_ms)),
                "size": [int(w_img), int(h_img)],
            }
            # 2026-11-28：每帧额外落一份结构化结果（框/分数/类别/面积），
            # 供 PC 端拼接后把框搬到全局坐标，不用再猜“哪张图对应哪个位置”。
            # 文件名与原图同名，仅后缀不同：grid_r01_c01.jpg + grid_r01_c01.json
            info["json"] = self._dump_frame_json(
                tag, row, col, frame, boxes, scores, clses, areas, infer_ms, out_dir
            )
            return info

    @staticmethod
    def _save_jpeg(path, frame):
        ok, data = cv2.imencode(".jpg", frame)
        if not ok:
            raise OSError("扫描帧编码失败")
        data.tofile(path)

    def _dump_frame_json(self, tag, row, col, frame, boxes, scores, clses, areas, infer_ms, out_dir=None):
        """把单帧识别结果写成 <tag>.json，返回文件名（未识别时写空框、仍返回文件名）。"""
        h_img, w_img = frame.shape[:2]
        det_names = DET_CLASS_NAMES_CN.get(self.cfg.get("model_key")) or []
        names = list(det_names) if det_names else list(CLASS_NAMES_SEG)
        rec = {
            "tag": tag,
            "row": int(row) if row is not None else None,
            "col": int(col) if col is not None else None,
            "ts": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
            "image": tag + ".jpg",
            "size": [int(w_img), int(h_img)],
            "mode": self.mode,
            "kind": self.kind,
            "model": os.path.basename(self.model_path),
            "csc": _CSC_ENV,
            "conf": float(self.conf),
            "iou": float(self.iou),
            "infer_enabled": bool(_INFER_ENABLED),
            "infer_ms": round(float(infer_ms), 1),
            "names": names,
            "boxes": [[float(v) for v in b] for b in boxes],
            "scores": [round(float(s), 4) for s in scores],
            "clses": [int(c) for c in clses],
            "areas": [int(a) for a in areas],
        }
        path = os.path.join(out_dir or self.out_dir, tag + ".json")
        try:
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False, indent=1)
            os.replace(tmp, path)  # 原子替换：断电不留半份坏文件
        except Exception as exc:  # noqa: BLE001
            self.last_error = "写 json 失败: %s" % exc
            return ""
        return os.path.basename(path)

    def release_camera(self):
        """扫描结束主动释放摄像头（逐格扫描结束后调用，避免占着设备）"""
        try:
            self.camera.release()
        except Exception:  # noqa: BLE001
            pass
        self._camera_open = False

    def _next_seq(self):
        """从已有文件推算下一个序号（各模式各自计数）"""
        try:
            nums = []
            for f in os.listdir(self.out_dir):
                parts = f.split("_")
                if len(parts) > 1 and parts[1].isdigit():
                    nums.append(int(parts[1]))
            return (max(nums) + 1) if nums else 1
        except Exception:  # noqa: BLE001
            return 1

    # ---------- 控制 ----------
    def start(self, mode=None, preview=False, live_infer=False):
        if mode and mode in MODEL_TABLE and mode != self.mode:
            ok, msg = self.set_mode(mode)
            if not ok:
                return False, msg
        if self._thread is not None and self._thread.is_alive():
            return False, "扫描线程仍在收尾，请稍候再试"
        # 说明：这里原来对荧光模式强制把 iou 改成 0.9，用来对抗当时错误的 NMS。
        # NMS 已修正为标准贪心算法后，界面上的值直接生效即可 ——
        # 与 PC 端在同一组参数下结果一致（如 conf 0.10 / iou 0.45 → 57 个）。
        self.preview = preview
        self.live_infer = bool(preview and live_infer)
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        if not preview:
            return True, "{}扫描开始".format(self.label)
        if self.live_infer:
            return True, "{}识别预览中（不存图）".format(self.label)
        return True, "{}预览中".format(self.label)

    def stop(self):
        if self._thread is None or not self._thread.is_alive():
            return False, "未在运行"
        self._stop.set()  # 立即发停止信号，不阻塞请求线程
        return True, "已停止"

    # ---------- 主循环 ----------
    def _loop(self):
        self.running = True
        try:
            if _INFER_ENABLED:
                self._ensure_model()
            if not self._camera_open:
                self.camera.open()
                self._camera_open = True
            os.makedirs(self.out_dir, exist_ok=True)
            self._seq = self._next_seq()
            n = 0
            while not self._stop.is_set():
                if self.max_frames > 0 and n >= self.max_frames:
                    break
                t0 = time.time()
                frame = self.camera.read()
                if frame is None:
                    self.last_error = "读帧失败，重试中..."
                    time.sleep(0.2)
                    continue
                if self.preview:
                    if self.live_infer and _INFER_ENABLED:
                        # 识别预览：出框但**不落盘、不动 frames_done/total_det**。
                        # 那两个数是扫描计数，预览改动会让界面数字乱跳，
                        # 更不能顺手存图 —— out/ir 里混进 shot 帧会干扰后续拼接。
                        annotated, live_boxes, live_ms = self._infer_frame_lite(frame)
                        with self._lock:
                            self._latest_annotated = annotated
                        self.live_det = len(live_boxes)
                        self.live_ms = float(live_ms)
                        self.last_error = ""
                    else:
                        # 纯预览：只更新画面不推理不保存
                        with self._lock:
                            self._latest_annotated = frame
                    # 推理约 40ms（只检测不分割），间隔 50ms → 目标 10fps 以上
                    time.sleep(0.05)
                    continue
                if _INFER_ENABLED:
                    annotated, boxes, scores, clses, infer_ms = self._infer_frame(frame)
                else:
                    annotated, boxes, infer_ms = frame, [], 0.0
                n += 1
                self.frames_done = n
                self.total_det += len(boxes)
                self.last_infer_ms = infer_ms
                self.last_error = ""
                prefix = self.cfg["prefix"]
                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                self._seq += 1
                orig_path = os.path.join(
                    self.out_dir, "{}_{:04d}_{}.jpg".format(prefix, self._seq, ts)
                )
                mark_path = os.path.join(
                    self.out_dir, "{}_{:04d}_{}_mark.jpg".format(prefix, self._seq, ts)
                )
                cv2.imwrite(orig_path, frame)
                if _INFER_ENABLED:
                    cv2.imwrite(mark_path, annotated)
                else:
                    mark_path = orig_path
                with self._lock:
                    self._latest_annotated = annotated
                self.results.insert(
                    0,
                    {
                        "ts": ts,
                        "seq": self._seq,
                        "orig": os.path.basename(orig_path),
                        "mark": os.path.basename(mark_path),
                        "det": len(boxes),
                        "infer_ms": round(infer_ms),
                        "areas": [int(a) for a in getattr(self, "mask_areas", [])],
                    },
                )
                del self.results[200:]  # 最多保留 200 条
                elapsed = time.time() - t0
                if elapsed < self.interval:
                    time.sleep(self.interval - elapsed)
        except Exception as e:  # noqa: BLE001
            self.last_error = "{}: {}".format(type(e).__name__, e)
        finally:
            try:
                self.camera.release()
            except Exception:  # noqa: BLE001
                pass
            self._camera_open = False
            # 不在此 cleanup infer —— ACL init/finalize 是进程级的，
            # 线程结束只释放摄像头；推理器留待下次 start 用 set_context 复用
            self.running = False
            self.live_det = 0
            self.live_ms = 0.0
            # 2026-11-29 修（关键）：线程退出时必须把 preview/live_infer 一起清掉。
            # 之前只清 running，preview 残留为 True：触摸界面「预览按钮」拿 preview
            # 判断“当前是不是在预览”，于是一进扫描（后端会先 stop 引擎）之后，
            # 两个预览按钮就永远发出 stop，点了完全没反应、取景窗永远没画面。
            self.preview = False
            self.live_infer = False

    # ---------- 对外查询 ----------
    def latest_frame(self):
        with self._lock:
            if self._latest_annotated is None:
                return None
            return self._latest_annotated.copy()

    def status(self):
        is_running = self._thread is not None and self._thread.is_alive()
        return {
            "running": is_running,
            "preview": self.preview,
            "live_infer": bool(self.live_infer and self.preview),
            "live_det": self.live_det,
            "live_ms": round(float(self.live_ms), 1),
            "mode": self.mode,
            "label": self.label,
            "frames_done": self.frames_done,
            "total_det": self.total_det,
            "last_infer_ms": self.last_infer_ms,
            "last_error": self.last_error,
            "camera": self.camera.name,
            "model": os.path.basename(self.model_path),
            "infer_enabled": _INFER_ENABLED,
            "csc": _CSC_ENV,
            "interval": self.interval,
            "conf": self.conf,
            "iou": self.iou,
            "tile": self.tile if self.tile is not None else self.cfg.get("tile", 0),
            "overlap": (self.overlap if self.overlap is not None else self.cfg.get("overlap", 0)),
            "results": self.results[:50],
        }

    def cleanup(self):
        self.stop()
        if self.infer is not None:
            try:
                self.infer.cleanup()
            except Exception:  # noqa: BLE001
                pass
            self.infer = None
