# -*- coding: utf-8 -*-
"""图形界面（PySide6）。

设计原则：
- 界面只是核心库的查看器：所有算法在 mp.detect / mp.board 里，界面不写算法
- 参数全部可见可改，结果可追溯（导出 CSV 与 summary.json）
- 检测在子线程跑，界面不卡

启动：
    python -m mp.gui
    或双击 1128软件/启动软件.bat
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
import traceback

import cv2
import numpy as np
from PySide6.QtCore import QObject, QSize, Qt, QThread, Signal
from PySide6.QtGui import QAction, QFont, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from mp import __version__
from mp.board import BoardConfig, cell_table
from mp.board_import import DEFAULT_PITCH_MM, DEFAULT_PX_PER_MM, import_board
from mp.detect import Detection, ModelHub
from mp.io import channel_stats, imread, list_images
from mp.preprocess import slice_blocks, trim_border
from mp.segment import SegmentParams, draw_regions, segment


# ---------------------------------------------------------------- 工作线程
class DetectWorker(QObject):
    """在子线程里跑检测，避免界面冻结。"""

    progress = Signal(str)
    finished = Signal(object)  # dict
    failed = Signal(str)

    def __init__(self, paths, params):
        super().__init__()
        self.paths = paths
        self.p = params

    def run(self):
        try:
            hub = ModelHub(
                name=self.p["model"],
                imgsz=self.p["imgsz"],
                conf=self.p["conf"],
                iou=self.p["iou"],
            ).load()
            self.progress.emit(
                "模型 {}  task={}  类别={}  imgsz={}".format(
                    os.path.basename(hub.path), hub.task, hub.names, hub.imgsz
                )
            )
            cfg = BoardConfig(
                rows=self.p["board_rows"],
                cols=self.p["board_cols"],
                cells_per_frame=self.p["cells_per_frame"],
                inset_px=self.p["inset"],
            )
            all_dets: list[Detection] = []
            images = {}
            t0 = time.time()
            for i, path in enumerate(self.paths, 1):
                img = imread(path)
                if img is None:
                    self.progress.emit("[{}/{}] 读不了 {}".format(i, len(self.paths), path))
                    continue
                img = trim_border(img, self.p["trim"])
                h, w = img.shape[:2]
                blocks = slice_blocks(img, self.p["grid"], self.p["overlap"])
                self.progress.emit(
                    "[{}/{}] {}  {}x{}  {} 块".format(
                        i, len(self.paths), os.path.basename(path), w, h, len(blocks)
                    )
                )
                dets: list[Detection] = []
                for bname, ox, oy, block in blocks:
                    dets.extend(
                        hub.detect(block, block=bname, ox=ox, oy=oy, source=os.path.basename(path))
                    )
                if self.p["overlap"] > 0 and len(dets) > 1:
                    from mp.detect import nms_per_class

                    dets = nms_per_class(dets, self.p["iou"])
                # 归属小格
                for d in dets:
                    r, c = cfg.point_to_cell(d.cx, d.cy, w, h)
                    d.extra["cell_row"] = r
                    d.extra["cell_col"] = c
                all_dets.extend(dets)
                images[os.path.basename(path)] = {"img": img, "dets": dets, "w": w, "h": h}
                self.progress.emit("      检出 {} 个".format(len(dets)))

            counts: dict = {}
            for d in all_dets:
                k = (d.extra.get("cell_row"), d.extra.get("cell_col"))
                counts[k] = counts.get(k, 0) + 1

            self.finished.emit(
                {
                    "dets": all_dets,
                    "images": images,
                    "board": cfg,
                    "cell_counts": counts,
                    "hub": hub.info(),
                    "elapsed": round(time.time() - t0, 1),
                    "params": self.p,
                }
            )
        except Exception as exc:  # noqa: BLE001
            self.failed.emit("{}\n{}".format(exc, traceback.format_exc(limit=4)))


# ---------------------------------------------------------------- 主窗口
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("微塑料检测分析系统 v{}".format(__version__))
        # 自适应屏幕：窗口不超过可用区，并居中，避免在小屏上跑到屏幕外
        screen = QApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            w = min(1500, max(900, int(geo.width() * 0.94)))
            h = min(900, max(600, int(geo.height() * 0.94)))
            self.resize(w, h)
            self.move(
                geo.x() + max(0, (geo.width() - w) // 2),
                geo.y() + max(0, (geo.height() - h) // 2),
            )
        else:
            self.resize(1400, 860)
        self.paths: list[str] = []
        self.result: dict | None = None
        self.seg: dict | None = None
        self._thread: QThread | None = None
        self._worker: DetectWorker | None = None

        self._build_menu()
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self._build_params())
        split.addWidget(self._build_view())
        split.addWidget(self._build_results())
        split.setSizes([330, 760, 410])
        self.setCentralWidget(split)

        self.status = self.statusBar()
        self.status.showMessage("就绪。先设置参数，再「打开图片」或「打开文件夹」。")

    # ---------- 菜单 ----------
    def _build_menu(self):
        m = self.menuBar().addMenu("文件")
        for text, slot in (
            ("打开图片…", self.open_files),
            ("打开文件夹…", self.open_folder),
            ("导入板端结果…", self.import_board_result),
            ("导出 CSV…", self.export_csv),
            ("退出", self.close),
        ):
            act = QAction(text, self)
            act.triggered.connect(slot)
            m.addAction(act)

    # ---------- 参数面板 ----------
    def _build_params(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(8, 8, 8, 8)

        # 模型
        g1 = QGroupBox("模型")
        f1 = QFormLayout(g1)
        self.cb_model = QComboBox()
        self.cb_model.addItem("荧光（fluo）", "fluo")
        self.cb_model.addItem("可见光（vis）", "vis")
        f1.addRow("选择", self.cb_model)
        self.lb_model_hint = QLabel("荧光图务必选「荧光」；可见光模型对纯绿图检出为 0")
        self.lb_model_hint.setWordWrap(True)
        self.lb_model_hint.setStyleSheet("color:#7a7a7a; font-size:11px;")
        f1.addRow(self.lb_model_hint)
        lay.addWidget(g1)

        # 计数板
        g2 = QGroupBox("计数板")
        f2 = QFormLayout(g2)
        self.sp_board_rows = QSpinBox()
        self.sp_board_rows.setRange(1, 64)
        self.sp_board_rows.setValue(8)
        self.sp_board_cols = QSpinBox()
        self.sp_board_cols.setRange(1, 64)
        self.sp_board_cols.setValue(8)
        row = QHBoxLayout()
        row.addWidget(QLabel("行"))
        row.addWidget(self.sp_board_rows)
        row.addWidget(QLabel("列"))
        row.addWidget(self.sp_board_cols)
        f2.addRow("小格数", self._wrap(row))

        self.sp_per_frame = QSpinBox()
        self.sp_per_frame.setRange(1, 16)
        self.sp_per_frame.setValue(2)
        f2.addRow("每帧覆盖(格)", self.sp_per_frame)

        self.sp_inset = QSpinBox()
        self.sp_inset.setRange(0, 500)
        self.sp_inset.setValue(0)
        f2.addRow("板边余量(px)", self.sp_inset)

        self.lb_scan = QLabel("—")
        self.lb_scan.setStyleSheet("font-weight:bold; color:#2e7d6f;")
        f2.addRow("推算扫描", self.lb_scan)
        lay.addWidget(g2)
        for sp in (self.sp_board_rows, self.sp_board_cols, self.sp_per_frame):
            sp.valueChanged.connect(self._update_scan_hint)
        self._update_scan_hint()

        # 检测参数
        g3 = QGroupBox("检测")
        f3 = QFormLayout(g3)
        self.sp_grid = QSpinBox()
        self.sp_grid.setRange(1, 16)
        self.sp_grid.setValue(4)
        f3.addRow("切块 N×N", self.sp_grid)

        self.ds_overlap = QDoubleSpinBox()
        self.ds_overlap.setRange(0.0, 0.5)
        self.ds_overlap.setSingleStep(0.05)
        self.ds_overlap.setValue(0.0)
        f3.addRow("块间重叠", self.ds_overlap)

        self.sp_trim = QSpinBox()
        self.sp_trim.setRange(0, 300)
        self.sp_trim.setValue(0)
        f3.addRow("裁边(px)", self.sp_trim)

        self.ds_conf = QDoubleSpinBox()
        self.ds_conf.setRange(0.01, 0.99)
        self.ds_conf.setSingleStep(0.05)
        self.ds_conf.setValue(0.40)
        f3.addRow("置信度", self.ds_conf)

        self.ds_iou = QDoubleSpinBox()
        self.ds_iou.setRange(0.01, 0.99)
        self.ds_iou.setSingleStep(0.05)
        self.ds_iou.setValue(0.45)
        f3.addRow("IoU", self.ds_iou)

        self.sp_imgsz = QSpinBox()
        self.sp_imgsz.setRange(0, 2048)
        self.sp_imgsz.setSingleStep(64)
        self.sp_imgsz.setValue(0)
        self.sp_imgsz.setSpecialValueText("自动(训练尺寸)")
        f3.addRow("输入尺寸", self.sp_imgsz)

        self.ds_pxmm = QDoubleSpinBox()
        self.ds_pxmm.setRange(0.0, 10000.0)
        self.ds_pxmm.setDecimals(2)
        self.ds_pxmm.setSingleStep(1.0)
        self.ds_pxmm.setValue(123.2)
        f3.addRow("标定 px/mm", self.ds_pxmm)
        lay.addWidget(g3)

        # 像素分割
        g4 = QGroupBox("像素分割（不靠模型）")
        f4 = QFormLayout(g4)
        self.cb_thresh = QComboBox()
        self.cb_thresh.addItem("大津 Otsu（推荐）", "otsu")
        self.cb_thresh.addItem("固定阈值", "fixed")
        self.cb_thresh.addItem("自适应", "adaptive")
        f4.addRow("阈值", self.cb_thresh)

        self.sp_thresh_val = QSpinBox()
        self.sp_thresh_val.setRange(1, 254)
        self.sp_thresh_val.setValue(60)
        self.sp_thresh_val.setEnabled(False)
        self.cb_thresh.currentIndexChanged.connect(
            lambda _=0: self.sp_thresh_val.setEnabled(self.cb_thresh.currentData() == "fixed")
        )
        f4.addRow("固定阈值", self.sp_thresh_val)

        self.sp_min_area = QSpinBox()
        self.sp_min_area.setRange(1, 100000)
        self.sp_min_area.setValue(30)
        f4.addRow("最小面积(px)", self.sp_min_area)

        self.sp_max_area = QSpinBox()
        self.sp_max_area.setRange(0, 5000000)
        self.sp_max_area.setSingleStep(1000)
        self.sp_max_area.setValue(200000)
        self.sp_max_area.setSpecialValueText("不限")
        f4.addRow("最大面积(px)", self.sp_max_area)

        self.cb_polarity = QComboBox()
        self.cb_polarity.addItem("自动判断（推荐）", "auto")
        self.cb_polarity.addItem("亮颗粒 / 暗背景", "bright")
        self.cb_polarity.addItem("暗颗粒 / 亮背景", "dark")
        f4.addRow("极性", self.cb_polarity)
        lay.addWidget(g4)

        # 按钮
        b1 = QPushButton("打开图片…")
        b1.clicked.connect(self.open_files)
        b2 = QPushButton("打开文件夹…")
        b2.clicked.connect(self.open_folder)
        self.btn_run = QPushButton("开始检测")
        self.btn_run.setStyleSheet(
            "QPushButton{background:#2e7d6f;color:white;font-weight:bold;padding:9px;}"
            "QPushButton:disabled{background:#9bb5b0;}"
        )
        self.btn_run.clicked.connect(self.run_detect)
        b3 = QPushButton("导出 CSV…")
        b3.clicked.connect(self.export_csv)
        for b in (b1, b2, self.btn_run, b3):
            lay.addWidget(b)

        self.txt_log = QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setMaximumBlockCount(2000)
        lay.addWidget(self.txt_log, 1)
        return w

    def _wrap(self, layout) -> QWidget:
        w = QWidget()
        w.setLayout(layout)
        layout.setContentsMargins(0, 0, 0, 0)
        return w

    def _update_scan_hint(self):
        import math

        r = self.sp_board_rows.value()
        c = self.sp_board_cols.value()
        k = self.sp_per_frame.value()
        self.lb_scan.setText("{} 行 × {} 列".format(math.ceil(r / k), math.ceil(c / k)))

    # ---------- 图像区 ----------
    def _build_view(self) -> QWidget:
        self.tabs = QTabWidget()

        # ---- Tab1 大图 ----
        w1 = QWidget()
        lay = QVBoxLayout(w1)
        lay.setContentsMargins(4, 8, 4, 8)

        bar = QHBoxLayout()
        self.cb_file = QComboBox()
        self.cb_file.currentTextChanged.connect(self._show_current)
        bar.addWidget(QLabel("查看"))
        bar.addWidget(self.cb_file, 1)
        self.chk_mark = QCheckBox("标框")
        self.chk_mark.setChecked(True)
        self.chk_mark.stateChanged.connect(lambda _=0: self._show_current())
        bar.addWidget(self.chk_mark)
        self.chk_grid = QCheckBox("小格")
        self.chk_grid.setChecked(True)
        self.chk_grid.stateChanged.connect(lambda _=0: self._show_current())
        bar.addWidget(self.chk_grid)
        self.btn_one = QPushButton("只测这张")
        self.btn_one.clicked.connect(self.detect_current)
        bar.addWidget(self.btn_one)
        self.btn_seg = QPushButton("像素分割")
        self.btn_seg.clicked.connect(self.run_segment)
        bar.addWidget(self.btn_seg)
        lay.addLayout(bar)

        self.lb_image = QLabel("尚未载入图片")
        self.lb_image.setAlignment(Qt.AlignCenter)
        self.lb_image.setStyleSheet("background:#111; color:#888;")
        self.lb_image.setMinimumSize(400, 300)
        lay.addWidget(self.lb_image, 1)
        self.tabs.addTab(w1, "大图")

        # ---- Tab2 缩略图总览 ----
        w2 = QWidget()
        lay2 = QVBoxLayout(w2)
        lay2.setContentsMargins(4, 8, 4, 8)
        tip = QLabel("点缩略图跳到大图查看；数字是该张已检出颗粒数")
        tip.setStyleSheet("color:#777; font-size:11px;")
        lay2.addWidget(tip)
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.thumb_host = QWidget()
        self.thumb_grid = QGridLayout(self.thumb_host)
        self.thumb_grid.setSpacing(6)
        self.scroll_area.setWidget(self.thumb_host)
        lay2.addWidget(self.scroll_area, 1)
        self.tabs.addTab(w2, "缩略图总览")
        return self.tabs

    def _populate_thumbs(self):
        """根据已选图片生成 4×4 缩略图网格。"""
        while self.thumb_grid.count():
            item = self.thumb_grid.takeAt(0)
            if item is None:
                break
            wdg = item.widget()
            if wdg is not None:
                wdg.deleteLater()
        if not self.paths:
            return
        counts = {}
        if self.result:
            for d in self.result["dets"]:
                counts[d.source] = counts.get(d.source, 0) + 1
        cols = 4
        for i, path in enumerate(self.paths):
            name = os.path.basename(path)
            n = counts.get(name)
            btn = QToolButton()
            btn.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            btn.setFixedSize(168, 168)
            btn.setCursor(Qt.PointingHandCursor)
            img = imread(path)
            if img is not None:
                h, w = img.shape[:2]
                s = min(156.0 / w, 122.0 / h)
                small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))))
                btn.setIcon(QIcon(self._to_pixmap(small)))
                btn.setIconSize(QSize(small.shape[1], small.shape[0]))
            label = name if n is None else "{} ({})".format(name, n)
            btn.setText(label)
            btn.setToolTip(path)
            btn.clicked.connect(lambda _=False, p=path: self._jump_to(p))
            self.thumb_grid.addWidget(btn, i // cols, i % cols)

    def _jump_to(self, path: str):
        """点缩略图 -> 切到大图页并选中该图。"""
        name = os.path.basename(path)
        idx = self.cb_file.findText(name)
        if idx < 0:
            self.cb_file.addItem(name)
            idx = self.cb_file.count() - 1
        self.cb_file.setCurrentIndex(idx)
        self.tabs.setCurrentIndex(0)
        self._show_current()

    # ---------- 结果区 ----------
    def _build_results(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 8, 8, 8)

        self.lb_summary = QLabel("—")
        self.lb_summary.setWordWrap(True)
        self.lb_summary.setStyleSheet("font-size:12px;")
        lay.addWidget(self.lb_summary)

        btn_row = QHBoxLayout()
        self.btn_dedupe = QPushButton("整体去重")
        self.btn_dedupe.setToolTip(
            "对已检测的全部颗粒做跨块 NMS 合并。\n切块留了重叠时才会真有重复；无重叠时一般无变化。"
        )
        self.btn_dedupe.clicked.connect(self.dedupe_all)
        btn_row.addWidget(self.btn_dedupe)
        btn_csv = QPushButton("导出 CSV…")
        btn_csv.clicked.connect(self.export_csv)
        btn_row.addWidget(btn_csv)
        lay.addLayout(btn_row)

        self.tb = QTableWidget(0, 7)
        self.tb.setHorizontalHeaderLabels(
            ["#", "类别", "置信", "面积px", "直径px", "直径μm", "小格"]
        )
        self.tb.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(self.tb, 3)

        lay.addWidget(QLabel("每格颗粒数"))
        self.tb_cells = QTableWidget(0, 3)
        self.tb_cells.setHorizontalHeaderLabels(["行", "列", "颗粒数"])
        self.tb_cells.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(self.tb_cells, 1)
        return w

    # ---------- 动作 ----------
    def open_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择图片", "", "图片 (*.jpg *.jpeg *.png *.bmp *.tif *.tiff)"
        )
        if files:
            self.paths = files
            self.status.showMessage("已选 {} 张图".format(len(files)))
            self._log("选择文件 {} 张".format(len(files)))
            self._quick_show(files[0])

    def open_folder(self):
        d = QFileDialog.getExistingDirectory(self, "选择文件夹")
        if not d:
            return
        self.paths = list_images(d, recursive=False)
        if not self.paths:
            QMessageBox.information(self, "提示", "该文件夹里没有图片")
            return
        self.status.showMessage("已选 {} 张图".format(len(self.paths)))
        self._log("选择文件夹 {}，共 {} 张".format(d, len(self.paths)))
        self._quick_show(self.paths[0])

    def import_board_result(self):
        """导入香橙派板端识别结果（grid_rNN_cNN.json + 同名原图）。

        不跑模型：板端已经把框算好了，这里只做拼图 + 框搬全局坐标 + 归格。
        拼图用坐标摆（步距已知），不需要 SIFT，也不需要板框检测。
        """
        d = QFileDialog.getExistingDirectory(self, "选择板端结果目录（含 grid_*.json）")
        if not d:
            return
        pxmm = float(self.ds_pxmm.value() or DEFAULT_PX_PER_MM)
        try:
            res = import_board(
                d,
                pitch_mm=DEFAULT_PITCH_MM,
                px_per_mm=pxmm,
                rows=int(self.sp_board_rows.value()),
                cols=int(self.sp_board_cols.value()),
            )
        except (FileNotFoundError, OSError, ValueError) as exc:
            QMessageBox.warning(self, "导入失败", str(exc))
            self._log("导入板端结果失败：{}".format(exc))
            return
        self.ds_pxmm.setValue(pxmm)
        for line in res.get("log", []):
            self._log(line)
        self.paths = [d]
        self._on_done(res)
        self.status.showMessage("已导入板端结果：{} 个颗粒".format(len(res["dets"])))

    def _quick_show(self, path: str):
        """未检测前先显示原图。"""
        img = imread(path)
        if img is None:
            return
        st = channel_stats(img)
        self._log(
            "  {}  {}x{}  三通道 B={} G={} R={}  {}".format(
                os.path.basename(path),
                img.shape[1],
                img.shape[0],
                st["b"],
                st["g"],
                st["r"],
                "荧光图 -> 建议选「荧光」模型"
                if st["is_fluorescence"]
                else "彩色图 -> 建议选「可见光」模型",
            )
        )
        self.cb_file.clear()
        self.cb_file.addItem(os.path.basename(path))
        self._pixmap = self._to_pixmap(img)
        self._show_current()

    def run_detect(self):
        self._run(self.paths)

    def detect_current(self):
        """只检测当前大图显示的那一张（分次识别）。"""
        name = self.cb_file.currentText()
        if not name:
            QMessageBox.information(self, "提示", "先选一张图")
            return
        target = [p for p in self.paths if os.path.basename(p) == name]
        if not target:
            QMessageBox.information(self, "提示", "找不到这张图的路径")
            return
        self._run(target)

    def _run(self, paths: list[str]):
        if not paths:
            QMessageBox.information(self, "提示", "先打开图片或文件夹")
            return
        if self._thread is not None:
            QMessageBox.information(self, "提示", "上一轮还在跑")
            return
        params = {
            "model": self.cb_model.currentData(),
            "board_rows": self.sp_board_rows.value(),
            "board_cols": self.sp_board_cols.value(),
            "cells_per_frame": self.sp_per_frame.value(),
            "inset": self.sp_inset.value(),
            "grid": self.sp_grid.value(),
            "overlap": self.ds_overlap.value(),
            "trim": self.sp_trim.value(),
            "conf": self.ds_conf.value(),
            "iou": self.ds_iou.value(),
            "imgsz": self.sp_imgsz.value(),
        }
        self.btn_run.setEnabled(False)
        self.btn_one.setEnabled(False)
        self._log("\n=== 开始检测（{} 张） ===".format(len(paths)))
        self._log("参数: " + json.dumps(params, ensure_ascii=False))

        self._thread = QThread()
        self._worker = DetectWorker(paths, params)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._log)
        self._worker.finished.connect(self._on_done)
        self._worker.failed.connect(self._on_fail)
        self._thread.start()

    def _on_done(self, result: dict):
        self._stop_thread()
        self.result = result
        self._apply_result()
        # 图像
        self.cb_file.blockSignals(True)
        self.cb_file.clear()
        self.cb_file.addItems(list(result["images"].keys()))
        self.cb_file.blockSignals(False)
        self._show_current()
        self._populate_thumbs()

    def _apply_result(self):
        """把 self.result 的内容刷到表格和统计上。去重后也复用这个。"""
        if not self.result:
            return
        dets: list[Detection] = self.result["dets"]
        pxmm = self.ds_pxmm.value()

        self.tb.setRowCount(len(dets))
        for i, d in enumerate(dets):
            um = d.eq_d / pxmm * 1000.0 if pxmm > 0 else 0.0
            cell = "r{}c{}".format(d.extra.get("cell_row", "-"), d.extra.get("cell_col", "-"))
            vals = [
                str(i + 1),
                d.name,
                "{:.2f}".format(d.conf),
                "{:.0f}".format(d.area_px),
                "{:.1f}".format(d.eq_d),
                "{:.0f}".format(um) if pxmm > 0 else "-",
                cell,
            ]
            for j, v in enumerate(vals):
                item = QTableWidgetItem(v)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.tb.setItem(i, j, item)
        self.tb.resizeColumnsToContents()

        # 每格重算
        counts: dict = {}
        for d in dets:
            k = (d.extra.get("cell_row"), d.extra.get("cell_col"))
            counts[k] = counts.get(k, 0) + 1
        self.result["cell_counts"] = counts

        tbl = cell_table(self.result["board"], counts)
        non_empty = [t for t in tbl if t["count"] > 0]
        self.tb_cells.setRowCount(len(non_empty) or len(tbl))
        for i, t in enumerate(non_empty or tbl):
            for j, v in enumerate([t["cell_row"], t["cell_col"], t["count"]]):
                item = QTableWidgetItem(str(v))
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.tb_cells.setItem(i, j, item)
        self.tb_cells.resizeColumnsToContents()

        classes: dict[str, int] = {}
        for d in dets:
            classes[d.name] = classes.get(d.name, 0) + 1
        self.lb_summary.setText(
            "检出 {} 个　耗时 {}s\n{}　每格最多 {} 个".format(
                len(dets),
                self.result.get("elapsed", 0),
                "　".join("{} {}".format(k, v) for k, v in classes.items()) or "—",
                max([t["count"] for t in tbl], default=0),
            )
        )

    def dedupe_all(self):
        """整体去重：对已检测的全部颗粒做跨块 NMS。

        用处：切块留了重叠时，同一颗颗粒会在相邻两块各检出一次；
        这里按全局坐标把重复的合并。无重叠切块时一般无变化。
        """
        if not self.result:
            QMessageBox.information(self, "提示", "还没有检测结果")
            return
        from mp.detect import nms_per_class

        dets: list[Detection] = self.result["dets"]
        before = len(dets)
        if before < 2:
            self._log("颗粒不足 2 个，无需去重")
            return
        iou = self.ds_iou.value()
        kept = nms_per_class(dets, iou)
        self.result["dets"] = kept
        self._apply_result()
        self._show_current()
        self._populate_thumbs()
        msg = "整体去重（IoU={:.2f}）：{} -> {}（去掉 {} 个重复）".format(
            iou, before, len(kept), before - len(kept)
        )
        self._log(msg)
        if before == len(kept):
            self._log("  未发现重复：切块无重叠时，块间不会重复检出")
        self.status.showMessage(msg)

    def _on_fail(self, msg: str):
        self._stop_thread()
        self._log("失败: " + msg)
        QMessageBox.critical(self, "检测失败", msg[:800])

    def _stop_thread(self):
        self.btn_run.setEnabled(True)
        self.btn_one.setEnabled(True)
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(3000)
            self._thread = None
            self._worker = None

    # ---------- 显示 ----------
    def _to_pixmap(self, img: np.ndarray) -> QPixmap:
        rgb = img[:, :, ::-1].copy()
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        return QPixmap.fromImage(qimg)

    def _show_current(self):
        name = self.cb_file.currentText()
        if not name:
            return
        # 取底图：优先用检测时缓存的原图，否则从磁盘读
        dets = []
        if self.result and name in self.result["images"]:
            rec = self.result["images"][name]
            base = rec["img"].copy()
        else:
            path = next((p for p in self.paths if os.path.basename(p) == name), None)
            if not path:
                return
            img = imread(path)
            if img is None:
                return
            base = img.copy()
        h, w = base.shape[:2]

        if self.chk_mark.isChecked() and dets:
            self._draw_boxes(base, dets, w, h)
        if self.seg and self.seg.get("name") == name:
            base = draw_regions(base, self.seg["regions"], (0, 255, 255))
        if self.chk_grid.isChecked() and self.result:
            self._draw_grid(base, self.result["board"], w, h)

        self.lb_image.setPixmap(
            self._to_pixmap(base).scaled(
                self.lb_image.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
        )

    def run_segment(self):
        """对当前显示的这张图跑像素分割（不靠模型）。"""
        name = self.cb_file.currentText()
        if not name:
            QMessageBox.information(self, "提示", "先选一张图")
            return
        path = next((p for p in self.paths if os.path.basename(p) == name), None)
        if not path:
            QMessageBox.information(self, "提示", "找不到这张图的路径")
            return
        img = imread(path)
        if img is None:
            QMessageBox.critical(self, "错误", "读不了这张图")
            return
        params = SegmentParams(
            thresh_mode=self.cb_thresh.currentData() or "otsu",
            thresh_value=self.sp_thresh_val.value(),
            min_area=self.sp_min_area.value(),
            max_area=self.sp_max_area.value(),
            polarity=self.cb_polarity.currentData() or "auto",
        )
        t0 = time.time()
        _mask, regions, diag = segment(img, params)
        self.seg = {"name": name, "regions": regions, "diag": diag}
        self._log(
            "像素分割 {}：{} 个连通域 -> 保留 {} 个（耗时 {:.2f}s）".format(
                name, diag["raw_components"], len(regions), time.time() - t0
            )
        )
        self._log(
            "  {} / {} / 剔噪点 {} / 剔线状 {}".format(
                diag["threshold"],
                diag["polarity"],
                diag.get("dropped_area", 0),
                diag.get("dropped_line", 0),
            )
        )
        if regions:
            areas = sorted(r.area for r in regions)
            med = areas[len(areas) // 2]
            self._log(
                "  面积中位 {:.0f}px，最大 {}px，最小 {}px".format(
                    med, int(areas[-1]), int(areas[0])
                )
            )
        self._show_current()
        self.status.showMessage("分割完成：{} 个区域".format(len(regions)))

    def _draw_boxes(self, img, dets, w, h):
        import cv2

        for d in dets:
            cv2.rectangle(img, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), (0, 255, 0), 2)

    def _draw_grid(self, img, cfg: BoardConfig, w, h):
        import cv2

        for r in range(1, cfg.rows + 1):
            for c in range(cfg.cols + 1):
                x0, y0, x1, y1 = cfg.cell_box(r, c, w, h) if c <= cfg.cols else (w - 1, 0, w - 1, h)
                cv2.line(img, (x0, y0), (x0, y1), (90, 160, 255), 1)
        for c in range(1, cfg.cols + 1):
            for r in range(cfg.rows + 1):
                x0, y0, x1, y1 = cfg.cell_box(r, c, w, h) if r <= cfg.rows else (0, h - 1, w, h - 1)
                cv2.line(img, (x0, y0), (x1, y0), (90, 160, 255), 1)

    # ---------- 导出 ----------
    def export_csv(self):
        if not self.result:
            QMessageBox.information(self, "提示", "还没有检测结果")
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出 CSV", "detections.csv", "CSV (*.csv)")
        if not path:
            return
        pxmm = self.ds_pxmm.value()
        try:
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        "序号",
                        "源图",
                        "块",
                        "x1",
                        "y1",
                        "x2",
                        "y2",
                        "置信度",
                        "类别",
                        "面积px",
                        "等效直径px",
                        "等效直径um",
                        "小格行",
                        "小格列",
                    ]
                )
                for i, d in enumerate(self.result["dets"], 1):
                    um = d.eq_d / pxmm * 1000.0 if pxmm > 0 else ""
                    w.writerow(
                        [
                            i,
                            d.source,
                            d.block,
                            round(d.x1, 1),
                            round(d.y1, 1),
                            round(d.x2, 1),
                            round(d.y2, 1),
                            round(d.conf, 3),
                            d.name,
                            round(d.area_px, 1),
                            round(d.eq_d, 2),
                            round(um, 1) if um != "" else "",
                            d.extra.get("cell_row", ""),
                            d.extra.get("cell_col", ""),
                        ]
                    )
        except OSError as exc:
            QMessageBox.critical(self, "导出失败", str(exc))
            return
        self._log("已导出 CSV: " + path)
        self.status.showMessage("已导出 " + path)

    def _log(self, msg: str):
        self.txt_log.appendPlainText(msg)
        self.status.showMessage(msg)


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("微塑料检测分析系统")
    # 无条件指定中文字体。缺字体时 Qt 会自己 fallback，不会报错。
    app.setFont(QFont("Microsoft YaHei UI", 9))
    win = MainWindow()
    win.show()
    win.raise_()
    win.activateWindow()
    print("窗口已打开。若看不到，请看任务栏（标题：微塑料检测分析系统）。", flush=True)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
