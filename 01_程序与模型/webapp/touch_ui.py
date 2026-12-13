# -*- coding: utf-8 -*-
# pyright: reportAttributeAccessIssue=false
# 说明：PySide6 的 stub 没写全 Qt.WA_StyledBackground / Qt.AlignBottom 这类枚举，
# 也不认得我们挂在 QWidget 上的 .body 布局属性。这些是 Qt 的正常用法，
# 已用 tools/preview_ui.py 离屏渲染出截图验证能跑，因此本文件关掉该检查
# （与 pyproject.toml / pyrightconfig.json 里的同名设置一致）。
"""PySide6 触摸屏界面（板端 Flask 127.0.0.1:8080 的操作面板）。

界面重做（第二批）：不再是一条竖列塞满按钮，按「看 / 改 / 动」三层分区：

    ┌ 顶栏 ──────────────────────────────────────────────┐
    │ 标题 · 状态徽标 · 光源切换 · 最小化/关闭            │
    ├──────────┬────────────────────────┬────────────────┤
    │ 扫描进度 │ 取景窗（大画面）        │ 实时数据 6 卡  │
    │ 4×4 扫描点│ 最近结果缩略图      │ 拍摄参数 3 项  │
    │ 进度条   │                        │ 模型/阈值      │
    ├──────────┴────────────────────────┴────────────────┤
    │ 扫描控制（逐格 / 连拍 / 预览 / 仓库） 手动方向键 + 回零 │
    ├────────────────────────────────────────────────────┤
    │ 急 停（全宽 56px，红底）                            │
    └────────────────────────────────────────────────────┘

配色只有：深灰中性底 + 一个强调色（雾青）+ 语义色（绿=运行/琥珀=警告/红=危险）。
颜色只表达状态，不做装饰。详见 webapp/ui_theme.py。

板端运行：DISPLAY=:0 /usr/local/miniconda3/bin/python3 touch_ui.py
"""

import os
import time

os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR", "0")
os.environ.setdefault("QT_SCALE_FACTOR", "1")
import json
import re
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request

import ui_theme as T
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
from ui_theme import FieldGrid, StatCard, badge_css, panel, section

BASE = "http://127.0.0.1:8080"

# ---- 调试日志（排查「点按钮没反应」：看事件到底有没有到达窗口）----
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "touch_ui_debug.log")


def log(msg):
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write("%s %s\n" % (time.strftime("%H:%M:%S"), msg))
    except OSError:
        pass


# S 形扫描默认参数（与后端 app.py 严格一致）
# 物理事实：8×8 小格、每小格 2.5mm；镜头一帧看到 5mm×5mm = 2×2 小格，
# 所以扫描点只需 4×4、步距 5mm —— 一行平移 4 次 → 下移 5mm → 再平移。
# 改镜头后只改 CELLS_PER_FRAME 一个数，下面自动跟。
BOARD_CELLS = 8
CELL_PITCH_MM = 2.5
CELLS_PER_FRAME = 2
SCAN_COLS = BOARD_CELLS // CELLS_PER_FRAME
SCAN_ROWS = BOARD_CELLS // CELLS_PER_FRAME
SCAN_PITCH_MM = CELL_PITCH_MM * CELLS_PER_FRAME
# 手动点动步长（mm），点「步长」按钮循环切换。
# 为什么不一刀切写死 5mm：跨行/把台子从限位边挪开要大步长，
# 对准第 1 格、对焦必须 0.1mm 级——两种场景都要，所以做成可切换。
JOG_STEPS = (5.0, 1.0, 0.5, 0.1)
# 手动点动速度（mm/s），与后端 stage_controller 的 STAGE_JOG_SPEED 默认一致。
# 超时按这个速度算；扫描慢档不影响点动超时。
JOG_SPEED_MM_S = float(os.environ.get("STAGE_JOG_SPEED", "1.5") or 1.5)
# 到位后停稳多久再抓帧。原来 0.25s 太快：步进电机刚收到 DONE 时还会反弹一下，
# 相机的缓冲里也还堆着运动中的旧帧，拍出来就是“没抓稳就跑了”的拖影。
SETTLE_S = 1.2  # 到位后停稳再拍（2026-11-21 由 0.8 延长，宁慢勿拖影）
# 引擎未启动时取景窗里显示的提示文字（不拿合成图 NO FRAME 填满方块）
VIDEO_HINT = "点「识别预览」或「开始扫描 {}×{}」看画面".format(SCAN_ROWS, SCAN_COLS)

STYLE = T.STYLE  # 全局样式表（TouchUI.setStyleSheet 用）


def square_pixmap(pm, side):
    """把任意比例的画面裁成正方形（居中裁）。

    正方形取景窗里如果按原比例缩放，上下/左右会留两条黑边；居中裁掉
    多出来的部分，看到的才是真正“满格”的画面。side<=0 时返回原图。
    """
    if side <= 0:
        return pm
    big = pm.scaled(side, side, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
    x = max(0, (big.width() - side) // 2)
    y = max(0, (big.height() - side) // 2)
    return big.copy(x, y, side, side)


INK_SUB = T.INK_SUB
INK_DIM = T.INK_DIM
ACCENT = T.ACCENT
DANGER = T.DANGER


# ---------------- HTTP ----------------
def http_get(path):
    try:
        with urllib.request.urlopen(BASE + path, timeout=5) as r:
            return r.read()
    except Exception:  # noqa: BLE001
        return None


def http_post(path, payload, timeout=5):
    try:
        req = urllib.request.Request(
            BASE + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:  # noqa: BLE001
        return {"ok": False, "message": "连接后端失败"}


def parse_json(data):
    """把 http_get 拿到的字节解析成 dict；不是合法 JSON 就返回 None。

    后端重启中 / 返回 500 错误页时，直接 json.loads 会抛异常，
    把 QTimer 回调打断，界面从此不再刷新（只能重启程序）。
    这里把「解析失败」和「后端没响应」当同一件事处理，界面继续刷新。
    """
    if not data:
        return None
    try:
        return json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None


def _legend(color, text):
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(4)
    dot = QLabel()
    dot.setFixedSize(9, 9)
    dot.setStyleSheet("background:%s; border-radius:2px;" % color)
    lb = QLabel(text)
    lb.setObjectName("hint")
    lay.addWidget(dot)
    lay.addWidget(lb)
    return w


class MainPage(QWidget):
    """主控制页：扫描进度 / 取景窗 / 实时数据 / 操作区"""

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.setObjectName("root")
        self.setAttribute(Qt.WA_StyledBackground, True)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(8)

        outer.addWidget(self._build_head())

        mid = QHBoxLayout()
        mid.setSpacing(8)
        mid.addWidget(self._build_progress(), 0)
        mid.addWidget(self._build_center(), 1)
        mid.addWidget(self._build_data(), 0)
        outer.addLayout(mid, 1)

        outer.addWidget(self._build_controls(), 0)

        # 急停按钮已按用户要求移除（2026-11-20）：底部通栏大红条占地方又用不上。
        # 需要紧急停时：点「■ 停止扫描」（会发 STOP 给固件），或直接断电源。
        # 原实现见 git 历史 / 备份 touch_ui.py.bak_1120，恢复时把 T.button("急停",
        # on_click=self.app.estop) 加回 outer 即可，self.app.estop() 方法仍在。

        self.update_mode_ui()
        self.refresh_limits()

    # 注意：取景窗的正方形**不能**靠 resizeEvent 里 setFixedSize 来实现——
    # 那会反过来触发父布局重新分配、再进 resizeEvent，形成布局回环，
    # 板上表现为整体界面发卡、点击迟滞。正方形只体现在画面本身
    # （refresh_frame() 里按面板内可用短边裁成 1:1 居中绘制）。

    # ---------------- 顶栏 ----------------
    def _build_head(self):
        head = panel("head", margins=(14, 6, 10, 6), spacing=0)
        head.setFixedHeight(56)
        row = QHBoxLayout()
        row.setSpacing(12)

        title_box = QVBoxLayout()
        title_box.setSpacing(0)
        t = QLabel("微塑料扫描台")
        t.setObjectName("appTitle")
        sub = QLabel(
            "{}×{} 小格板 · 每帧 {}×{} 格 · 步距 {}mm".format(
                BOARD_CELLS, BOARD_CELLS, CELLS_PER_FRAME, CELLS_PER_FRAME, SCAN_PITCH_MM
            )
        )
        sub.setObjectName("appSub")
        title_box.addWidget(t)
        title_box.addWidget(sub)
        row.addLayout(title_box)

        self.badge = QLabel("已停止")
        self.badge.setObjectName(badge_css("stop"))
        row.addWidget(self.badge)
        row.addStretch()

        mode_lab = QLabel("光源")
        mode_lab.setObjectName("field")
        self.btn_vis = T.seg("可见光", height=36, on_click=lambda: self.app.set_mode("vis"))
        self.btn_ir = T.seg("荧光", height=36, on_click=lambda: self.app.set_mode("ir"))
        self.btn_vis.setFixedWidth(76)
        self.btn_ir.setFixedWidth(64)
        row.addWidget(mode_lab)
        row.addWidget(self.btn_vis)
        row.addWidget(self.btn_ir)

        sep = QLabel()
        sep.setFixedWidth(1)
        sep.setStyleSheet("background: rgba(255,255,255,0.08);")
        row.addWidget(sep)

        self.btn_min = T.button("最小化", height=34, color=INK_SUB, on_click=self.app.min_app)
        self.btn_quit = T.button("关闭", height=34, color=INK_SUB, on_click=self.app.quit_app)
        self.btn_min.setFixedWidth(72)
        self.btn_quit.setFixedWidth(60)
        row.addWidget(self.btn_min)
        row.addWidget(self.btn_quit)

        head.body.addLayout(row)
        return head

    # ---------------- 左：扫描进度 ----------------
    def _build_progress(self):
        p = panel(margins=(12, 10, 12, 10), spacing=8)
        p.setFixedWidth(216)
        # 竖向撑满：不撑满的话面板只到网格下面，下方留一块空白（mid 布局不会自动拉高）
        p.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)

        head = QHBoxLayout()
        head.setSpacing(6)
        head.addWidget(section("扫描进度"))
        head.addStretch()
        self.lab_scan_state = QLabel("未开始")
        self.lab_scan_state.setObjectName("hint")
        head.addWidget(self.lab_scan_state)
        p.body.addLayout(head)

        cnt = QHBoxLayout()
        cnt.setSpacing(4)
        self.lab_done = QLabel("0")
        self.lab_done.setObjectName("value")
        self.lab_done.setStyleSheet("font-size:30px; font-weight:700; color:%s;" % T.INK)
        self.lab_total = QLabel("/ {} 点".format(SCAN_ROWS * SCAN_COLS))
        self.lab_total.setObjectName("hint")
        cnt.addWidget(self.lab_done)
        cnt.addWidget(self.lab_total, 0, Qt.AlignBottom)
        cnt.addStretch()
        p.body.addLayout(cnt)

        self.grid = FieldGrid(SCAN_COLS, SCAN_ROWS)
        p.body.addWidget(self.grid, 0, Qt.AlignHCenter)

        self.bar = QProgressBar()
        self.bar.setRange(0, 64)
        self.bar.setValue(0)
        self.bar.setFixedHeight(12)
        p.body.addWidget(self.bar)

        leg = QHBoxLayout()
        leg.setSpacing(8)
        leg.addWidget(_legend("#20272a", "待扫"))
        leg.addWidget(_legend("#2d4a45", "已扫"))
        leg.addWidget(_legend("#3f7a6d", "有检出"))
        leg.addWidget(_legend("#5a2a24", "失败"))
        p.body.addLayout(leg)

        self.lab_cell = QLabel("当前格 —")
        self.lab_cell.setObjectName("hint")
        p.body.addWidget(self.lab_cell)
        self.lab_det_sum = QLabel("检出合计 0 个")
        self.lab_det_sum.setObjectName("hint")
        p.body.addWidget(self.lab_det_sum)
        p.body.addStretch()
        return p

    # ---------------- 中：取景窗 + 最近结果 ----------------
    def _build_center(self):
        col = QWidget()
        lay = QVBoxLayout(col)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        img = panel(margins=(8, 8, 8, 8), spacing=0)
        self.video_panel = img
        self.center_wrap = col
        # 取景窗按 1:1 显示画面（显微镜视野是方的，长方形窗口两侧只是黑边）。
        # 面板本身跟着布局走，只有画面被裁成正方形，避免尺寸回环。
        self.video = T.video_label()
        self.video.setMinimumHeight(0)
        img.body.addWidget(self.video, 1)
        # 面板只限制**最大宽度**（在 refresh_frame() 里每帧按面板高度重算），
        # 不 setFixedSize、不在 resizeEvent 里做反馈 → 不会引起布局回环。
        lay.addWidget(img, 1, Qt.AlignHCenter)

        self.err = QLabel("")
        self.err.setObjectName("err")
        self.err.setWordWrap(True)
        self.err.hide()
        lay.addWidget(self.err, 0)

        self.warn = QLabel("")
        self._warn_ts = 0.0  # show_warn() 的时间戳，用来让临时提示停留几秒
        self.warn.setObjectName("warn")
        self.warn.setWordWrap(True)
        self.warn.hide()
        lay.addWidget(self.warn, 0)

        res = panel(margins=(12, 6, 12, 8), spacing=4)
        res.setFixedHeight(104)
        rh = QHBoxLayout()
        rh.setSpacing(8)
        rh.addWidget(section("最近结果"))
        rh.addStretch()
        self.lab_res_hint = QLabel("新→旧，最多 16 张")
        self.lab_res_hint.setObjectName("hint")
        rh.addWidget(self.lab_res_hint)
        res.body.addLayout(rh)

        self.results_area = QScrollArea()
        self.results_area.setWidgetResizable(True)
        self.results_area.setFrameShape(QScrollArea.NoFrame)
        self.results_area.viewport().setStyleSheet("background: transparent;")
        self.results_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.results_area.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.results_w = QWidget()
        self.results_w.setObjectName("resultsInner")
        self.results_w.setAttribute(Qt.WA_StyledBackground, True)
        self.results_box = QHBoxLayout(self.results_w)
        self.results_box.setContentsMargins(0, 0, 0, 0)
        self.results_box.setSpacing(6)
        self.results_box.addStretch()
        self.results_area.setWidget(self.results_w)
        self.results_empty = QLabel(
            "还没有抓到图片 —— 点「开始扫描 {}×{}」".format(SCAN_ROWS, SCAN_COLS)
        )
        self.results_empty.setObjectName("hint")
        self.results_box.insertWidget(0, self.results_empty)
        res.body.addWidget(self.results_area, 1)
        lay.addWidget(res, 0)
        return col

    # ---------------- 右：实时数据 + 参数 ----------------
    def _build_data(self):
        p = panel(margins=(12, 10, 12, 10), spacing=8)
        p.setFixedWidth(248)
        p.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)

        p.body.addWidget(section("实时数据"))
        g = QGridLayout()
        g.setSpacing(6)
        self.card_frame = StatCard("帧数", "0")
        self.card_det = StatCard("检出", "0")
        self.card_infer = StatCard("推理耗时", "0", "毫秒")
        self.card_x = StatCard("台面 X", "+0.00", "mm")
        self.card_y = StatCard("台面 Y", "+0.00", "mm")
        self.card_limit = StatCard("限位开关", "X— Y—", value_size=15)
        g.addWidget(self.card_frame, 0, 0)
        g.addWidget(self.card_det, 0, 1)
        g.addWidget(self.card_infer, 1, 0)
        g.addWidget(self.card_limit, 1, 1)
        g.addWidget(self.card_x, 2, 0)
        g.addWidget(self.card_y, 2, 1)
        p.body.addLayout(g)

        p.body.addWidget(section("拍摄参数"))
        self.in_interval = QLineEdit("0.3")
        self.in_conf = QLineEdit("0.10")
        self.in_iou = QLineEdit("0.45")
        self._params_synced = False  # 首次拿到 /api/status 后用后端真实值覆盖这三个框
        for name, edit, tip in (
            ("间隔(秒)", self.in_interval, "连续抓拍两帧之间的等待时间"),
            ("置信度", self.in_conf, "过滤低分框（0~1）"),
            ("重叠阈值", self.in_iou, "NMS 重叠阈值 IoU（0~1）"),
        ):
            row = QHBoxLayout()
            row.setSpacing(8)
            lab = QLabel(name)
            lab.setObjectName("field")
            lab.setFixedWidth(64)
            lab.setToolTip(tip)
            edit.setFixedWidth(88)
            edit.setToolTip(tip)
            row.addWidget(lab)
            row.addWidget(edit)
            row.addStretch()
            p.body.addLayout(row)

        p.body.addWidget(section("模型 / 生效阈值"))
        self.lab_model = QLabel("—")
        self.lab_model.setObjectName("valueSm")
        self.lab_model.setWordWrap(True)
        p.body.addWidget(self.lab_model)
        self.lab_thr = QLabel("置信度 — · 重叠 —")
        self.lab_thr.setObjectName("hint")
        p.body.addWidget(self.lab_thr)
        p.body.addStretch()
        return p

    # ---------------- 底部：扫描控制 + 手动控制 ----------------
    def _toggle_scan(self):
        """扫描 / 停止合一个按钮（用户要求）。

        不靠按钮当前文字判断，而是看后端真实状态 `_scanning`，
        避免按钮没刷新到位时误发命令。
        """
        if getattr(self, "_scanning", False):
            self.app.stage("stop")
        else:
            self.app.stage("scan")

    def _sync_scan_button(self):
        """根据后端状态把扫描按钮刷成「开始」或「停止」（文字 + 配色）。"""
        btn = getattr(self, "btn_stage", None)
        if btn is None:
            return
        if getattr(self, "_scanning", False):
            text, color, bg = "■ 停止扫描", T.DANGER, "rgba(212,69,47,0.14)"
        else:
            text = "▶ 开始扫描 {}×{}".format(SCAN_ROWS, SCAN_COLS)
            color, bg = T.ACCENT, "rgba(123,92,214,0.12)"
        if btn.text() != text:
            btn.setText(text)
        # 颜色直接改样式：T.button 生成的是静态 QSS，没法只改一部分
        btn.setStyleSheet(
            "QPushButton{background:%s;color:%s;border:1px solid %s;"
            "border-radius:8px;font-size:17px;font-weight:700;}"
            "QPushButton:hover{background:%s;}" % (bg, color, color, bg)
        )

    def _cycle_jog_step(self):
        """点动步长循环切换：5 → 1 → 0.5 → 0.1mm。

        必须放在 MainPage 里：按钮和标题都是 MainPage 的控件，
        放到 TouchUI 上会被 `self._cycle_jog_step` 找不到（2026-11-20 踩过）。
        粗调（把台子从限位边挪开、跨行）用大步伐，对焦用 0.1mm。
        """
        try:
            idx = JOG_STEPS.index(self._jog_step)
        except ValueError:
            idx = 0
        self._jog_step = JOG_STEPS[(idx + 1) % len(JOG_STEPS)]
        self.lab_jog.setText("手动点动（每步 {}mm）".format(self._jog_step))
        self.btn_step.setText("{}mm".format(self._jog_step))

    def _build_controls(self):
        p = panel(margins=(12, 10, 12, 10), spacing=8)
        # 固定高度：让方向盘/回零行有确定空间，不然会被 QVBoxLayout 压得溢出面板
        p.setFixedHeight(212)
        row = QHBoxLayout()
        row.setSpacing(14)

        # --- A. 扫描控制 ---
        a = QVBoxLayout()
        a.setSpacing(6)
        a.addWidget(section("扫描控制"))

        r1 = QHBoxLayout()
        r1.setSpacing(6)
        # 扫描 / 停止 合成一个按钮（用户要求）：点一下开始，再点一下停止。
        # 两种状态的文字与配色由 _sync_scan_button() 根据后端 scanning 刷新。
        self.btn_stage = T.button(
            "▶ 开始扫描 {}×{}".format(SCAN_ROWS, SCAN_COLS),
            height=58,
            color=T.ACCENT,
            bg="rgba(123,92,214,0.12)",
            size=17,
            on_click=self._toggle_scan,
        )
        self.btn_stage.setMinimumWidth(240)
        self._scanning = False
        self.btn_stage.setToolTip(
            "台面 S 形扫描：{} 行 × {} 列共 {} 点，步距 {}mm（一帧盖 {}×{} 小格）。"
            "点一下开始，再点一下停止。".format(
                SCAN_ROWS,
                SCAN_COLS,
                SCAN_ROWS * SCAN_COLS,
                SCAN_PITCH_MM,
                CELLS_PER_FRAME,
                CELLS_PER_FRAME,
            )
        )
        r1.addWidget(self.btn_stage)
        r1.addStretch()
        a.addLayout(r1)

        r2 = QHBoxLayout()
        r2.setSpacing(6)
        self.btn_preview_raw = T.button(
            "实时预览", height=48, color=INK_SUB, on_click=lambda: self.app.scan("preview_raw")
        )
        self.btn_preview_raw.setToolTip(
            "只看画面、不跑识别（不占 NPU，画面更流畅）：对焦、调光、找位置时用这个"
        )
        self.btn_preview = T.button(
            "识别预览", height=48, color=INK_SUB, on_click=lambda: self.app.scan("preview")
        )
        self.btn_preview.setToolTip(
            "实时识别：画面直接叠框（不存图、不计入扫描计数），用来先看清楚了再开扫"
        )
        self.btn_gallery = T.button(
            "文件仓库", height=48, color=INK_SUB, on_click=self.app.show_gallery
        )
        self.btn_export = T.button(
            "导出结果", height=48, color=INK_SUB, on_click=self.app.export_results
        )
        for b, w in (
            (self.btn_preview_raw, 110),
            (self.btn_preview, 110),
            (self.btn_gallery, 110),
            (self.btn_export, 110),
        ):
            b.setFixedWidth(w)
            r2.addWidget(b)
        r2.addStretch()
        a.addLayout(r2)
        a.addStretch()
        row.addLayout(a)

        # --- B. 手动控制：方向键 + 复位 ---
        b = QVBoxLayout()
        b.setSpacing(6)
        self._jog_step = JOG_STEPS[0]  # 默认 5mm 粗调
        self.lab_jog = section("手动点动（每步 {}mm）".format(self._jog_step))
        b.addWidget(self.lab_jog)

        dpad = QGridLayout()
        dpad.setSpacing(16)
        # 方向键放大到 78×58（用户反馈“点得不太好用”，之前 52×34 太细）
        self.btn_up = T.button(
            "↑", height=64, size=23, on_click=lambda: self.app.stage_move("Y", -self._jog_step)
        )
        self.btn_down = T.button(
            "↓", height=64, size=23, on_click=lambda: self.app.stage_move("Y", self._jog_step)
        )
        self.btn_left = T.button(
            "←", height=64, size=23, on_click=lambda: self.app.stage_move("X", -self._jog_step)
        )
        self.btn_right = T.button(
            "→", height=64, size=23, on_click=lambda: self.app.stage_move("X", self._jog_step)
        )
        self.btn_reset = T.button(
            "复位", height=64, color=INK_SUB, on_click=lambda: self.app.stage("reset")
        )
        self.btn_up.setToolTip("Y 向上（步长见「步长」按钮）")
        self.btn_down.setToolTip("Y 向下（步长见「步长」按钮）")
        self.btn_left.setToolTip("X 向左（步长见「步长」按钮）")
        self.btn_right.setToolTip("X 向右（步长见「步长」按钮）")
        self.btn_reset.setToolTip("把台子走回软件原点（不找限位，精确回零请用「回零 X/Y」）")
        for btn in (self.btn_up, self.btn_left, self.btn_reset, self.btn_right, self.btn_down):
            btn.setFixedSize(86, 64)
        dpad.addWidget(self.btn_up, 0, 1)
        dpad.addWidget(self.btn_left, 1, 0)
        dpad.addWidget(self.btn_reset, 1, 1)
        dpad.addWidget(self.btn_right, 1, 2)
        dpad.addWidget(self.btn_down, 2, 1)
        b.addLayout(dpad)

        r3 = QHBoxLayout()
        r3.setContentsMargins(0, 10, 0, 0)
        r3.setSpacing(10)
        self.btn_home_x = T.button(
            "回零 X", height=42, color=INK_SUB, on_click=lambda: self.app.stage("home_x")
        )
        self.btn_home_y = T.button(
            "回零 Y", height=42, color=INK_SUB, on_click=lambda: self.app.stage("home_y")
        )
        self.btn_zero = T.button(
            "设为零点", height=42, color=INK_SUB, on_click=lambda: self.app.stage("zero")
        )
        self.btn_home_x.setToolTip("X 轴压限位回零（最多走 30.5mm，约 20 秒）")
        self.btn_home_y.setToolTip("Y 轴压限位回零（最多走 30.5mm，约 20 秒）")
        self.btn_zero.setToolTip("不动电机，直接把当前位置当作第 1 行第 1 格")
        self.btn_step = T.button(
            "{}mm".format(self._jog_step),
            height=42,
            color=INK_SUB,
            on_click=self._cycle_jog_step,
        )
        self.btn_step.setToolTip("当前点动步长；点一下切换 5 → 1 → 0.5 → 0.1mm 循环")
        for btn in (self.btn_home_x, self.btn_home_y, self.btn_zero, self.btn_step):
            btn.setFixedWidth(86)
            r3.addWidget(btn)
        b.addLayout(r3)
        b.addStretch()
        row.addLayout(b)

        # --- C. 首次上手的操作提示（比空着好看，也确实有用） ---
        c = QVBoxLayout()
        c.setSpacing(3)
        c.addWidget(section("首次跑单顺序"))
        for line in (
            "① 物镜对到计数板第 1 格",
            "② 点「设为零点」",
            "③ 点「开始扫描 {}×{}」".format(SCAN_ROWS, SCAN_COLS),
            "④ 左栏进度到 {}/{}".format(SCAN_ROWS * SCAN_COLS, SCAN_ROWS * SCAN_COLS),
            "⑤ 点「导出结果」拿 zip（含全景图+CSV）",
        ):
            lb = QLabel(line)
            lb.setStyleSheet("font-size:12px; color:%s;" % INK_DIM)
            c.addWidget(lb)
        c.addStretch()
        row.addLayout(c)

        row.addStretch()
        p.body.addLayout(row)
        return p

    # ---------------- 状态刷新 ----------------
    def update_mode_ui(self):
        is_ir = self.app.mode == "ir"
        T.set_selected(self.btn_ir, is_ir)
        T.set_selected(self.btn_vis, not is_ir)

    def refresh_limits(self, limits=None):
        """限位状态：1=压住。数据来自 /api/stage/status 的 limits 字段，
        不再单独轮询 /api/stage/limit（少一路请求，板子 Flask 是单线程）。
        """
        if not limits:
            return
        self.card_limit.set(
            "X{} Y{}".format("压" if limits.get("x") else "—", "压" if limits.get("y") else "—")
        )

    def mousePressEvent(self, ev):  # noqa: N802
        # 点得下来吗？记下所有落在主页面上的按下事件
        # 临时探针：顺便记下这个点上的控件（排查完删）
        w = self.childAt(ev.position().toPoint())
        log(
            "click PAGE %d,%d child=%s"
            % (int(ev.position().x()), int(ev.position().y()), type(w).__name__ if w else "None")
        )
        super().mousePressEvent(ev)

    def refresh_status(self):
        # 心跳：每 10 秒写一行，判断事件循环/定时器是否还活着
        self._hb = getattr(self, "_hb", 0) + 1
        if self._hb % 10 == 0:
            log("hb eng=%s badge=%s" % (getattr(self, "_engine_running", None), self.badge.text()))
        s = parse_json(http_get("/api/status"))
        if s is None:
            self.badge.setText("服务未连接")
            self.badge.setObjectName(badge_css("stop"))
            self._restyle(self.badge)
            self.card_frame.set("—")
            return

        # 后端 mode 可能被 API 或上次扫描改过（例如远程切了荧光），这里同步界面状态，
        # 否则高亮停在「可见光」而实际在荧光，点「开始扫描」会带上错的 mode。
        # （2026-11-29：每次扫描都在 payload 里带 self.mode，不同步就会切错模型）
        bmode = s.get("mode")
        if bmode in ("vis", "ir") and bmode != self.app.mode:
            self.app.mode = bmode
            self.update_mode_ui()

        running = bool(s.get("running"))
        self._engine_running = running
        preview = bool(s.get("preview"))
        self._engine_preview = preview
        live = bool(s.get("live_infer"))
        if running and preview and live:
            text, state = "识别预览中", "prev"
        elif running and preview:
            text, state = "预览中", "prev"
        elif running:
            text, state = "扫描中", "run"
        else:
            text, state = "已停止", "stop"
        if self.badge.text() != text:
            self.badge.setText(text)
            self.badge.setObjectName(badge_css(state))
            self._restyle(self.badge)

        # 「开始扫描」永远可点：预览开着的时候用户直接点扫描是正常需求，
        # 后端 _stop_engine_for_stage() 会先把引擎停掉再开扫。
        # 预览中时两个预览按钮变成「■ 停止预览」并保持可点。
        # 2026-11-29 修：之前这里 setEnabled(not running)，一进预览两个按钮就点不动，
        # 界面上根本没有停止入口，只能远程 stop 或重启界面。
        for btn, idle_text in (
            (self.btn_preview, "识别预览"),
            (self.btn_preview_raw, "实时预览"),
        ):
            btn.setEnabled(True)
            btn.setText("■ 停止预览" if (running and preview) else idle_text)

        if running and preview and live:
            # 识别预览不落盘、不计入扫描计数，frames_done/total_det 会一直是旧值；
            # 这里改显示实时值，否则现场会以为「识别根本没生效」。
            self.card_frame.set(s.get("frames_done", 0))
            self.card_det.set(s.get("live_det", 0))
            self.card_infer.set(int(s.get("live_ms", 0)))
        else:
            self.card_frame.set(s.get("frames_done", 0))
            self.card_det.set(s.get("total_det", 0))
            self.card_infer.set(int(s.get("last_infer_ms", 0)))
        mode_name = "荧光" if s.get("mode", "vis") == "ir" else "可见光"
        if s.get("infer_enabled", True):
            self.lab_model.setText(f"{s.get('model', '—')} · {mode_name}")
        else:
            self.lab_model.setText("识别已关 · 导出全景交 PC 分析")
        self.lab_thr.setText("置信度 {} · 重叠 {}".format(s.get("conf", "—"), s.get("iou", "—")))

        # 首次同步拍摄参数：避免界面显示的 0.10 / 0.45 跟后端实际的 0.25 / 0.45 对不上
        if not self._params_synced:
            self._params_synced = True
            for edit, key in (
                (self.in_interval, "interval"),
                (self.in_conf, "conf"),
                (self.in_iou, "iou"),
            ):
                v = s.get(key)
                if v is not None:
                    edit.setText(str(v))

        if s.get("last_error"):
            self.err.setText("⚠ " + s["last_error"])
            self.err.show()
        else:
            self.err.hide()

        self.render_results(s.get("results", []))
        self.refresh_stage()

    def refresh_stage(self):
        sj = parse_json(http_get("/api/stage/status"))
        if not sj:
            return
        self.refresh_limits(sj.get("limits"))
        pm = sj.get("position_mm") or {}
        self.card_x.set("{:+.2f}".format(float(pm.get("x", 0.0))))
        self.card_y.set("{:+.2f}".format(float(pm.get("y", 0.0))))

        pr = sj.get("progress") or {}
        total = int(pr.get("total") or 0) or SCAN_COLS * SCAN_ROWS
        done = int(pr.get("done") or 0)
        failed = int(pr.get("failed") or 0)
        info = sj.get("scan_info") or {}
        cells = info.get("cells") or {}
        cur = pr.get("current") or None
        scanning = bool(sj.get("scanning"))
        self._scanning = scanning
        self._sync_scan_button()
        # 扫描中引擎被后端停掉（摄像头独占），取景窗改用「最近完成那一格」的图
        self._scan_cell_img = None
        if scanning and cells:
            done_keys = [k for k, v in cells.items() if not (v or {}).get("error")]
            if done_keys:
                self._scan_cell_img = "grid_{}.jpg".format(sorted(done_keys)[-1])

        self.grid.set_data(
            cells=cells,
            current=cur,
            scanning=scanning,
            cols=int(info.get("cols") or SCAN_COLS),
            rows=int(info.get("rows") or SCAN_ROWS),
        )
        self.bar.setRange(0, total)
        self.bar.setValue(min(done, total))
        self.lab_done.setText(str(done))
        self.lab_total.setText("/ {} 格".format(total))

        state = sj.get("scan_state") or ""
        label = {"scanning": "扫描中", "done": "已完成", "stopped": "已停止", "error": "出错"}.get(
            state, "未开始"
        )
        if failed:
            label += " · 失败 {}".format(failed)
        self.lab_scan_state.setText(label)

        if cur:
            self.lab_cell.setText("当前格 第 {} 行 第 {} 列".format(cur.get("row"), cur.get("col")))
        elif state == "done":
            self.lab_cell.setText("当前格 — 全板已完成")
        else:
            self.lab_cell.setText("当前格 —")

        det_sum = 0
        for rec in cells.values():
            det_sum += int(rec.get("det") or 0)
        self.lab_det_sum.setText("检出合计 {} 个".format(det_sum))

        if time.time() - self._warn_ts < 5.0:
            pass  # show_warn() 刚设的临时提示，留几秒再让常规逻辑接管
        elif sj.get("last_error"):
            self.warn.setText("⚠ 台面：" + sj["last_error"])
            self.warn.show()
        else:
            self.warn.hide()

    def show_warn(self, text, icon="⚠ "):
        """在提示条上显示一条临时提示（5 秒后由 refresh_stage 回收）。"""
        self._warn_ts = time.time()
        self.warn.setText(icon + text)
        self.warn.show()

    @staticmethod
    def _restyle(w):
        w.style().unpolish(w)
        w.style().polish(w)

    def refresh_frame(self):
        # 引擎没跑时 /api/frame 返回的是一张画了 NO FRAME 的合成图，
        # 铺到正方形取景窗里很难看；直接显示提示文字。
        if not getattr(self, "_engine_running", False):
            # 扫描中引擎被后端 _stop_engine_for_stage() 停掉了，但用户仍要看画面（用户要求
            # “扫描时要能用预览画面”）：capture_once 每格读帧后会立即更新 latest_frame，
            # 所以扫的时候刷 /api/frame 就有画面（比“上一格静态图”更即时）。
            if getattr(self, "_scanning", False):
                data = http_get("/api/frame?w=640")
                # NO FRAME 合成图很小（<4KB），别把它铺进取景窗
                if data and len(data) > 4096:
                    self._show_jpeg(data)
                    return
            # 拿不到新帧：退回“最近扫完那一格”的图（每格换一次）
            cur = getattr(self, "_scan_cell_img", None)
            if cur:
                if cur != getattr(self, "_scan_cell_shown", None):
                    data = http_get("/api/image?name=" + urllib.parse.quote(cur))
                    if data:
                        self._scan_cell_shown = cur
                        self._show_jpeg(data)
                return
            self._scan_cell_shown = None
            if getattr(self, "_has_frame", False):
                return  # 已经显示过画面：保留最后一张，别突然变回提示文字
            if self.video.text() != VIDEO_HINT:
                self.video.clear()
                self.video.setText(VIDEO_HINT)
            return
        # 引擎恢复运行：清掉扫描期缓存，否则下次扫描会直接显示一张陈图
        self._scan_cell_img = None
        self._scan_cell_shown = None
        # 取帧宽度降到 640：正方形取景窗最大也就 350 左右，1280 解码纯浪费 CPU
        data = http_get("/api/frame?w=640")
        if not data:
            return
        self._show_jpeg(data)

    def _show_jpeg(self, data):
        """把一段 JPEG 字节铺到正方形取景窗（实时帧和扫描格图共用）。"""
        img = QImage.fromData(data)  # 不传格式，自动识别 JPEG
        if img.isNull():
            return
        self._has_frame = True
        if self.video.text():
            self.video.clear()
        # 正方形取景窗：边长由**面板高度**决定（高度是竖向拉伸算出来的，不受宽度影响），
        # 再把面板最大宽度抑到同值 → 面板自己就是正方形，两侧不会留黑边。
        panel_h = self.video_panel.height()
        side = panel_h - 16 if panel_h > 160 else 320  # 减去面板上下内边距 8+8
        if side < 120:
            side = 320
        if self.video_panel.maximumWidth() != side + 16:
            self.video_panel.setMaximumWidth(side + 16)
        self.video.setPixmap(square_pixmap(QPixmap.fromImage(img), side))

    def render_results(self, results):
        self.results_empty.setVisible(not results)
        # 结果没变就不重建：原来每秒都把 16 张缩略图重新 HTTP 拉一遍＋重建 QLabel，
        # 板上白烧 CPU 还让点击发卡。只有列表（名称＋时间戳）变了才重画。
        sig = tuple((r.get("mark"), r.get("ts"), r.get("det")) for r in results[:16])
        if sig == getattr(self, "_results_sig", None):
            return
        self._results_sig = sig
        # 只清缩略图：index 0 永远留给 results_empty，最后一项留给 addStretch()
        # （原来从 0 开始 takeAt，会把 results_empty 一起摘掉→下一轮 setVisible 报
        #   RuntimeError: Internal C++ object (QLabel) already deleted）
        for i in range(self.results_box.count() - 2, 0, -1):
            item = self.results_box.takeAt(i)
            if item is None:
                continue
            w = item.widget()
            if w is not None:
                w.deleteLater()
        if not results:
            return
        # 缩略图缓存：同一张图只下载、缩放一次
        cache = getattr(self, "_thumb_cache", None)
        if cache is None:
            cache = self._thumb_cache = {}
        for r in results[:16]:
            pm = cache.get(r["mark"])
            if pm is None:
                data = http_get("/api/image?name=" + urllib.parse.quote(r["mark"]))
                if not data:
                    continue
                img = QImage.fromData(data)  # 不传格式，自动识别 JPEG
                if img.isNull():
                    continue
                pm = QPixmap.fromImage(img).scaled(
                    74, 74, Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
                if len(cache) > 48:
                    cache.clear()
                cache[r["mark"]] = pm
            lb = QLabel()
            lb.setPixmap(pm)
            lb.setStyleSheet(
                "background:%s; border:1px solid %s;"
                " border-radius:6px; padding:2px;" % (T.PANEL_HI, "rgba(255,255,255,0.10)")
            )
            lb.setToolTip("{} 检出 {}".format(r["ts"], r["det"]))
            self.results_box.insertWidget(self.results_box.count() - 1, lb)


class GalleryPage(QWidget):
    """文件仓库：左列表 + 右侧单张大图（原图 / 标注图切换）"""

    def __init__(self, app):
        super().__init__()
        self.app = app
        self._mode = "vis"
        self._show_mark = True
        self._current = None
        self.files = []

        self.setObjectName("root")
        self.setAttribute(Qt.WA_StyledBackground, True)
        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        left = panel(margins=(12, 10, 12, 10), spacing=8)
        left.setFixedWidth(232)
        L = left.body

        head = QHBoxLayout()
        head.setSpacing(6)
        title = QLabel("文件仓库")
        title.setObjectName("appTitle")
        title.setStyleSheet("font-size:17px; font-weight:700;")
        head.addWidget(title)
        head.addStretch()
        self.count = QLabel("—")
        self.count.setObjectName("hint")
        head.addWidget(self.count)
        L.addLayout(head)
        sub = QLabel("out/vis 或 out/ir，按时间倒序")
        sub.setObjectName("hint")
        L.addWidget(sub)

        self.list = QListWidget()
        self.list.itemClicked.connect(self.show_item)
        L.addWidget(self.list, 1)

        L.addWidget(section("光源"))
        m_row = QHBoxLayout()
        m_row.setSpacing(6)
        self.btn_gvis = T.seg(
            "可见光", height=34, on_click=lambda: self.app.set_gallery_mode("vis")
        )
        self.btn_gir = T.seg("荧光", height=34, on_click=lambda: self.app.set_gallery_mode("ir"))
        m_row.addWidget(self.btn_gvis)
        m_row.addWidget(self.btn_gir)
        L.addLayout(m_row)

        L.addWidget(section("显示"))
        d_row = QHBoxLayout()
        d_row.setSpacing(6)
        self.btn_mark = T.seg("标注图", height=34, on_click=lambda: self.set_display(True))
        self.btn_orig = T.seg("原图", height=34, on_click=lambda: self.set_display(False))
        d_row.addWidget(self.btn_mark)
        d_row.addWidget(self.btn_orig)
        L.addLayout(d_row)

        f_row = QHBoxLayout()
        f_row.setSpacing(6)
        self.btn_refresh = T.button("刷新", height=38, color=T.ACCENT, on_click=self.load_files)
        self.btn_exit = T.button(
            "返回主界面", height=38, color=INK_SUB, on_click=self.app.show_main
        )
        f_row.addWidget(self.btn_refresh)
        f_row.addWidget(self.btn_exit)
        L.addLayout(f_row)
        root.addWidget(left, 0)

        right = panel(margins=(8, 8, 8, 8), spacing=0)
        self.view = T.video_label("请选择左侧文件")
        right.body.addWidget(self.view, 1)
        root.addWidget(right, 1)

        self._refresh_buttons()

    # ---------------- 按钮状态 ----------------
    def _refresh_buttons(self):
        T.set_selected(self.btn_gvis, self._mode == "vis")
        T.set_selected(self.btn_gir, self._mode == "ir")
        T.set_selected(self.btn_mark, self._show_mark)
        T.set_selected(self.btn_orig, not self._show_mark)

    def set_display(self, show_mark):
        self._show_mark = show_mark
        self._refresh_buttons()
        self._render()

    # ---------------- 数据 ----------------
    def load_files(self, mode=None):
        self._mode = mode or self._mode
        self._refresh_buttons()
        data = http_get("/api/gallery?mode=" + self._mode)
        files = (parse_json(data) or {}).get("files", [])
        if not files:
            self.count.setText("获取失败" if data is None else "共 0 张")
            self.files = []
            self.list.clear()
            return
        self.files = files
        self.list.clear()
        for f in self.files:
            self.list.addItem(QListWidgetItem(f))
        self.count.setText("共 {} 张".format(len(self.files)))
        self._render()

    def show_item(self, item):
        self._current = item.text()
        self._render()

    def _names(self):
        """由当前选中文件名推出 原图 / 标注图 两个名字"""
        name = self._current
        if not name:
            return None, None
        if name.endswith("_mark.jpg"):
            orig = name[: -len("_mark.jpg")] + ".jpg"
            mark = name
        elif name.endswith(".jpg"):
            orig = name
            mark = name[: -len(".jpg")] + "_mark.jpg"
        else:
            return name, name
        return orig, mark

    def _render(self):
        orig, mark = self._names()
        if orig is None:
            self.view.setPixmap(QPixmap())
            self.view.setText("请选择左侧文件")
            return
        target = mark if self._show_mark else orig
        if not target:
            return
        data = http_get("/api/image?name=" + urllib.parse.quote(target))
        if not data:
            self.view.setPixmap(QPixmap())
            self.view.setText("(无图)\n" + target)
            return
        img = QImage.fromData(data)  # 不传格式，自动识别 JPEG
        if img.isNull():
            self.view.setPixmap(QPixmap())
            self.view.setText("(加载失败)\n" + target)
            return
        self.view.setPixmap(
            QPixmap.fromImage(img).scaled(
                self.view.width(), self.view.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
        )
        self.view.setToolTip(target)


class TouchUI(QMainWindow):
    """主窗口：QStackedWidget 管理 主控制页 + 文件仓库页"""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("微塑料扫描 · 触摸屏控制")
        self.setStyleSheet(STYLE)
        geo = QApplication.primaryScreen().geometry()
        self.setGeometry(geo)
        self.setFixedSize(geo.width(), geo.height())
        self.showFullScreen()
        self.mode = "vis"
        self.stack = QStackedWidget()
        self.main_page = MainPage(self)
        self.gallery_page = GalleryPage(self)
        self.stack.addWidget(self.main_page)
        self.stack.addWidget(self.gallery_page)
        self.setCentralWidget(self.stack)
        self.t_status = QTimer(self)
        self.t_status.timeout.connect(self.main_page.refresh_status)
        self.t_status.start(1000)
        self.t_frame = QTimer(self)
        self.t_frame.timeout.connect(self.main_page.refresh_frame)
        self.t_frame.start(150)
        self.main_page.refresh_status()
        # ---- 临时探针（2026-11-29 排查“点了没反应”）：把点击落到的控件、
        # 窗口与按钮的真实几何写进日志，确认是不是坐标偏移 ----
        QTimer.singleShot(1500, self._dump_geom)

    def _dump_geom(self):
        """临时：把窗口 / 关键按钮的几何打一行日志（排查完删）。"""
        mp = self.main_page
        g = QApplication.primaryScreen().geometry()
        parts = [
            "win={}x{}".format(self.width(), self.height()),
            "screen={}x{}".format(g.width(), g.height()),
        ]
        for name, w in (
            ("stage", mp.btn_stage),
            ("prev_raw", mp.btn_preview_raw),
            ("prev", mp.btn_preview),
            ("gallery", mp.btn_gallery),
            ("right", mp.btn_right),
        ):
            r = w.geometry()
            p = w.mapTo(self, r.topLeft())
            parts.append(
                "{}=({},{},{},{})abs=({},{})en={}".format(
                    name, r.x(), r.y(), r.width(), r.height(), p.x(), p.y(), int(w.isEnabled())
                )
            )
        log("GEOM " + " ".join(parts))

    def scan(self, action):
        # 预览中再点任一预览按钮 = 停止预览（界面上唯一的停止入口）
        # 2026-11-29 修（关键）：判据必须是「引擎在跑 且 预览开着」。
        # 只看 preview 标志会被上次停止/扫描后残留的 True 骗到 —— 按钮上写着
        # 「实时预览」，实际发出去的是 stop，后端回「未在运行」，于是怎么点都没画面。
        mp = self.main_page
        in_preview = bool(
            getattr(mp, "_engine_running", False) and getattr(mp, "_engine_preview", False)
        )
        if action in ("preview", "preview_raw") and in_preview:
            action = "stop"
        is_preview = action in ("preview", "preview_raw")
        payload = {"action": "start" if is_preview else action}
        if is_preview or action == "start":
            payload["preview"] = is_preview
            # 只有「识别预览」带推理（只出框、不存图）；「实时预览」纯画面不占用 NPU
            payload["live"] = action == "preview"
            payload["mode"] = self.mode
            try:
                payload["interval"] = float(self.main_page.in_interval.text())
                payload["conf"] = float(self.main_page.in_conf.text())
                payload["iou"] = float(self.main_page.in_iou.text())
            except ValueError:
                pass
        res = http_post("/api/scan", payload)
        if action == "stop":
            # 停止 = 连台面扫描一起停
            try:
                http_post("/api/stage/stop", {})
            except Exception:  # noqa: BLE001
                pass
        if not res.get("ok") and action != "stop":
            QMessageBox.warning(self, "提示", res.get("message", "操作失败"))
        self.main_page.refresh_status()

    def stage(self, action):
        """复位 / 回零 / 设零点 / 台面逐格扫描 / 停止扫描"""
        log("act stage %s" % action)
        if action == "scan":
            payload = {
                "action": "start",
                "cols": SCAN_COLS,
                "rows": SCAN_ROWS,
                "pitch_mm": SCAN_PITCH_MM,
                # 必须整轮重扫：后端默认 resume=True 会跳过已扫过的格，
                # 上一轮扫完后点按钮就“瞬间完成、一步不走”，看起来像没反应。
                "resume": False,
                # 到位后多等一会儿再拍：0.25s 太短，台面还在轻微回弹/
                # 相机缓冲里还是上一格的画面，拍出来是拖影或错位。
                "settle_s": SETTLE_S,
            }
            # 立刻给反馈，别让人以为没点着
            self.main_page.lab_cell.setText("正在启动整轮扫描…")
            QApplication.processEvents()
            if getattr(self.main_page, "_engine_running", False):
                # 预览/连拍占着相机，先停掉再开扫描（后端也会做，这里先做少等一轮）
                http_post("/api/scan", {"action": "stop"})
            # 后端启动扫描前要先停引擎（最多等 3s）+ 释放相机，默认 5s 超时太紧：
            # 一旦超时，界面弹「连接后端失败」而台面其实已经开始走了（点了像没反应）
            res = http_post("/api/stage/scan", payload, timeout=20)
        elif action == "stop":
            res = http_post("/api/stage/scan", {"action": "stop"}, timeout=15)
        elif action == "reset":
            res = http_post("/api/stage/reset", {})
        elif action in ("home_x", "home_y", "home_all"):
            # 回零最多走 30.5mm（约 16s）+ 退让，HTTP 超时要放宽，
            # 否则前端 5s 就报「连接后端失败」，其实固件还在走。
            axis = {"home_x": "X", "home_y": "Y"}.get(action)
            payload = {"all": True} if axis is None else {"axis": axis}
            self.main_page.lab_cell.setText("回零中…最多约 20 秒，请勿碰台面")
            QApplication.processEvents()
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                res = http_post("/api/stage/home", payload, timeout=45)
            finally:
                QApplication.restoreOverrideCursor()
        elif action == "zero":
            res = http_post("/api/stage/zero", {})
        else:
            return
        if not res.get("ok"):
            QMessageBox.warning(self, "载物台", res.get("message", "操作失败"))
        elif action in ("scan", "stop"):
            # 成功也要给反馈：原来只有出错才弹窗，正常启动时界面毫无变化，很像没点着
            self.main_page.show_warn(str(res.get("message") or ""), icon="▶ ")
        self.main_page.refresh_status()

    def stage_move(self, axis, mm):
        """手动点动：axis X/Y，mm 有符号。

        超时必须按距离给：http_post 默认只有 5 秒，不够时返回
        {"ok": False, "message": "连接后端失败"}，用户看到的就是“点了没反应”。
        现在后端点动走快档（默认 1.5mm/s，5mm≈3.3s），这里按同一速度算超时。
        """
        log("act move %s %+.2f" % (axis, mm))
        wait = max(8.0, abs(mm) / JOG_SPEED_MM_S + 6.0)
        res = http_post("/api/stage/move", {"axis": axis, "mm": mm}, timeout=int(wait))
        if not res.get("ok"):
            self.main_page.show_warn(str(res.get("message") or "移动失败"))
        self.main_page.refresh_status()

    def export_results(self):
        """一键导出：GET /api/export 拿 zip，存到 ~/exports；插了 U 盘顺带拷一份。

        与网页端「导出结果」同一个接口：后端会先重跑拼接再打包，
        16 格大约几秒到十几秒，所以超时给 120s 并显示等待光标。
        """
        log("act export")
        self.main_page.lab_cell.setText("正在打包结果…（含重新拼接，请稍候）")
        QApplication.processEvents()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            with urllib.request.urlopen(BASE + "/api/export?what=result", timeout=120) as r:
                data = r.read()
                cd = r.headers.get("Content-Disposition", "")
                stitch = r.headers.get("X-Stitch", "")
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:200]
            except Exception:  # noqa: BLE001
                pass
            QMessageBox.warning(self, "导出结果", detail or "导出失败：HTTP {}".format(e.code))
            return
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(
                self, "导出结果", "导出失败：{}\n先跑一次扫描再导出；后端没启动也会这样。".format(e)
            )
            return
        finally:
            QApplication.restoreOverrideCursor()
        m = re.search(r'filename="?([^";]+)"?', cd)
        fname = m.group(1) if m else "microparticle_{}.zip".format(time.strftime("%Y%m%d_%H%M%S"))
        dest = os.path.expanduser("~/exports")
        try:
            os.makedirs(dest, exist_ok=True)
            path = os.path.join(dest, fname)
            with open(path, "wb") as f:
                f.write(data)
        except OSError as e:
            QMessageBox.warning(self, "导出结果", "保存失败：{}".format(e))
            return
        msg = "已保存：{}\n大小：{:.0f} KB".format(path, len(data) / 1024.0)
        if stitch == "fail":
            msg += "\n⚠ 拼接失败：包里没有全景图，详见包内「拼接失败.txt」"
        usb = self._find_usb_dir()
        if usb:
            try:
                shutil.copy2(path, os.path.join(usb, fname))
                msg += "\n已拷贝到 U 盘：{}".format(usb)
            except OSError as e:
                msg += "\nU 盘拷贝失败：{}".format(e)
        QMessageBox.information(self, "导出结果", msg)
        self.main_page.refresh_status()

    @staticmethod
    def _find_usb_dir():
        """找已挂载且可写的 U 盘目录（/media、/mnt 下第一/二层）。

        找不到返回 None——导出仍然成功，只是不拷 U 盘。
        """
        for base in ("/media", "/mnt"):
            try:
                entries = sorted(os.listdir(base))
            except OSError:
                continue
            for name in entries:
                p = os.path.join(base, name)
                try:
                    if os.path.isdir(p) and os.access(p, os.W_OK):
                        return p
                except OSError:
                    continue
                try:
                    subs = sorted(os.listdir(p))
                except OSError:
                    continue
                for sub in subs:
                    q = os.path.join(p, sub)
                    try:
                        if os.path.isdir(q) and os.access(q, os.W_OK):
                            return q
                    except OSError:
                        continue
        return None

    def mousePressEvent(self, ev):  # noqa: N802
        # 落在根窗口（而不是页面）上的按下也要记——区分「事件根本没进来」和
        # 「进来了但被别的控件吃掉了」
        log("click ROOT %d,%d" % (int(ev.position().x()), int(ev.position().y())))
        super().mousePressEvent(ev)

    def estop(self):
        """急停：立即停台面 + 停拍照"""
        try:
            http_post("/api/stage/stop", {})
        except Exception:  # noqa: BLE001
            pass
        try:
            http_post("/api/scan", {"action": "stop"})
        except Exception:  # noqa: BLE001
            pass
        self.main_page.refresh_status()

    def set_mode(self, mode):
        # 必须落到后端（/api/mode）：只在本地改的话，下一秒 refresh_status 用后端
        # mode 覆盖回来 —— 表现就是“点荧光没反应”，而且开扫会带错模型。
        res = http_post("/api/mode", {"mode": mode}, timeout=10)
        if res.get("ok"):
            self.mode = mode
        elif res.get("message"):
            self.main_page.show_warn(str(res["message"]))
        self.main_page.update_mode_ui()

    def show_gallery(self):
        self.gallery_page.load_files(self.mode)
        self.stack.setCurrentWidget(self.gallery_page)

    def show_main(self):
        self.stack.setCurrentWidget(self.main_page)

    def quit_app(self):
        QApplication.quit()

    def min_app(self):
        self.showMinimized()

    def set_gallery_mode(self, mode):
        self.gallery_page.load_files(mode)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    ui = TouchUI()
    sys.exit(app.exec())
