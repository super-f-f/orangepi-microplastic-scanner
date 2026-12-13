# -*- coding: utf-8 -*-
"""触摸屏界面主题：配色 / 全局 QSS / 三个通用控件。

设计原则（跟项目贴合，不做装饰性花样）：
1. 深色中性底 —— 实验室顶灯下不反光、不糊屏；
2. 只有一个强调色（雾青）+ 三个语义色（运行绿 / 警告琥珀 / 危险红），
   颜色只用来表达状态，不用来表达"好看"；
3. 信息分三层：顶栏（在哪、什么状态）→ 主体（看什么、改什么）→ 底部（动手）；
4. 触摸目标最小 40px，主操作 48px，急停全宽。

控件：
    StatCard   数据小卡（标题 + 值）
    FieldGrid  8×8 扫描进度网格（自绘，一眼看出哪格扫过 / 有检出 / 失败）
    seg        分段按钮（同组互斥，当前项高亮）
"""

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

# ---------------- 色板（浅紫 + 白）----------------
# 改版说明（2026-11-20）：原来用深色（实验室顶灯下不反光），但实际使用场景多是
# 室内补光/白天，深色反而显得脏且看不清。现在改成浅紫配白：底色微紫、
# 面板纯白、强调色用紫罗兰。层次靠白与浅紫的明度差区分，不靠描边。
BG = "#efe9fb"  # 窗口底（浅紫，比面板深一档才能分出层次）
PANEL = "#ffffff"  # 面板（纯白）
PANEL_HI = "#f0e9fd"  # 面板内层：卡片、输入框、网格底
LINE = "rgba(103,72,168,0.20)"
INK = "#2f2450"  # 主文字（深紫墨）
INK_SUB = "#6b5c8a"  # 次文字
INK_DIM = "#9c8fbb"  # 更弱（图例、单位）

ACCENT = "#7b5cd6"  # 唯一强调色：紫罗兰（主操作、当前选中）
OK = "#2f9e6b"  # 运行中
WARN = "#c9821f"  # 警告
DANGER = "#d4452f"  # 危险（急停 / 失败）

# 网格三态
CELL_TODO = "#dbccf6"
CELL_DONE = "#b9a4ec"
CELL_DET = "#8e6ce0"
CELL_FAIL = "#f3c8c0"
CELL_CUR = "#7b5cd6"

FONT_CN = (
    '"Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei", "WenQuanYi Micro Hei", sans-serif'
)
FONT_NUM = '"DejaVu Sans Mono", "Consolas", monospace'

QSS = """
QWidget {{
  color: {ink};
  font-family: {cn};
  font-size: 14px;
}}
#root {{ background: {bg}; }}

/* 面板 */
#panel, #panelTight, #card {{
  background: {panel};
  border: 1px solid {line};
  border-radius: 10px;
}}
/* 卡片：比面板深一档，一眼能看出"这是一块独立数据" */
#card {{
  background: {panel_hi};
  border: 1px solid rgba(103,72,168,0.14);
  border-radius: 8px;
}}
#head {{
  background: {panel};
  border: 1px solid {line};
  border-radius: 10px;
}}

/* 文字层级 */
#appTitle {{ font-size: 19px; font-weight: 700; color: {ink}; }}
#appSub   {{ font-size: 12px; color: {ink_dim}; }}
#secTitle {{
  font-size: 12px; font-weight: 700; color: {ink_sub};
  letter-spacing: 1px;
}}
#field {{ font-size: 12px; color: {ink_sub}; }}
#hint  {{ font-size: 11px; color: {ink_dim}; }}
#value {{ font-family: {num}; font-size: 17px; font-weight: 700; color: {ink}; }}
#valueSm {{ font-family: {num}; font-size: 14px; color: {ink}; }}
#cardTitle {{ font-size: 11px; color: {ink_dim}; }}
#cardValue {{ font-family: {num}; font-size: 18px; font-weight: 700; color: {ink}; }}
#cardUnit  {{ font-size: 11px; color: {ink_dim}; }}

/* 状态徽标（三种） */
#badgeStop {{
  background: rgba(107,92,138,0.10); color: {ink_sub};
  border: 1px solid rgba(107,92,138,0.28);
  border-radius: 8px; padding: 5px 12px; font-size: 13px; font-weight: 700;
}}
#badgeRun {{
  background: rgba(47,158,107,0.12); color: {ok};
  border: 1px solid rgba(47,158,107,0.40);
  border-radius: 8px; padding: 5px 12px; font-size: 13px; font-weight: 700;
}}
#badgePrev {{
  background: rgba(123,92,214,0.12); color: {accent};
  border: 1px solid rgba(123,92,214,0.40);
  border-radius: 8px; padding: 5px 12px; font-size: 13px; font-weight: 700;
}}

/* 取景窗：白底浅紫内层（深色底会把缩略图衬得发黑） */
#video {{
  background: #faf7ff;
  border: 1px solid {line};
  border-radius: 8px;
  color: {ink_dim}; font-size: 14px;
}}

/* 提示条（警告琥珀 / 错误红） */
#warn {{
  background: rgba(201,130,31,0.10);
  border: 1px solid rgba(201,130,31,0.35);
  border-radius: 8px; color: {warn};
  font-size: 12px; padding: 6px 10px;
}}
#err {{
  background: rgba(212,69,47,0.08);
  border: 1px solid rgba(212,69,47,0.35);
  border-radius: 8px; color: {danger};
  font-size: 12px; padding: 6px 10px;
}}

/* 输入 */
QLineEdit {{
  background: {panel_hi};
  border: 1px solid rgba(103,72,168,0.10);
  border-radius: 7px; padding: 3px 8px;
  font-family: {num}; font-size: 15px; color: {ink};
  selection-background-color: rgba(110,168,160,0.35);
}}
QLineEdit:focus {{ border: 1px solid {accent}; }}

/* 列表 */
QListWidget {{
  background: {panel_hi};
  border: 1px solid rgba(103,72,168,0.08);
  border-radius: 8px;
  font-size: 12px; color: {ink_sub};
  outline: none;
}}
QListWidget::item {{ padding: 6px 8px; border-radius: 6px; }}
QListWidget::item:selected {{ background: rgba(110,168,160,0.18); color: {accent}; }}

QScrollArea {{ background: transparent; border: none; }}
QAbstractScrollArea::corner {{ background: transparent; border: none; }}
#resultsInner, #thumbStrip {{ background: transparent; }}
QScrollBar:horizontal {{ background: transparent; height: 7px; }}
QScrollBar::handle:horizontal {{ background: rgba(103,72,168,0.18); border-radius: 3px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar:vertical {{ background: transparent; width: 7px; }}
QScrollBar::handle:vertical {{ background: rgba(103,72,168,0.18); border-radius: 3px; }}

/* 进度条 */
QProgressBar {{
  background: #ece5fa;
  border: 1px solid rgba(103,72,168,0.10);
  border-radius: 4px; text-align: center;
  color: transparent;
}}
QProgressBar::chunk {{ background: {accent}; border-radius: 3px; }}

/* 普通按钮：深色描边，按下变亮 */
QPushButton {{
  font-size: 14px; font-weight: 700;
  border-radius: 8px; padding: 4px 10px;
  border: 1px solid rgba(103,72,168,0.10);
  background: {panel_hi};
  color: {ink};
}}
QPushButton:pressed {{ background: rgba(110,168,160,0.22); border-color: {accent}; }}
QPushButton:disabled {{ color: {ink_dim}; background: rgba(103,72,168,0.03); }}
"""


def qss():
    """生成最终样式表（格式化一次，避免每次改色手抄）"""
    return QSS.format(
        bg=BG,
        panel=PANEL,
        panel_hi=PANEL_HI,
        line=LINE,
        ink=INK,
        ink_sub=INK_SUB,
        ink_dim=INK_DIM,
        accent=ACCENT,
        ok=OK,
        warn=WARN,
        danger=DANGER,
        cn=FONT_CN,
        num=FONT_NUM,
    )


STYLE = qss()  # 兼容旧引用（tools/preview_ui.py 用 touch_ui.STYLE）


# ---------------- 样式小工具 ----------------
def badge_css(state):
    """状态徽标：stop / run / prev"""
    return {"run": "badgeRun", "prev": "badgePrev"}.get(state, "badgeStop")


def btn_style(color=None, bg=None, height=None, radius=8, size=14, weight=700):
    """给按钮上色：color 文字色，bg 背景，均为 CSS 颜色或 None（用主题默认）"""
    css = [
        "QPushButton { font-size:%dpx; font-weight:%d; border-radius:%dpx;"
        " padding:4px 10px; border:1px solid rgba(103,72,168,0.10);" % (size, weight, radius)
    ]
    css.append("  background:%s;" % (bg or PANEL_HI))
    if color:
        css.append("  color:%s;" % color)
    if height:
        css.append("  min-height:%dpx;" % (height - 8))
    css.append("}")
    css.append(
        "QPushButton:pressed { background: rgba(110,168,160,0.22); border-color: %s; }" % ACCENT
    )
    css.append(
        "QPushButton:disabled { color: %s;"
        " background: rgba(103,72,168,0.03);"
        " border-color: rgba(103,72,168,0.05); }" % INK_DIM
    )
    return "\n".join(css)


def button(text, height=40, color=None, bg=None, size=14, on_click=None):
    b = QPushButton(text)
    b.setMinimumHeight(height)
    b.setCursor(Qt.PointingHandCursor)
    b.setStyleSheet(btn_style(color=color, bg=bg, size=size))
    if on_click is not None:
        b.clicked.connect(on_click)
    return b


def seg(text, height=34, on_click=None):
    """分段按钮：同组互斥，选中时用 set_selected(True) 点亮"""
    b = QPushButton(text)
    b.setMinimumHeight(height)
    b.setCursor(Qt.PointingHandCursor)
    if on_click is not None:
        b.clicked.connect(on_click)
    set_selected(b, False)
    return b


def set_selected(b, on):
    b.setStyleSheet(
        btn_style(color=ACCENT if on else INK_SUB, bg="rgba(110,168,160,0.18)" if on else PANEL_HI)
    )


def section(text):
    lb = QLabel(text)
    lb.setObjectName("secTitle")
    return lb


def field(text):
    lb = QLabel(text)
    lb.setObjectName("field")
    return lb


def hint(text=""):
    lb = QLabel(text)
    lb.setObjectName("hint")
    return lb


def panel(name="panel", margins=(12, 10, 12, 10), spacing=8):
    """带边框圆角的面板；内容加到 w.body"""
    w = QFrame()
    w.setObjectName(name)
    w.setAttribute(Qt.WA_StyledBackground, True)
    lay = QVBoxLayout(w)
    lay.setContentsMargins(*margins)
    lay.setSpacing(spacing)
    w.body = lay
    return w


def video_label(placeholder="点「实时预览」看画面"):
    lb = QLabel(placeholder)
    lb.setObjectName("video")
    lb.setAttribute(Qt.WA_StyledBackground, True)
    lb.setAlignment(Qt.AlignCenter)
    lb.setMinimumHeight(200)
    return lb


class StatCard(QFrame):
    """数据小卡：上标题（11px 暗）+ 下「数值 单位」一行。

    单位跟在数值右边而不是换行：右栏一行两个卡，纵向空间很紧。
    """

    def __init__(self, title, value="—", unit="", width=None, value_size=None):
        super().__init__()
        self.setObjectName("card")
        self.setAttribute(Qt.WA_StyledBackground, True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(9, 5, 9, 6)
        lay.setSpacing(1)
        self.title = QLabel(title)
        self.title.setObjectName("cardTitle")
        lay.addWidget(self.title)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        self.val = QLabel(value)
        self.val.setObjectName("cardValue")
        if value_size:
            # 文字型数值（如「X— Y—」）用 18px 会跳得太近，单独缩小
            self.val.setStyleSheet("font-size:%dpx; font-weight:700;" % value_size)
        self.unit = QLabel(unit)
        self.unit.setObjectName("cardUnit")
        row.addWidget(self.val)
        row.addWidget(self.unit, 0, Qt.AlignBottom)
        row.addStretch()
        lay.addLayout(row)
        if width:
            self.setFixedWidth(width)

    def set(self, value, unit=None):
        self.val.setText(str(value))
        if unit is not None and self.unit is not None:
            self.unit.setText(unit)


class FieldGrid(QWidget):
    """8×8 扫描进度网格。

    一行 8 格，格距 2.5mm 对应计数板。逐格扫描时这块是唯一的"全局进度"，
    比进度条信息量大：哪格扫过、哪格有检出、哪格失败，一眼看完。

    颜色：待扫=深灰 / 已扫无检出=深青 / 有检出=亮青（检出越多越亮）/ 失败=暗红
         当前格=雾青描边
    """

    def __init__(self, cols=8, rows=8, cell=18, gap=3, label_pad=16):
        super().__init__()
        self.cols, self.rows = cols, rows
        self.cell, self.gap, self.label_pad = cell, gap, label_pad
        self.cells = {}
        self.current = None
        self.scanning = False
        self.setFixedSize(self._w(), self._h())

    # ---- 尺寸计算 ----
    def _w(self):
        """控件宽度 = 行号留白 + 网格本身。

        必须固定宽度：交给布局拉伸会让绘制区比网格宽，右列被面板边框切掉。
        """
        return self.label_pad + self.cols * self.cell + (self.cols - 1) * self.gap

    def _h(self):
        return self.label_pad + self.rows * self.cell + (self.rows - 1) * self.gap + 1

    # ---- 数据 ----
    def set_data(self, cells=None, current=None, scanning=False, cols=None, rows=None):
        self.cells = cells or {}
        self.current = current or None
        self.scanning = bool(scanning)
        if cols and rows and (cols != self.cols or rows != self.rows):
            self.cols, self.rows = int(cols), int(rows)
            self.setFixedSize(self._w(), self._h())
        self.update()

    # ---- 绘制 ----
    def paintEvent(self, event):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.TextAntialiasing)

        f = QFont(self.font())
        f.setPixelSize(9)
        p.setFont(f)

        top = self.label_pad
        # 网格水平居中：面板宽度可能和网格宽度不一致（居中摆放比贴左好看）
        gw = self.cols * self.cell + (self.cols - 1) * self.gap
        left = self.label_pad + max(0, int((self.width() - self.label_pad - gw) / 2))

        # 行/列号（列号在上，行号在左），帮助对图定位
        p.setPen(QPen(QColor(INK_DIM)))
        for c in range(self.cols):
            x = left + c * (self.cell + self.gap)
            p.drawText(
                QRectF(x, 0, self.cell, self.label_pad - 2),
                Qt.AlignHCenter | Qt.AlignVCenter,
                str(c + 1),
            )
        for r in range(self.rows):
            y = top + r * (self.cell + self.gap)
            p.drawText(
                QRectF(0, y, self.label_pad - 3, self.cell),
                Qt.AlignRight | Qt.AlignVCenter,
                str(r + 1),
            )

        done_n = det_n = fail_n = 0
        for r in range(1, self.rows + 1):
            for c in range(1, self.cols + 1):
                key = "r{:02d}c{:02d}".format(r, c)
                rec = self.cells.get(key)
                is_cur = bool(
                    self.current
                    and self.current.get("key") == key
                    or (
                        self.current
                        and self.current.get("row") == r
                        and self.current.get("col") == c
                    )
                )
                if rec is None:
                    fill = QColor(CELL_TODO)
                elif "error" in rec:
                    fill = QColor(CELL_FAIL)
                    fail_n += 1
                else:
                    det = int(rec.get("det") or 0)
                    done_n += 1
                    if det > 0:
                        det_n += 1
                        # 检出越多越亮，但不超过强调色的亮度上限
                        k = min(det, 6) / 6.0
                        base = QColor(CELL_DONE)
                        hi = QColor(CELL_DET)
                        fill = QColor(
                            int(base.red() + (hi.red() - base.red()) * (0.45 + 0.55 * k)),
                            int(base.green() + (hi.green() - base.green()) * (0.45 + 0.55 * k)),
                            int(base.blue() + (hi.blue() - base.blue()) * (0.45 + 0.55 * k)),
                        )
                    else:
                        fill = QColor(CELL_DONE)

                x = left + (c - 1) * (self.cell + self.gap)
                y = top + (r - 1) * (self.cell + self.gap)
                rect = QRectF(x, y, self.cell, self.cell)
                path = QPainterPath()
                path.addRoundedRect(rect, 3, 3)
                p.fillPath(path, fill)

                if is_cur:
                    pen = QPen(QColor(CELL_CUR))
                    pen.setWidth(2)
                    p.setPen(pen)
                    p.setBrush(Qt.NoBrush)
                    p.drawPath(path)
                else:
                    p.setPen(QPen(QColor(255, 255, 255, 18)))
                    p.setBrush(Qt.NoBrush)
                    p.drawPath(path)

        del done_n, det_n, fail_n
        p.end()
