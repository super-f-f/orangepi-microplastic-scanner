# -*- coding: utf-8 -*-
"""离屏渲染 touch_ui 界面，输出 PNG，用来快速检查配色和布局。

不需要硬件、不需要后端服务，Windows / Linux 都能跑：
    python tools/preview_ui.py            # 输出 preview_main.png / preview_gallery.png
    python tools/preview_ui.py --empty    # 不灌演示数据，看「刚开机」的样子

用途：改完界面先在这里看一眼，别每次都搬板子。
注意：这里只是「静态样子」，按钮点了不会有反应（用的是假 app 对象）。
"""

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", 'C:/Desktop/gongke/orangepi_2026_0803/01_程序与模型/webapp'))

import touch_ui  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402


class _FakeApp:
    """冒充 TouchUI：只提供页面构造时用得到的方法，避免连后端。"""

    def __init__(self):
        self.mode = "vis"

    def set_mode(self, mode):
        self.mode = mode

    def show_gallery(self):
        pass

    def show_main(self):
        pass

    def min_app(self):
        pass

    def quit_app(self):
        pass

    def estop(self):
        pass

    def stage(self, action):
        pass

    def scan(self, action):
        pass

    def stage_move(self, axis, mm):
        pass

    def export_results(self):
        pass

    def set_gallery_mode(self, mode):
        pass


def _demo_cells():
    """造一份「扫到第 5 行中间」的进度：20 格已扫，其中 7 格有检出，1 格失败。"""
    cells = {}
    hits = {
        "r01c03": 2,
        "r01c07": 1,
        "r02c02": 5,
        "r02c08": 1,
        "r03c04": 3,
        "r04c06": 1,
        "r05c02": 4,
    }
    order = []
    for r in range(1, 9):
        cols = range(1, 9) if r % 2 == 1 else range(8, 0, -1)
        order.extend((r, c) for c in cols)
    for r, c in order[:22]:
        key = "r{:02d}c{:02d}".format(r, c)
        cells[key] = {
            "row": r,
            "col": c,
            "x_mm": (c - 1) * 2.5,
            "y_mm": (r - 1) * 2.5,
            "det": hits.get(key, 0),
            "ts": "2026-11-14 18:00:00",
        }
    cells["r04c04"] = {
        "row": 4,
        "col": 4,
        "det": 0,
        "error": "RuntimeError: 读帧失败，检查摄像头连接",
    }
    return cells


def _fake_view(pix_label, text):
    """给取景窗画一张假画面，避免预览里是一片黑看不出构图"""
    from PySide6.QtGui import QPixmap

    w = max(pix_label.width(), 640)
    h = max(pix_label.height(), 360)
    pm = QPixmap(w, h)
    pm.fill(QColor("#0a0d0e"))
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QColor("#243033"))
    for x in range(0, w, 40):
        p.drawLine(x, 0, x, h)
    for y in range(0, h, 40):
        p.drawLine(0, y, w, y)
    p.setPen(QColor("#5f6a6c"))
    f = QFont(pix_label.font())
    f.setPixelSize(15)
    p.setFont(f)
    p.drawText(pm.rect(), Qt.AlignCenter, text)
    p.end()
    pix_label.setPixmap(pm)


def main():
    empty = "--empty" in sys.argv
    app = QApplication(sys.argv)
    # Windows 预览机器上默认字体不含中文，会渲染成一格一格方块；
    # 板子上是 Noto Sans CJK，不受影响。直接加载字体文件最可靠。
    for fp in (
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/simhei.ttf",
    ):
        if not os.path.isfile(fp):
            continue
        fid = QFontDatabase.addApplicationFont(fp)
        fams = QFontDatabase.applicationFontFamilies(fid)
        if fams:
            app.setFont(QFont(fams[0], 10))
            print("预览字体:", fams[0])
            break
    app.setStyleSheet(touch_ui.STYLE)
    fake = _FakeApp()
    out = os.path.join(HERE, "..")

    main_page = touch_ui.MainPage(fake)
    main_page.resize(1280, 800)
    main_page.show()
    app.processEvents()

    if not empty:
        mp = main_page
        _fake_view(mp.video, "取景窗（离屏渲染，无摄像头）")
        cells = _demo_cells()
        done = len(cells)
        mp.grid.set_data(cells=cells, current={"row": 5, "col": 3, "key": "r05c03"})
        mp.bar.setRange(0, 64)
        mp.bar.setValue(done)
        mp.lab_done.setText(str(done))
        mp.lab_total.setText("/ 64 格")
        mp.lab_scan_state.setText("扫描中")
        mp.lab_cell.setText("当前格 第 5 行 第 3 列")
        mp.lab_det_sum.setText("检出合计 17 个")
        mp.badge.setText("扫描中")
        mp.badge.setObjectName("badgeRun")
        mp._restyle(mp.badge)
        mp.card_frame.set(22)
        mp.card_det.set(17)
        mp.card_infer.set(94)
        mp.card_x.set("+5.00")
        mp.card_y.set("+10.00")
        mp.card_limit.set("X— Y—")
        mp.lab_model.setText("vis_seg.om · 可见光")
        mp.lab_thr.setText("置信度 0.10 · 重叠 0.45")
        app.processEvents()

    p1 = os.path.join(out, "preview_main.png")
    main_page.grab().save(p1)
    print("已存", p1)

    gallery_page = touch_ui.GalleryPage(fake)
    gallery_page.resize(1280, 800)
    gallery_page.show()
    app.processEvents()
    if not empty:
        gallery_page.count.setText("共 128 张")
        for i in range(1, 25):
            gallery_page.list.addItem(
                "grid_r{:02d}_c{:02d}_mark.jpg".format((i - 1) // 8 + 1, (i - 1) % 8 + 1)
            )
        _fake_view(gallery_page.view, "大图预览区（点左侧文件后显示）")
        app.processEvents()
    p2 = os.path.join(out, "preview_gallery.png")
    gallery_page.grab().save(p2)
    print("已存", p2)


if __name__ == "__main__":
    main()
