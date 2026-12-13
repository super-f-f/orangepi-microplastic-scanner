# -*- coding: utf-8 -*-
"""在板子（X11 :0）上抓一张全屏截图，用于远程确认触摸屏界面。

用法（板端）：
    DISPLAY=:0 XAUTHORITY=/home/HwHiAiUser/.Xauthority \
        /usr/local/miniconda3/bin/python3 grab_screen.py /tmp/screen.png

本机用法：
    python tools/pi_ssh.py --put tools/grab_screen.py:grab_screen.py
    python tools/pi_ssh.py 'cd ~/microscope_app && DISPLAY=:0 XAUTHORITY=$HOME/.Xauthority /usr/local/miniconda3/bin/python3 grab_screen.py /tmp/screen.png'
    python tools/pi_ssh.py --get /tmp/screen.png:board_screen.png
"""

import sys
import time

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication

out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/screen.png"
app = QGuiApplication([])
app.setAttribute(Qt.AA_DontUseNativeDialogs, True)
time.sleep(0.4)  # 等 X 把待绘制的窗口刷出来
screen = app.primaryScreen()
if screen is None:
    sys.exit("没有可用屏幕（DISPLAY 没设？）")
pix = screen.grabWindow(0)
ok = pix.save(out)
print("{} {} {}x{}".format("saved" if ok else "FAILED", out, pix.width(), pix.height()))
