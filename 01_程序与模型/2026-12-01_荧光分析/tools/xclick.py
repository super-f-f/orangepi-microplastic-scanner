# -*- coding: utf-8 -*-
"""在板子（X11 :0）上合成一次鼠标左键点击，用于远程验证触摸界面按钮。

板子没装 xdotool，用 ctypes 直接调 libX11 + libXtst（XTest 扩展）。

用法（板端）：
    DISPLAY=:0 XAUTHORITY=/home/HwHiAiUser/.Xauthority \
        /usr/local/miniconda3/bin/python3 xclick.py 82 480
"""

import ctypes
import sys
import time

x11 = ctypes.CDLL("libX11.so.6")
xtst = ctypes.CDLL("libXtst.so.6")

x11.XOpenDisplay.restype = ctypes.c_void_p
x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
x11.XDefaultRootWindow.restype = ctypes.c_ulong
x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
x11.XWarpPointer.argtypes = [
    ctypes.c_void_p,
    ctypes.c_ulong,
    ctypes.c_ulong,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_uint,
    ctypes.c_uint,
    ctypes.c_int,
    ctypes.c_int,
]
x11.XFlush.argtypes = [ctypes.c_void_p]
xtst.XTestFakeButtonEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]

d = x11.XOpenDisplay(None)
if not d:
    sys.exit("打不开 DISPLAY（没设 DISPLAY/XAUTHORITY？）")

x, y = int(sys.argv[1]), int(sys.argv[2])
root = x11.XDefaultRootWindow(d)
x11.XWarpPointer(d, 0, root, 0, 0, 0, 0, x, y)
x11.XFlush(d)
time.sleep(0.15)
xtst.XTestFakeButtonEvent(d, 1, 1, 0)
x11.XFlush(d)
time.sleep(0.08)
xtst.XTestFakeButtonEvent(d, 1, 0, 0)
x11.XFlush(d)
time.sleep(0.05)
print("clicked {},{}".format(x, y))
