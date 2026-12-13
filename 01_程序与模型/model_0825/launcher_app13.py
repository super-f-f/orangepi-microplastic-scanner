import os
import sys
import runpy

BASE = 'C:/Desktop/gongke/orangepi_2026_0803/01_程序与模型/model_0825'
os.chdir(BASE)
if BASE not in sys.path:
    sys.path.insert(0, BASE)

# 预热 torch/ultralytics：先加载其 DLL，避免 app_v13 先 import cv2 时
# 导致 torch\lib\c10.dll 初始化失败（WinError 1114）
import torch  # noqa: F401
import ultralytics  # noqa: F401

runpy.run_path(os.path.join(BASE, "app_v13.py"), run_name="__main__")
