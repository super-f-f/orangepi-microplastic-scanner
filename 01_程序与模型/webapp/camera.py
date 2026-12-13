# -*- coding: utf-8 -*-
"""摄像头接入层：USB 真摄像头 / Mock 图源（无摄像头开发/演示期用）"""

import glob
import os
import threading
import time

import cv2


class CaptureSource:
    """抓帧源抽象基类"""

    def read(self):
        raise NotImplementedError

    def open(self):
        return self

    def release(self):
        pass

    @property
    def name(self):
        return self.__class__.__name__


class UsbCamera(CaptureSource):
    """USB UVC 免驱摄像头（read 带 watchdog：卡死自动重建自愈）"""

    def __init__(self, index=0, width=1280, height=720, read_timeout=2.0):
        self.index = int(index)
        self.width = width
        self.height = height
        self.read_timeout = read_timeout
        self.cap = None

    def open(self):
        self.cap = cv2.VideoCapture(self.index)
        if not self.cap.isOpened():
            raise RuntimeError("无法打开摄像头 index={}".format(self.index))
        # 必须先要 MJPG 再设宽高：UVC 高分辨率下 OpenCV 默认协商 YUYV，
        # 2592x1944 的 YUYV 一帧就 15MB，USB2(480Mbps) 直接被拒，
        # 表现就是「读帧失败」（2026-11-29 实测：不设 fourcc 拉 2592 必失败）。
        # 同一条 USB2 链路上 MJPG 2592x1944 能稳定 18fps（ffmpeg 实测）。
        fourcc = os.environ.get("CAM_FOURCC", "MJPG").strip()
        if len(fourcc) == 4:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        # 缓冲别攒帧：高分辨率下队列会让画面滞后几百毫秒
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        aw = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        ah = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (aw, ah) != (self.width, self.height):
            # 静默回落是真存在的坑：相机被旧进程占着时 set 分辨率会失败，
            # 但 isOpened() 仍为真 —— 程序跑在 720p 却毫无提示，白跑一整轮
            # （2026-11-29 实测到过）。重开一次再试，仍不行就报错，不降级。
            print(
                "[camera] 警告：请求 {}x{} 实际 {}x{}，重试一次".format(
                    self.width, self.height, aw, ah
                )
            )
            self.cap.release()
            self.cap = cv2.VideoCapture(self.index)
            if len(fourcc) == 4:
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            aw = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            ah = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if (aw, ah) != (self.width, self.height):
                self.cap.release()
                self.cap = None
                raise RuntimeError(
                    "[camera] 采集分辨率没生效：请求 {}x{}，实际 {}x{}"
                    "（相机是否被其他进程占着？）".format(self.width, self.height, aw, ah)
                )
        print("[camera] 采集 {}x{} (fourcc={})".format(aw, ah, fourcc))
        return self

    def _read_once(self):
        """带 watchdog 的读帧：read 卡死超过 read_timeout 则重建摄像头"""
        cap = self.cap  # 取到局部变量：下面在子线程里用，避免中途被置 None
        if cap is None:
            return None
        result = {}

        def _do():
            try:
                result["ok"], result["frame"] = cap.read()
            except Exception as e:  # noqa: BLE001
                result["err"] = e

        t = threading.Thread(target=_do, daemon=True)
        t.start()
        t.join(self.read_timeout)
        if t.is_alive():
            # read 卡死：释放摄像头，让 read() 下次自动重连
            try:
                cap.release()
            except Exception:  # noqa: BLE001
                pass
            self.cap = None
            return None
        if "err" in result:
            return None
        return result.get("frame") if result.get("ok") else None

    def read(self):
        if self.cap is None:
            # 上次 read 卡死已释放 → 自动重连
            try:
                self.open()
            except Exception:  # noqa: BLE001
                return None
        return self._read_once()

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    @property
    def name(self):
        return "USB摄像头[{}]".format(self.index)


class MockCamera(CaptureSource):
    """Mock 图源：循环读取本地图片目录模拟摄像头（开发/演示用）"""

    def __init__(self, folder):
        self.folder = folder
        self.files = []
        self._idx = 0

    def open(self):
        self.files = []  # 重开时重建列表（否则每次 open 都会重复追加）
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            self.files += sorted(glob.glob(os.path.join(self.folder, ext)))
        if not self.files:
            raise RuntimeError("Mock 图源目录无图片: {}".format(self.folder))
        return self

    def read(self):
        if not self.files:
            return None
        path = self.files[self._idx % len(self.files)]
        self._idx += 1
        img = cv2.imread(path)
        if img is None:
            return None
        time.sleep(0.3)  # 模拟摄像头帧率节奏
        return img

    def release(self):
        pass

    @property
    def name(self):
        return "Mock图源[{}]".format(self.folder)


def create_camera(source, width=None, height=None):
    """工厂：source 为数字 → USB；为路径 → Mock 图源。

    分辨率优先级：参数 > 环境变量 CAM_W/CAM_H > 默认 1280x720。
    相机实际支持 3840x2160 / 2592x1944 / 1920x1080 等（v4l2-ctl --list-formats-ext），
    但程序从 2026 年至今一直写死 1280x720 —— 100μm 颗粒只有 12px，
    卡在模型「<20px 不敏感」门槛下。拉高分辨率不改变拍摄范围（镜头放大率不变），
    只是同一颗颗粒落到更多像素上（2592 宽时约 25px）。
    """
    s = str(source)
    if s.isdigit():
        w = int(width or os.environ.get("CAM_W", 1280))
        h = int(height or os.environ.get("CAM_H", 720))
        return UsbCamera(int(s), width=w, height=h)
    return MockCamera(s)
