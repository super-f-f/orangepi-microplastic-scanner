# -*- coding: utf-8 -*-
"""载物台控制器（真实串口版，STM32 uart_link 行协议）

接线：
    香橙派 /dev/ttyAMA0  115200 8N1  <──>  STM32 USART1（PA9/PA10）
    （香橙派 40pin pin8=TX → STM32 PA10；pin10=RX ← STM32 PA9；pin6=GND）

协议（见 stm32_firmware/uart_link/USER/main.c）：
    PING              -> PONG
    STATUS?           -> STATUS READY / STATUS BUSY
    POS?              -> POS x.xxx y.xxx（固件自己的绝对位置，单位 mm）
    MOVE X 2.5        -> OK MOVE，到位后单独回 DONE
    HOME X            -> OK HOME，压到限位回 HOME LIMIT，退让完回 HOME DONE
                         （走满 30.5mm 没压到限位 -> HOME FAIL）
    LIMIT?            -> LIMIT 0 1（1=触发，顺序 X Y）
    LIMENA 0|1        -> 限位总开关（回零必须为 1）
    LIMDIR 0|1        -> 0=限位在原点端（挡负方向，默认）/ 1=在远端
    STOP              -> OK STOP（回零中会额外回 HOME STOP）

速度：3200 脉冲/mm，6.4kHz -> 2 mm/s（跑 1mm ≈ 0.5s）

两个坐标系要分清：
    - 固件坐标：MOVE 是相对量累加，HOME 成功那一点 = 0。
    - 软件坐标（self._x/_y）：上位机自己记的 mm 位置，用于软限位和断点续扫。
      两者靠「先 HOME X + HOME Y 再扫描」对齐。

注意：/dev/ttyAMA0 不能和系统调试串口同时用，
     需要 sudo systemctl disable --now serial-getty@ttyAMA0.service
"""

import json
import os
import re
import select
import termios
import threading
import time

_SPEED_MM_S = 2.0  # 固件默认脉冲速度（未显式设速时的兜底假设）
_SPEED_MARGIN_S = 3.0  # 等到位额外余量
# 手动点动快档 / 扫描慢档（mm/s）。固件 SPEED 范围 0.02~5，掉电恢复 2.0。
# 点动 1.5：5mm 只要 3.3s（以前按 0.5mm/s 要 10s，触摸屏等到超时）；
# 扫描 0.5：慢速走位 + 停稳，减少丢步/拖影。都可用环境变量覆盖。
_JOG_SPEED_MM_S = min(5.0, max(0.02, float(os.environ.get("STAGE_JOG_SPEED", "1.5") or 1.5)))
_SCAN_SPEED_MM_S = min(5.0, max(0.02, float(os.environ.get("STAGE_SCAN_SPEED", "0.5") or 0.5)))
_HOME_SPEED_MM_S = 2.0  # 回零用快档：30.5mm≈15s，_HOME_TIMEOUT_S 的预算才成立
# Y 方向反转：换电机相序/换驱动器后物理方向可能整体反向。
# 设 STAGE_Y_INVERT=1 后，上层逻辑坐标不变（Y+ 仍=向下），只在发固件命令时翻符号。
_Y_INVERT = (os.environ.get("STAGE_Y_INVERT", "0") or "0").strip().lower() in ("1", "true", "yes", "on")
_HOME_TIMEOUT_S = 25.0  # 回零最长等待（30.5mm / 2mm/s ≈ 15s + 余量）

# 行程（与 FUPTA-B30 平台 30×30 mm 一致）。软限位只放行 [0, TRAVEL]
TRAVEL_X_MM = 30.0
TRAVEL_Y_MM = 30.0
_SOFT_MARGIN_MM = 0.05  # 软限位留一点余量，别和机械端硬碰
# 软下限：默认 -15mm（半个行程）。以前默认锁在 0，零点一旦没设好，
# 台子就只能往正方向走，用户看到的就是“Y 只有一个方向能动”。
# 扫描本身只用 0~15mm；需要收紧就设 STAGE_SOFT_MIN_MM=0。
SOFT_MIN_MM = float(os.environ.get("STAGE_SOFT_MIN_MM", "-15") or -15)
# 限位开关是否启用：本项目限位开关未接线（固件 LIMIT? 恒为 "0 0"），
# 而固件 LimitBlocked() 对限位信号是单次采样、不抗抖，偶发误判就回
# ERR LIMIT，表现为“某个方向永远走不动”。默认 0=关掉限位判定。
# 接好限位开关后设 STAGE_LIMIT_ENABLE=1 恢复保护。
_LIMIT_ENABLE = (os.environ.get("STAGE_LIMIT_ENABLE", "0") or "0").strip()
_SETTLE_S = 0.25  # 到位后停稳再拍，避免运动拖影


def _fd_of(fd):
    """拿到已打开的串口 fd；None 说明还没连上（调用点都在 _ensure() 之后）"""
    if fd is None:
        raise OSError("串口未打开")
    return fd


class StageController:
    """STM32 步进载物台控制（回零 / 软限位 / 8×8 逐格扫描拍照）"""

    def __init__(self, port=None, baudrate=115200, timeout_s=1.2):
        self.port = port or os.environ.get("STM32_PORT", "/dev/ttyAMA0")
        self.baudrate = baudrate
        self.timeout_s = timeout_s

        self._fd = None
        self._lock = threading.RLock()  # 状态（位置/busy/扫描）互斥
        self._io = threading.Lock()  # 串口写互斥

        self._busy = False
        self._x = 0.0  # 软件位置（HOME 成功点 = 0）
        self._y = 0.0
        self._last_error = ""
        self._last_command = ""
        self._connected = False
        self._origin_set = False
        self._fw_zero = None  # 固件坐标基准（zero() 时记录），用于闭环校正
        self._lim_ena_ts = 0.0  # 上次补发 LIMENA 的时间（见 move() 里的节流自愈）
        self._speed = None  # 最近一次确认的固件速度（None=未知，move 时会补发 SPEED）
        self._limits = (False, False)  # 最近一次 LIMIT? 的结果（缓存，不主动查）
        self._stop_motion = threading.Event()  # 急停/停止时让在途移动立刻退出

        self._scan_thread = None
        self._scan_stop = threading.Event()
        self._scan_state = "idle"  # idle / scanning / done / stopped / error
        self._scan_info = {}

    # ---------- 串口基础 ----------
    def _open(self):
        fd = os.open(self.port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        attrs = termios.tcgetattr(fd)
        cc = list(attrs[6])
        try:
            cc[termios.VMIN] = 0
        except Exception:
            pass
        try:
            cc[termios.VTIME] = 0
        except Exception:
            pass
        termios.tcsetattr(
            fd,
            termios.TCSANOW,
            [
                0,
                0,
                termios.CS8 | termios.CREAD | termios.CLOCAL,
                0,
                termios.B115200,
                termios.B115200,
                cc,
            ],
        )
        termios.tcflush(fd, termios.TCIOFLUSH)
        self._fd = fd
        self._drain(0.3)  # 冲掉开机横幅（STM32 上电会发几行）
        return fd

    def _ensure(self):
        if self._fd is None:
            try:
                self._open()
                self._connected = True
                self._last_error = ""
                self._config_limits()
            except Exception as e:  # noqa: BLE001
                self._connected = False
                self._last_error = "串口打开失败: {} ({})".format(type(e).__name__, e)
                raise
        return self._fd

    def _config_limits(self):
        """连上串口后立刻同步限位策略（调用方已持有 self._io）。

        为什么需要：限位开关没接线时，固件对限位是单次采样不抗抖，偶发一次
        误判就回 `ERR LIMIT`，看上去就是“Y 只能往一个方向走”。这里主动下发
        `LIMENA 0`，让固件不做限位拦截；走位安全由软件软限位 + 闭环校正负责。
        任何异常都吞掉：配置失败不应影响串口正常使用。
        """
        try:
            self._flush_input()
            self._write("LIMENA {}".format(_LIMIT_ENABLE))
            self._drain(0.2)
        except Exception:  # noqa: BLE001
            pass

    def _ensure_speed_locked(self, mm_s):
        """把固件速度设到 mm_s（调用方已持有 self._io）。

        失败不抛：沿用已知速度继续走，DONE 超时按实际速度算，
        最多慢一点，不会因此把一次移动判成失败。
        """
        mm_s = max(0.02, min(5.0, float(mm_s)))
        if self._speed == mm_s:
            return
        try:
            self._write("SPEED {:.3f}".format(mm_s))
            rep = self._await([b"OK SPEED", b"ERR"], 1.5)
            if b"OK SPEED" in rep:
                self._speed = mm_s
        except Exception:  # noqa: BLE001
            pass

    def set_speed(self, mm_s):
        """公开设速（回零用）。返回 (ok, msg)。"""
        want = max(0.02, min(5.0, float(mm_s)))
        with self._io:
            try:
                self._ensure()
                self._flush_input()
                self._ensure_speed_locked(want)
            except Exception as e:  # noqa: BLE001
                self._last_error = "串口异常: {}".format(e)
                return False, self._last_error
        if self._speed == want:
            return True, "速度 {:.2f} mm/s".format(self._speed)
        return False, self._last_error or "速度设置失败"

    def close(self):
        with self._lock:
            if self._fd is not None:
                try:
                    os.close(self._fd)
                except Exception:  # noqa: BLE001
                    pass
                self._fd = None
            self._connected = False

    def _drain(self, seconds):
        buf = b""
        deadline = time.time() + max(0.0, float(seconds))
        while time.time() < deadline:
            r, _, _ = select.select([_fd_of(self._fd)], [], [], 0.1)
            if r:
                try:
                    buf += os.read(_fd_of(self._fd), 256)
                except BlockingIOError:
                    pass
            else:
                time.sleep(0.01)
        return buf

    def _flush_input(self):
        """清掉串口接收缓冲里的残留字节。

        为什么必须做（2026-11-20 实测根因）：固件在移动被打断时会回
        OK STOP / LIMIT STOP / ERR LIMIT，这些字节当时没人读走，就留在内核
        串口缓冲里。下一条 MOVE 一发出，第一次 read 立刻读到上一轮的
        STOP/DONE，于是表现为「第一条命令必然失败、重试一次就成功」。
        用户看到的就是「Y 轴只能往一个方向走」「逐个扫描点不动」。

        用 tcflush 而不是 _drain：tcflush 不耗时间，_drain 至少阻塞一次
        select（~100ms），16 个扫描点里每点要调 1~2 次，累计很可观。
        """
        fd = _fd_of(self._fd)
        if fd is None:
            return
        try:
            termios.tcflush(fd, termios.TCIFLUSH)
        except Exception:  # noqa: BLE001
            self._drain(0.05)

    def _await(self, markers, timeout):
        """读串口直到出现任一 marker 或超时"""
        buf = b""
        deadline = time.time() + max(0.0, float(timeout))
        while time.time() < deadline:
            r, _, _ = select.select([_fd_of(self._fd)], [], [], 0.1)
            if r:
                try:
                    buf += os.read(_fd_of(self._fd), 256)
                except BlockingIOError:
                    pass
                for m in markers:
                    if m in buf:
                        return buf
        return buf

    def _write(self, text):
        os.write(_fd_of(self._fd), text.encode() + b"\r\n")

    # ---------- 命令：链路 ----------
    def ping(self):
        with self._io:
            try:
                self._ensure()
                self._write("PING")
            except Exception as e:  # noqa: BLE001
                self._last_error = "串口异常: {}".format(e)
                return False, self._last_error
            rep = self._await([b"PONG"], 2.0)
        ok = b"PONG" in rep
        if ok:
            self._last_error = ""
            self._connected = True
        else:
            self._connected = False
            self._last_error = "STM32 无回应: {!r}".format(rep)
        return ok, ("链路正常" if ok else self._last_error)

    def status_fw(self):
        with self._io:
            try:
                self._ensure()
                self._write("STATUS?")
            except Exception as e:  # noqa: BLE001
                return False, "串口异常: {}".format(e)
            rep = self._await([b"STATUS"], 1.5)
        return (b"STATUS" in rep), rep

    def pos_fw(self):
        """直接问固件（绝对位置）。返回 (x, y) 或 None"""
        with self._io:
            try:
                self._ensure()
                self._write("POS?")
            except Exception:  # noqa: BLE001
                return None
            rep = self._await([b"POS"], 1.5)
        m = re.search(rb"POS\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)", rep)
        if not m:
            return None
        return float(m.group(1)), float(m.group(2))

    # ---------- 命令：限位 ----------
    def limit(self):
        """读限位状态。返回 (x_triggered, y_triggered) 或 None（失败）。

        注意：限位触发 = 1。用来判断 HOME 前开关极性/接线是否正确，
        也可以直接用手挡住开关看返回是否从 0 变 1。
        """
        with self._io:
            try:
                self._ensure()
                self._write("LIMIT?")
            except Exception as e:  # noqa: BLE001
                self._last_error = "串口异常: {}".format(e)
                return None
            rep = self._await([b"LIMIT"], 1.5)
        m = re.search(rb"LIMIT\s+([01])\s+([01])", rep)
        if not m:
            self._last_error = "限位读取失败: {!r}".format(rep)
            return None
        val = (m.group(1) == b"1", m.group(2) == b"1")
        with self._lock:
            self._limits = val
        return val

    def limit_enable(self, on=True):
        with self._io:
            try:
                self._ensure()
                self._write("LIMENA {}".format(1 if on else 0))
            except Exception as e:  # noqa: BLE001
                return False, "串口异常: {}".format(e)
            rep = self._await([b"OK LIMENA", b"ERR"], 1.5)
        return (b"OK LIMENA" in rep), rep

    def limit_dir(self, far_side=False):
        """far_side=False：限位在原点端挡负方向（默认）；True：在远端挡正方向"""
        with self._io:
            try:
                self._ensure()
                self._write("LIMDIR {}".format(1 if far_side else 0))
            except Exception as e:  # noqa: BLE001
                return False, "串口异常: {}".format(e)
            rep = self._await([b"OK LIMDIR", b"ERR"], 1.5)
        return (b"OK LIMDIR" in rep), rep

    # ---------- 命令：回零 ----------
    def home(self, axis="X", wait=True):
        """靠限位回零。成功时该轴软件坐标归 0，并标记已建原点。

        固件流程：朝限位端走满 30.5mm -> HOME LIMIT -> 退让 0.3mm -> HOME DONE
        失败：走完没压到限位 -> HOME FAIL（限位没接/极性反），不会瞎猜原点。
        """
        axis = "X" if str(axis).upper().startswith("X") else "Y"
        if axis == "Y" and _Y_INVERT:
            # HOME 的方向由固件写死，软件翻不了符号：反转时它会朝错误的一端
            # 走满 30.5mm，轻则 HOME FAIL，重则顶机械端头。直接拒绝并给出替代。
            return False, (
                "Y 方向已配置反转（STAGE_Y_INVERT=1），回零会走向错误的一端。"
                "请手动把台子摆到起点，再点「设为零点」"
            )
        with self._lock:
            if self._busy:
                return False, "载物台忙，请稍候"
            if self._scan_thread is not None and self._scan_thread.is_alive():
                return False, "扫描进行中，请先停止扫描再回零"
            self._stop_motion.clear()
            self._busy = True
        try:
            # 回零用快档：若之前扫描把速度留在 0.5，30.5mm 要走 61s，必超时
            self.set_speed(_HOME_SPEED_MM_S)
            with self._io:
                self._ensure()
                self._last_command = "HOME {}".format(axis)
                self._write(self._last_command)
            rep = self._await([b"OK HOME", b"ERR "], 2.0)
            if b"OK HOME" not in rep:
                self._last_error = "回零被拒绝: {!r}（固件是否已烧 HOME 版本？）".format(rep)
                return False, self._last_error
            if not wait:
                return True, "{} 轴回零已启动".format(axis)
            rep2 = self._await(
                [b"HOME DONE", b"HOME FAIL", b"HOME STOP", b"OK STOP"], _HOME_TIMEOUT_S
            )
            if b"HOME DONE" in rep2:
                with self._lock:
                    if axis == "X":
                        self._x = 0.0
                    else:
                        self._y = 0.0
                    self._origin_set = True
                    self._last_error = ""
                    self._fw_zero = None  # 回零后基准变了，必须重新设零点
                return True, "{} 轴回零完成（原点已建立）".format(axis)
            if b"HOME FAIL" in rep2:
                self._last_error = (
                    "{} 轴回零失败：走满行程没碰到限位，先查 LIMIT? 与 LIMDIR 极性"
                ).format(axis)
                return False, self._last_error
            if b"HOME STOP" in rep2 or b"OK STOP" in rep2:
                return False, "{} 轴回零被停止".format(axis)
            self._last_error = "{} 轴回零超时: {!r}".format(axis, rep2)
            return False, self._last_error
        except Exception as e:  # noqa: BLE001
            self._last_error = "回零异常: {}: {}".format(type(e).__name__, e)
            return False, self._last_error
        finally:
            with self._lock:
                self._busy = False

    def home_all(self):
        """先 X 后 Y 依次回零（触摸屏「回零」按钮用这个）"""
        msgs = []
        for axis in ("X", "Y"):
            if self._scan_stop.is_set():
                return False, "已停止"
            ok, msg = self.home(axis)
            msgs.append(msg)
            if not ok:
                return False, "；".join(msgs)
        return True, "；".join(msgs)

    def zero(self):
        """把软件坐标清零（不会让电机移动）。

        与 HOME 的区别：HOME 是电机去找限位建原点；zero 只是把"现在这里"
        当成 (0,0)，用于手动摆好样品后确认起点。

        会顺手记下固件坐标作为基准（pos_fw），之后 move() 每次都用 POS?
        校正软件坐标；否则只靠 `_x += mm` 累加，一次被拒/丢步就永久错开。
        """
        fp = self.pos_fw()
        with self._lock:
            self._x = 0.0
            self._y = 0.0
            self._origin_set = True
            self._last_error = ""
            self._fw_zero = fp
        warn = ""
        if fp is not None:
            half = TRAVEL_X_MM / 2.0
            bad = []
            if fp[0] < -half + 2.0:
                bad.append("X 轴")
            # 反转时逻辑负端对应固件正端，贴边判断也要跟着翻
            y_edge = fp[1] > half - 2.0 if _Y_INVERT else fp[1] < -half + 2.0
            if y_edge:
                bad.append("Y 轴")
            if bad:
                warn = (
                    "（注意：{} 贴着负限位，往负方向走不动。建议先点「回零」，"
                    "再用 0.1mm 步长往前挪约 1mm，最后重设零点）"
                ).format("、".join(bad))
        return True, "当前位置已置为原点 (0, 0)" + warn

    # ---------- 命令：移动 ----------
    def _check_travel(self, axis, target):
        """软限位：0 点允许（HOME/zero 就是 0），正端预留 0.05mm 余量。"""
        limit = TRAVEL_X_MM if axis == "X" else TRAVEL_Y_MM
        lo, hi = SOFT_MIN_MM, limit - _SOFT_MARGIN_MM
        if target < lo - 1e-6 or target > hi + 1e-6:
            return False, "{} 轴目标 {:.3f}mm 超出软限位 [{:.2f}, {:.2f}]".format(
                axis, target, lo, hi
            )
        return True, ""

    def move(self, axis, mm, wait=True):
        """单轴相对移动。axis: 'X'/'Y'，mm 有符号。wait=True 等到 DONE。

        软限位：目标位置（软件坐标 + mm）必须落在 [0, 行程] 内才下发。
        注意：固件先回 OK MOVE，到位后再单独回 DONE；
        n==0 时两行会一次性连发，所以这里用共享缓冲区同时匹配。
        """
        axis = "X" if str(axis).upper().startswith("X") else "Y"
        mm = float(mm)
        # Y 方向符号可配置：上层（按钮/扫描/软限位）统一用逻辑坐标，
        # 只在发固件命令这一处翻符号，其余逻辑全部不用动。
        mm_cmd = -mm if (axis == "Y" and _Y_INVERT) else mm
        with self._lock:
            if self._busy:
                return False, "载物台忙，请稍候"
            target = (self._x + mm) if axis == "X" else (self._y + mm)
            ok, msg = self._check_travel(axis, target)
            if not ok:
                return False, msg
            self._stop_motion.clear()
            self._busy = True
        try:
            with self._io:
                self._ensure()
                # 先清残留，否则会读到上一条命令的 OK STOP/LIMIT STOP/DONE
                self._flush_input()
                # 固件限位状态是 RAM 变量：MCU 断电（换驱动器线时非常常见）会恢复成
                # “限位使能=1”，而开关没接线 → 单方向被 ERR LIMIT 拦住，看上去就是
                # “Y 轴只能往一个方向走”。_ensure() 只在首次开串口时下发一次，所以这里
                # 每 5 秒补发一次，几毫秒开销换掉这个反复出现的坑。
                if _LIMIT_ENABLE == "0" and (time.time() - self._lim_ena_ts) > 5.0:
                    self._config_limits()
                    self._lim_ena_ts = time.time()
                    self._speed = None  # MCU 可能刚重启过，速度也当作未知，强制补发
                # 速度管理：手动点动走快档，扫描走慢档。固件掉电恢复 2.0，
                # 所以不能只在启动时设一次，这里按需补发并记住已确认值。
                desired = _SCAN_SPEED_MM_S if self._scan_state == "scanning" else _JOG_SPEED_MM_S
                self._ensure_speed_locked(desired)
                self._last_command = "MOVE {} {:+.3f}".format(axis, mm_cmd)
                self._write(self._last_command)
            # 阶段 1：等 OK MOVE（DONE 可能同帧到达）
            buf = b""
            deadline = time.time() + 1.5
            ok_seen = False
            bad = False
            while time.time() < deadline:
                if self._stop_motion.is_set():
                    self._drain(0.2)
                    return False, "移动被停止"
                if b"OK MOVE" in buf:
                    ok_seen = True
                    break
                if (
                    (b"ERR BUSY" in buf)
                    or (b"ERR AXIS" in buf)
                    or (b"ERR UNKNOWN" in buf)
                    or (b"ERR LIMIT" in buf)
                    or (b"OK STOP" in buf)
                ):
                    bad = True
                    break
                r, _, _ = select.select([_fd_of(self._fd)], [], [], 0.1)
                if r:
                    try:
                        buf += os.read(_fd_of(self._fd), 256)
                    except BlockingIOError:
                        pass
            if bad or not ok_seen:
                self._last_error = "移动被拒绝: {!r}".format(buf)
                return False, self._last_error
            # 阶段 2：等到位 DONE
            if wait:
                speed = self._speed or _SPEED_MM_S
                t = abs(mm) / speed + _SPEED_MARGIN_S
                deadline = time.time() + t
                while time.time() < deadline and b"DONE" not in buf:
                    if self._stop_motion.is_set():
                        self._drain(0.2)
                        return False, "移动被停止"
                    if (b"OK STOP" in buf) or (b"LIMIT STOP" in buf):
                        return False, "移动被停止（限位或急停）"
                    r, _, _ = select.select([_fd_of(self._fd)], [], [], 0.1)
                    if r:
                        try:
                            buf += os.read(_fd_of(self._fd), 256)
                        except BlockingIOError:
                            pass
                if b"DONE" not in buf:
                    if (b"OK STOP" in buf) or (b"LIMIT STOP" in buf):
                        return False, "移动被停止（限位或急停）"
                    return False, "等待到位超时: {!r}".format(buf)
                with self._lock:
                    if axis == "X":
                        self._x += mm
                    else:
                        self._y += mm
            self._last_error = ""
            return True, "已移动 {} {:+.3f} mm".format(axis, mm)
        finally:
            self._sync_from_fw()  # 串口锁已释放，用固件真值校正软件坐标
            with self._lock:
                self._busy = False

    def _sync_from_fw(self):
        """用固件真实位置校正软件坐标（消除丢步/被拒移动带来的永久漂移）。

        为什么必须有：软件坐标原先只靠 `_x += mm` 累加，只要有一次移动被固件
        拒绝（LIMIT STOP / ERR LIMIT）或丢步，软件和固件就永久错开；错开之后
        软限位形同虚设，扫描会在错误的位置拍照。固件 POS? 是唯一真值。

        基准：zero() 时记录 self._fw_zero，软件坐标 = 固件坐标 - _fw_zero。
        基准为 None（没设过零点，或当时串口没通）时什么都不做，退回累加行为。
        任何异常都吞掉：校正失败绝不能影响移动本身的结果。
        """
        try:
            if self._fw_zero is None:
                return
            fp = self.pos_fw()
            if fp is None:
                return
            with self._lock:
                self._x = fp[0] - self._fw_zero[0]
                dy = fp[1] - self._fw_zero[1]
                self._y = -dy if _Y_INVERT else dy
        except Exception:  # noqa: BLE001
            pass

    def goto(self, x=None, y=None, settle_s=_SETTLE_S):
        """走到软件坐标 (x, y)。先走大位移轴，减少空中时间。

        用于逐格扫描：每格都走绝对坐标，误差不会累积，
        断点续扫（从第 N 格接着扫）也就只是改一下起点。
        """
        with self._lock:
            cur_x, cur_y = self._x, self._y
        tx = cur_x if x is None else float(x)
        ty = cur_y if y is None else float(y)
        dx, dy = tx - cur_x, ty - cur_y
        if abs(dx) < 1e-4 and abs(dy) < 1e-4:
            return True, "已在该格"
        steps = []
        if abs(dx) >= abs(dy):
            steps = [("X", dx), ("Y", dy)]
        else:
            steps = [("Y", dy), ("X", dx)]
        for axis, d in steps:
            if abs(d) < 1e-4:
                continue
            ok, msg = self.move(axis, d)
            if not ok:
                # 串口偶尔还是会漏一点残留（固件异步打印），重试一次就够了。
                # 扫描时单点失败会拖垂整轮，这里兵一一道保险。
                time.sleep(0.15)
                ok, msg = self.move(axis, d)
            if not ok:
                return False, msg
        if settle_s:
            time.sleep(float(settle_s))
        return True, "已到 ({:.3f}, {:.3f})".format(tx, ty)

    def stop(self):
        """急停：立刻让电机停（扫描线程会在下一个检查点退出）"""
        self._stop_motion.set()
        with self._io:
            try:
                self._ensure()
                self._write("STOP")
                self._drain(0.5)
            except Exception:  # noqa: BLE001
                pass
        with self._lock:
            self._busy = False
        return True, "已停止"

    # ---------- 复位 ----------
    def reset_origin(self):
        """走回软件原点 (0,0)（原点 = HOME 成功点或 zero() 点）。

        注意：这是“回到记录的原点”，不重新找限位。
        没装限位时它不是开机动作——计数会因断电/手推/丢步与实物脱节，
        所以从未建立过原点（_origin_set=False）时直接拒绝，避免跑飞。
        """
        with self._lock:
            if self._scan_thread is not None and self._scan_thread.is_alive():
                return False, "扫描进行中，请先停止扫描再复位"
            if not self._origin_set:
                return False, (
                    "尚未建立原点：先把台子对到第 1 格再点「设为零点」，或先做一次回零（HOME）"
                )
            dx, dy = self._x, self._y
        msgs = []
        if abs(dx) > 1e-6:
            ok, msg = self.move("X", -dx)
            if not ok:
                return False, "复位失败: " + msg
            msgs.append(msg)
        if abs(dy) > 1e-6:
            ok, msg = self.move("Y", -dy)
            if not ok:
                return False, "复位失败: " + msg
            msgs.append(msg)
        with self._lock:
            self._x = 0.0
            self._y = 0.0
            self._origin_set = True
            self._last_error = ""
        if not msgs:
            return True, "已在原点，可直接开始扫描"
        return True, "已复位回到原点：" + "；".join(msgs)

    # ---------- 逐格扫描（走位 + 拍照回调 + 断点续扫） ----------
    def start_scan(
        self,
        cols=8,
        rows=8,
        pitch_mm=2.5,
        on_capture=None,
        session_file=None,
        resume=True,
        settle_s=_SETTLE_S,
        extra=None,
    ):
        """逐格扫描：走到每个扫描点 -> 停稳 -> 回调拍照 -> 记录 -> 下一点。

        注意语义：一个「点」不一定等于一个物理小格。镜头一帧盖住 2×2 小格时，
        调用方传 cols=rows=4、pitch_mm=5，于是 16 个点就把 8×8 板拍全了。
        这里只负责「走位置 + 回调」，不关心一个点里包几个小格；
        小格数由调用方通过 extra={"cells_per_frame": 2} 带进来存进 session。

        on_capture(row, col) -> dict|None
            由 app.py 传进来，内部调用 ScanEngine.capture_once 抓帧+推理+落盘，
            返回的 dict（det/areas/files...）会写进进度 JSON。
            注意 row/col 从 1 开始，与文件名 grid_r01_c01 对应。
        session_file
            断点续扫文件路径（JSON）。每扫完一格立刻原子写入，
            中途断电/急停后重新 start 会跳过已完成的格。
        resume
            False 表示忽略旧 JSON 清空重扫（覆盖当天结果时用）。

        坐标约定：格 (r, c) 的中心 = ((c-1)*pitch, (r-1)*pitch)，从原点向右/向下。
        """
        cols, rows, pitch = int(cols), int(rows), float(pitch_mm)
        if cols < 1 or rows < 1:
            return False, "行列数必须 ≥ 1"
        if pitch <= 0:
            return False, "行距必须 > 0"
        # 空间检查：整块板必须落在行程内（当前 4×4、5mm -> 15mm，够）
        need_x = (cols - 1) * pitch
        need_y = (rows - 1) * pitch
        if need_x > TRAVEL_X_MM - 2 * _SOFT_MARGIN_MM:
            return False, "列数×行距={:.2f}mm 超过 X 行程 {:.0f}mm".format(need_x, TRAVEL_X_MM)
        if need_y > TRAVEL_Y_MM - 2 * _SOFT_MARGIN_MM:
            return False, "行数×行距={:.2f}mm 超过 Y 行程 {:.0f}mm".format(need_y, TRAVEL_Y_MM)

        with self._lock:
            if self._scan_thread is not None and self._scan_thread.is_alive():
                return False, "扫描已在运行"
        try:
            self._ensure()
        except Exception:  # noqa: BLE001
            return False, self._last_error or "载物台未连接"

        total = cols * rows
        cells = {}
        if resume and session_file and os.path.isfile(session_file):
            try:
                with open(session_file, encoding="utf-8") as f:
                    old = json.load(f)
                if (
                    int(old.get("cols", 0)) == cols
                    and int(old.get("rows", 0)) == rows
                    and abs(float(old.get("pitch_mm", 0)) - pitch) < 1e-6
                ):
                    cells = old.get("cells") or {}
            except Exception:  # noqa: BLE001
                cells = {}

        self._scan_stop.clear()
        self._stop_motion.clear()
        self._scan_state = "scanning"
        self._scan_info = {
            "cols": cols,
            "rows": rows,
            "pitch_mm": pitch,
            "total": total,
            "done": len(cells),
            "failed": 0,
            "current": None,
            "cells": cells,
            "session_file": session_file or "",
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "capture": bool(on_capture),
        }
        if isinstance(extra, dict):
            # cells_per_frame / board_cells 等由 app.py 带进来，原样落进 session，
            # 后绡拼接、CSV 导出、README 都靠它还原「一个点包含几个小格」。
            self._scan_info.update(extra)
        self._scan_thread = threading.Thread(
            target=self._scan_worker,
            args=(cols, rows, pitch, on_capture, session_file, settle_s),
            daemon=True,
        )
        self._scan_thread.start()
        return True, "扫描开始：{} 行 × {} 列共 {} 个扫描点，步距 {:.2f} mm{}".format(
            rows, cols, total, pitch, "（已完成 {} 点，续扫）".format(len(cells)) if cells else ""
        )

    @staticmethod
    def cell_key(row, col):
        return "r{:02d}c{:02d}".format(int(row), int(col))

    def _save_session(self):
        info = self._scan_info
        path = info.get("session_file") or ""
        if not path:
            return
        try:
            d = os.path.dirname(os.path.abspath(path))
            if d:
                os.makedirs(d, exist_ok=True)
            tmp = path + ".tmp"
            payload = {
                **{k: info[k] for k in ("mode", "batch_id", "cells_per_frame", "board_cells") if k in info},
                "cols": info.get("cols"),
                "rows": info.get("rows"),
                "pitch_mm": info.get("pitch_mm"),
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "cells": info.get("cells") or {},
            }
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=1)
            os.replace(tmp, path)  # 原子替换，断电不会留半个文件
        except Exception as e:  # noqa: BLE001
            self._last_error = "进度文件写入失败: {}".format(e)

    def _scan_worker(self, cols, rows, pitch, on_capture, session_file, settle_s):
        try:
            for r in range(1, rows + 1):
                # S 形：偶数行从右往左扫，少走空程（8 列能省约 7×17.5mm）
                order = range(1, cols + 1) if (r % 2 == 1) else range(cols, 0, -1)
                for c in order:
                    if self._scan_stop.is_set():
                        self._scan_state = "stopped"
                        return
                    key = self.cell_key(r, c)
                    if key in (self._scan_info.get("cells") or {}):
                        continue  # 断点续扫：这一格已经拍过
                    self._scan_info["current"] = {"row": r, "col": c, "key": key}
                    tx = (c - 1) * pitch
                    ty = (r - 1) * pitch
                    ok, msg = self.goto(tx, ty, settle_s=settle_s)
                    if not ok:
                        if self._scan_stop.is_set():
                            self._scan_state = "stopped"
                        else:
                            self._scan_state = "error"
                            self._last_error = "第 {}-{} 格移动失败: {}".format(r, c, msg)
                        return
                    rec = {
                        "row": r,
                        "col": c,
                        "x_mm": round(tx, 3),
                        "y_mm": round(ty, 3),
                        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                    if on_capture is not None:
                        try:
                            info = on_capture(r, c) or {}
                            rec.update(info)
                        except Exception as e:  # noqa: BLE001
                            self._scan_info["failed"] += 1
                            rec["error"] = "{}: {}".format(type(e).__name__, e)
                    self._scan_info["cells"][key] = rec
                    self._scan_info["done"] = len(self._scan_info["cells"])
                    self._save_session()
            self._scan_info["current"] = None
            self._scan_state = "done"
        except Exception as e:  # noqa: BLE001
            self._scan_state = "error"
            self._last_error = "{}: {}".format(type(e).__name__, e)
        finally:
            try:
                self._save_session()
            except Exception:  # noqa: BLE001
                pass

    def stop_scan(self):
        self._scan_stop.set()
        self.stop()
        return True, "扫描已停止"

    # ---------- 状态 ----------
    def status(self):
        """注意：这里不主动查串口（触摸屏 1s 轮询一次，查串口会互相抢）。"""
        with self._lock:
            return {
                "connected": self._fd is not None,
                "busy": self._busy,
                "scanning": self._scan_state == "scanning",
                "scan_state": self._scan_state,
                "scan_info": self._scan_info,
                "progress": {
                    "done": int(self._scan_info.get("done", 0)),
                    "total": int(self._scan_info.get("total", 0)),
                    "failed": int(self._scan_info.get("failed", 0)),
                    "current": self._scan_info.get("current"),
                },
                "position_mm": {"x": round(self._x, 3), "y": round(self._y, 3)},
                "speed_mm_s": self._speed,
                "y_inverted": _Y_INVERT,
                "origin_set": self._origin_set,
                "limits": {"x": bool(self._limits[0]), "y": bool(self._limits[1])},
                "travel_mm": {"x": TRAVEL_X_MM, "y": TRAVEL_Y_MM},
                "last_error": self._last_error,
                "last_command": self._last_command,
                "port": self.port,
            }
