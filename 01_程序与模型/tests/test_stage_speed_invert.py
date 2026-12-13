# -*- coding: utf-8 -*-
"""速度管理 + Y 方向反转的离线单元测试 —— 不需要串口/硬件。

用「假固件」替掉 os.read/os.write/select.select：软件写出的每条命令都被
解析并立刻回应（OK SPEED / OK MOVE+DONE / POS ...），以此验证：
  1. 手动点动发快档 SPEED 1.5，扫描态发慢档 SPEED 0.5，同速不重复发；
  2. LIMENA 5 秒补发 tick 同时强制补发 SPEED（防 MCU 重启后速度漂移）；
  3. STAGE_Y_INVERT=1 时：MOVE Y 符号翻转、软件坐标仍按逻辑方向、
     软限位仍按逻辑坐标拦截、HOME Y 被拒绝；
  4. HOME 前先把速度设回快档 2.0（否则慢档下 30.5mm 必超时）。

运行（Windows / Linux 都能跑）：
    python -m unittest tests.test_stage_speed_invert -v
"""
import importlib
import os
import select as real_select
import sys
import threading
import types
import unittest
from unittest import mock

try:
    import termios  # noqa: F401
except ImportError:
    sys.modules['termios'] = types.ModuleType('termios')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'webapp'))

import stage_controller as sc  # noqa: E402


class FakeFirmware:
    """内存版固件：解析软件写来的命令，把应答塞进 rx 供软件 read。"""

    def __init__(self):
        self.rx = bytearray()      # 固件 -> 软件（待读字节）
        self.tx = []               # 软件 -> 固件（逐条命令）
        self.pos = [0.0, 0.0]      # 固件绝对坐标
        self.speed = 2.0           # 固件掉电默认值
        self.lock = threading.Lock()

    # --- 替身接口：os.write / os.read / select.select ---
    def write(self, fd, data):
        for line in data.decode().replace('\r', '').split('\n'):
            line = line.strip()
            if line:
                self._handle(line)
        return len(data)

    def read(self, fd, n):
        with self.lock:
            if not self.rx:
                raise BlockingIOError()
            out = bytes(self.rx[:n])
            del self.rx[:n]
            return out

    def select(self, r, w, x, t):
        return ([r[0]], [], []) if self.rx else ([], [], [])

    def reply(self, text):
        with self.lock:
            self.rx.extend((text + '\r\n').encode())

    def _handle(self, line):
        self.tx.append(line)
        if line == 'PING':
            self.reply('PONG')
        elif line.startswith('SPEED '):
            self.speed = float(line.split()[1])
            self.reply('OK SPEED {:.3f}'.format(self.speed))
        elif line.startswith('LIMENA'):
            self.reply('OK LIMENA')
        elif line.startswith('MOVE '):
            _, axis, mm = line.split()
            i = 0 if axis == 'X' else 1
            self.pos[i] += float(mm)
            self.reply('OK MOVE')
            self.reply('DONE')
        elif line == 'POS?':
            self.reply('POS {:.3f} {:.3f}'.format(*self.pos))
        elif line.startswith('HOME '):
            # 真固件：先回 OK HOME，走完行程才回 HOME DONE。
            # 不能同帧连发：home() 的第一次 _await 会把两行一起读走，
            # 第二次 _await 从空缓冲重新等，就永远等不到 DONE 了。
            self.reply('OK HOME')
            threading.Timer(0.15, lambda: self.reply('HOME DONE')).start()
        elif line == 'STOP':
            self.reply('OK STOP')
        elif line == 'STATUS?':
            self.reply('STATUS IDLE')
        elif line == 'LIMIT?':
            self.reply('LIMIT 0 0')
        else:
            self.reply('ERR UNKNOWN')


class SpeedInvertTest(unittest.TestCase):

    def setUp(self):
        self._old_env = os.environ.get('STAGE_Y_INVERT')
        os.environ.pop('STAGE_Y_INVERT', None)
        importlib.reload(sc)
        self.fw = FakeFirmware()
        # tcflush 直接清假固件的发送缓冲，避免 _drain 白等
        sys.modules['termios'].tcflush = lambda fd, q: self.fw.rx.clear()
        sys.modules['termios'].TCIFLUSH = 0
        # 注意：必须打在真 select/os 模块对象上，不能打在 sc.select 上——
        # importlib.reload(sc) 会重新 import 并把 sc.select 绑回真模块，补丁就丢了。
        self._patches = [
            mock.patch.object(real_select, 'select', self.fw.select),
            mock.patch.object(sc.os, 'read', self.fw.read),
            mock.patch.object(sc.os, 'write', self.fw.write),
        ]
        for p in self._patches:
            p.start()
        self.ctl = sc.StageController(port='fake')
        self.ctl._fd = 7            # 假 fd：_ensure 见非 None 就不开串口
        self.ctl._connected = True

    def tearDown(self):
        for p in self._patches:
            p.stop()
        if self._old_env is None:
            os.environ.pop('STAGE_Y_INVERT', None)
        else:
            os.environ['STAGE_Y_INVERT'] = self._old_env
        importlib.reload(sc)        # 恢复默认常量，别影响别的测试文件

    def _reload_inverted(self):
        os.environ['STAGE_Y_INVERT'] = '1'
        importlib.reload(sc)
        self.ctl = sc.StageController(port='fake')
        self.ctl._fd = 7
        self.ctl._connected = True

    # ---------- 速度管理 ----------
    def test_jog_sends_fast_speed(self):
        self.ctl.zero()
        ok, msg = self.ctl.move('X', 1.0)
        self.assertTrue(ok, msg)
        self.assertIn('SPEED 1.500', self.fw.tx)
        self.assertEqual(self.ctl._speed, 1.5)
        self.assertAlmostEqual(self.ctl._x, 1.0, places=3)

    def test_scan_state_uses_slow_speed(self):
        self.ctl.zero()
        self.ctl._scan_state = 'scanning'
        ok, msg = self.ctl.move('Y', 1.0)
        self.assertTrue(ok, msg)
        self.assertIn('SPEED 0.500', self.fw.tx)
        self.assertEqual(self.ctl._speed, 0.5)

    def test_same_speed_not_resent(self):
        self.ctl.zero()
        self.ctl.move('X', 1.0)
        self.fw.tx.clear()
        self.ctl._lim_ena_ts = __import__('time').time()  # 别触发 5s 补发
        ok, msg = self.ctl.move('X', 1.0)
        self.assertTrue(ok, msg)
        self.assertFalse(any(t.startswith('SPEED') for t in self.fw.tx))

    def test_limena_tick_forces_speed_resend(self):
        import time
        self.ctl.zero()
        self.ctl.move('X', 1.0)
        self.fw.tx.clear()
        self.ctl._lim_ena_ts = time.time() - 10  # 模拟距上次补发超过 5s
        ok, msg = self.ctl.move('X', 1.0)
        self.assertTrue(ok, msg)
        self.assertIn('LIMENA 0', self.fw.tx)
        self.assertIn('SPEED 1.500', self.fw.tx)  # MCU 可能重启过，强制补发

    def test_home_sets_fast_speed_first(self):
        ok, msg = self.ctl.home('X')
        self.assertTrue(ok, msg)
        self.assertIn('SPEED 2.000', self.fw.tx)
        self.assertLess(self.fw.tx.index('SPEED 2.000'), self.fw.tx.index('HOME X'))

    def test_status_exposes_speed_and_invert(self):
        st = self.ctl.status()
        self.assertIn('speed_mm_s', st)
        self.assertIn('y_inverted', st)
        self.assertFalse(st['y_inverted'])

    # ---------- Y 方向反转 ----------
    def test_invert_flips_firmware_command_only(self):
        self._reload_inverted()
        self.ctl.zero()
        ok, msg = self.ctl.move('Y', 2.0)
        self.assertTrue(ok, msg)
        self.assertIn('MOVE Y -2.000', self.fw.tx)   # 固件收到反符号
        self.assertAlmostEqual(self.fw.pos[1], -2.0, places=3)
        self.assertAlmostEqual(self.ctl._y, 2.0, places=3)  # 软件仍是逻辑 +2

    def test_invert_soft_limit_still_logical(self):
        self._reload_inverted()
        self.ctl.zero()
        ok, msg = self.ctl.move('Y', -20.0)  # 逻辑目标 -20 < 软下限 -15
        self.assertFalse(ok)
        self.assertIn('超出软限位', msg)
        self.assertFalse(any(t.startswith('MOVE') for t in self.fw.tx))

    def test_invert_rejects_home_y(self):
        self._reload_inverted()
        ok, msg = self.ctl.home('Y')
        self.assertFalse(ok)
        self.assertIn('反转', msg)
        self.assertFalse(any(t.startswith('HOME') for t in self.fw.tx))
        ok, msg = self.ctl.home('X')  # X 不受影响
        self.assertTrue(ok, msg)

    def test_invert_scan_coordinates_unchanged(self):
        """反转只影响发固件的符号：扫描走位坐标（逻辑系）必须不变。"""
        self._reload_inverted()
        self.ctl.zero()
        ok, msg = self.ctl.goto(x=0.0, y=5.0, settle_s=0)
        self.assertTrue(ok, msg)
        self.assertIn('MOVE Y -5.000', self.fw.tx)
        self.assertAlmostEqual(self.ctl._y, 5.0, places=3)


if __name__ == '__main__':
    unittest.main(verbosity=2)