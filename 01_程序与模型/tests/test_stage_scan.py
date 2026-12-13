# -*- coding: utf-8 -*-
"""载物台扫描逻辑的离线单元测试 —— 不需要串口、不需要硬件、不需要相机。

目的：把「S 形走位顺序」「每格坐标」「断点续扫」「行程拒绝」「中途急停」
这些一旦错就要浪费 2 分钟扫描 + 可能撞机械限位的东西，在电脑上先验证掉。

运行（Windows / Linux 都能跑）：
    python -m unittest tests.test_stage_scan -v
"""
import json
import os
import sys
import tempfile
import types
import unittest

# stage_controller 里 import termios，Windows 上没有 -> 先塞个假模块
try:
    import termios  # noqa: F401
except ImportError:
    sys.modules['termios'] = types.ModuleType('termios')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'webapp'))

from stage_controller import StageController  # noqa: E402


def make_controller():
    """造一个「假载物台」：不碰串口，goto 立刻返回成功并记下坐标。"""
    ctl = StageController(port='/dev/null')
    ctl._ensure = lambda: None          # 不检查串口
    ctl.calls = []

    def fake_goto(x=None, y=None, settle_s=0.25):
        ctl.calls.append((round(x, 3), round(y, 3)))
        return True, 'OK'

    ctl.goto = fake_goto
    return ctl


class ScanLogicTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.session = os.path.join(self.tmp, 'scan_session.json')

    def _run(self, ctl, on_capture=None, **kwargs):
        ok, msg = ctl.start_scan(
            on_capture=on_capture, session_file=self.session, **kwargs)
        self.assertTrue(ok, msg)
        ctl._scan_thread.join(timeout=15)
        self.assertFalse(ctl._scan_thread.is_alive(), '扫描线程没有在 15 秒内结束')
        return msg

    def test_s_shape_order(self):
        """第 1 行从左到右，第 2 行从右到左，避免每行空跑回头路。"""
        ctl = make_controller()
        seen = []
        self._run(ctl, on_capture=lambda r, c: seen.append((r, c)))
        self.assertEqual(len(seen), 64)
        self.assertEqual([c for r, c in seen if r == 1], [1, 2, 3, 4, 5, 6, 7, 8])
        self.assertEqual([c for r, c in seen if r == 2], [8, 7, 6, 5, 4, 3, 2, 1])
        self.assertEqual([c for r, c in seen if r == 3], [1, 2, 3, 4, 5, 6, 7, 8])
        self.assertEqual([c for r, c in seen if r == 8], [8, 7, 6, 5, 4, 3, 2, 1])

    def test_cell_coordinates(self):
        """格 (r,c) 的中心必须是 ((c-1)*2.5, (r-1)*2.5) mm。"""
        ctl = make_controller()
        self._run(ctl, on_capture=lambda r, c: {})
        self.assertEqual(len(ctl.calls), 64)
        self.assertEqual(ctl.calls[0], (0.0, 0.0))       # 1-1
        self.assertEqual(ctl.calls[7], (17.5, 0.0))      # 1-8
        self.assertEqual(ctl.calls[8], (17.5, 2.5))      # 2-8（S 形第 2 行第一格）
        self.assertEqual(ctl.calls[-1], (0.0, 17.5))     # 8-1

    def test_full_board_fits_travel(self):
        """8×8 @ 2.5mm = 17.5mm，必须留在 30mm 行程内。"""
        self.assertLess((8 - 1) * 2.5, 30.0)

    def test_travel_reject(self):
        """13 行 × 2.5mm = 30mm 顶死行程，必须在动之前就拒绝。"""
        ctl = make_controller()
        ok, msg = ctl.start_scan(rows=13, session_file=self.session)
        self.assertFalse(ok)
        self.assertIn('超过 Y 行程', msg)
        self.assertEqual(ctl.calls, [])

    def test_resume_skips_done_cells(self):
        """断电/急停后重扫：已完成的格必须跳过，只补剩下的。"""
        done = {}
        for r, c in [(1, 1), (1, 2), (1, 3), (2, 8), (2, 7)]:
            done['r{:02d}c{:02d}'.format(r, c)] = {'row': r, 'col': c, 'det': 3}
        with open(self.session, 'w', encoding='utf-8') as f:
            json.dump({'cols': 8, 'rows': 8, 'pitch_mm': 2.5, 'cells': done}, f)

        ctl = make_controller()
        seen = []
        self._run(ctl, on_capture=lambda r, c: seen.append((r, c)))
        self.assertEqual(len(seen), 59)                  # 64 - 5
        self.assertNotIn((1, 1), seen)
        self.assertNotIn((2, 8), seen)
        self.assertIn((1, 4), seen)
        with open(self.session, encoding='utf-8') as f:
            cells = json.load(f)['cells']
        self.assertEqual(len(cells), 64)                 # 原来的 5 格没被覆盖丢

    def test_no_resume_restarts(self):
        """resume=False 时忽略旧进度，重新扫满 64 格。"""
        with open(self.session, 'w', encoding='utf-8') as f:
            json.dump({'cols': 8, 'rows': 8, 'pitch_mm': 2.5,
                       'cells': {'r01c01': {'row': 1, 'col': 1}}}, f)
        ctl = make_controller()
        seen = []
        ok, _ = ctl.start_scan(on_capture=lambda r, c: seen.append((r, c)),
                               session_file=self.session, resume=False)
        self.assertTrue(ok)
        ctl._scan_thread.join(timeout=15)
        self.assertEqual(len(seen), 64)

    def test_stop_midway_marks_stopped(self):
        """扫到一半按停止：状态变 stopped，已完成的格必须落盘。"""
        ctl = make_controller()
        count = {'n': 0}

        def cap(r, c):
            count['n'] += 1
            if count['n'] == 5:
                ctl._scan_stop.set()
            return {}

        self._run(ctl, on_capture=cap)
        self.assertEqual(ctl._scan_state, 'stopped')
        with open(self.session, encoding='utf-8') as f:
            cells = json.load(f)['cells']
        self.assertEqual(len(cells), 5 + 1 - 1)   # 第 5 格已记录后才停

    def test_capture_error_does_not_abort(self):
        """某一格拍照抛异常：只记 failed，其余格继续扫完。"""
        ctl = make_controller()

        def cap(r, c):
            if (r, c) == (3, 4):
                raise RuntimeError('相机掉线')
            return {'det': 1}

        self._run(ctl, on_capture=cap)
        self.assertEqual(ctl._scan_state, 'done')
        info = ctl._scan_info
        self.assertEqual(info['failed'], 1)
        self.assertEqual(len(info['cells']), 64)
        self.assertIn('相机掉线', info['cells']['r03c04']['error'])

    def test_session_file_is_valid_json_after_scan(self):
        """进度文件必须是合法 JSON，拼接脚本要靠它读格距。"""
        ctl = make_controller()
        self._run(ctl, on_capture=lambda r, c: {'det': 2})
        with open(self.session, encoding='utf-8') as f:
            data = json.load(f)
        self.assertEqual(data['pitch_mm'], 2.5)
        self.assertEqual(len(data['cells']), 64)
        self.assertEqual(data['cells']['r08c01']['y_mm'], 17.5)


if __name__ == '__main__':
    unittest.main(verbosity=2)
