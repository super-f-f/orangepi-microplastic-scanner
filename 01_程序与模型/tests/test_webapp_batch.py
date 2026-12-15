"""使用真实抓拍落盘与载物台扫描代码，模拟相机、串口和推理依赖。"""

import importlib.util
import json
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_stage_scan import make_controller

ROOT = Path(__file__).resolve().parents[1] / "webapp"


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BatchIsolation(unittest.TestCase):
    def setUp(self):
        stubs = {}
        for name, attrs in {
            "camera": {"create_camera": lambda *a, **kw: None},
            "infer_batch": {"YOLOInference": object},
            "infer_seg_acl": {"SegInference": object},
            "acl": {},
            "nms_utils": {"nms_xyxy": lambda *a: []},
            "traditional_segment": {"segment_in_box": lambda *a: None},
            "yolo_postprocess": {"_get_class_names": lambda *a: [], "draw_detections": lambda *a: None,
                                  "postprocess": lambda *a: None},
            "yolo_seg_postprocess": {"CLASS_NAMES_SEG": [], "draw_seg": lambda *a: None,
                                      "seg_postprocess": lambda *a: None},
        }.items():
            module = types.ModuleType(name)
            module.__dict__.update(attrs)
            stubs[name] = module
        context = patch.dict(sys.modules, stubs)
        context.start()
        self.addCleanup(context.stop)
        scanner = load("test_real_scanner", "scanner.py")
        scanner._INFER_ENABLED = False
        sys.modules["scanner"] = scanner
        self.board = load("test_board_app", "app.py")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "输出"
        camera = types.SimpleNamespace(open=lambda: None, release=lambda: None,
                                       read=lambda: np.zeros((40, 60, 3), np.uint8))
        self.engine = scanner.ScanEngine(mode="vis", camera=camera, out_root=str(self.root))
        self.stage = make_controller()
        self.stage.stop = lambda: (True, "停止")
        self.board.ENGINE, self.board.STAGE = self.engine, self.stage
        self.client = self.board.app.test_client()

    def start(self, **data):
        return self.client.post("/api/stage/scan", json={
            "rows": 1, "cols": 1, "pitch_mm": 2, "settle_s": 0, "resume": False,
            "batch_id": "weekend_1", **data,
        })

    def test_batch_capture_and_default_after_done(self):
        self.assertTrue(self.client.get("/api/capabilities").json["per_scan_output"])
        response = self.start()
        self.assertTrue(response.json["ok"], response.json)
        self.stage._scan_thread.join(5)
        self.assertFalse(self.stage._scan_thread.is_alive())
        state = self.client.get("/api/stage/status").json
        self.assertEqual(state["scan_state"], "done")
        session = Path(state["scan_info"]["session_file"])
        self.assertTrue(session.is_absolute())
        self.assertEqual(session.parent, self.root / "batches/weekend_1/vis")
        record = json.loads(session.read_text(encoding="utf-8"))
        self.assertEqual((record["mode"], record["batch_id"]), ("vis", "weekend_1"))
        self.assertTrue((session.parent / "grid_r01_c01.jpg").is_file())
        self.assertTrue((session.parent / "grid_r01_c01.json").is_file())
        self.assertEqual(self.engine.out_root, str(self.root))
        self.engine.capture_once(tag="after", flush=1)
        self.assertTrue((self.root / "vis/after.jpg").exists())
        self.assertFalse((session.parent / "after.jpg").exists())
        self.assertEqual(self.start().status_code, 409)

    def test_stop_error_and_start_failure_do_not_change_root(self):
        self.stage.goto = lambda *a, **kw: (False, "模拟移动失败")
        self.assertTrue(self.start().json["ok"])
        self.stage._scan_thread.join(5)
        self.assertEqual(self.stage.status()["scan_state"], "error")
        self.assertEqual(self.engine.out_root, str(self.root))
        self.assertTrue(self.start(batch_id="stop_case", rows=2).json["ok"])
        self.stage._scan_thread.join(5)
        self.assertEqual(self.engine.out_root, str(self.root))
        self.stage.start_scan = lambda **kw: (False, "模拟启动失败")
        self.assertFalse(self.start(batch_id="failure").json["ok"])
        self.assertEqual(self.engine.out_root, str(self.root))

    def test_running_scan_blocks_mode_and_continuous_capture(self):
        reached = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)
        def wait_at_position(*a, **kw):
            reached.set()
            release.wait(3)
            return True, "到位"
        self.stage.goto = wait_at_position
        self.assertTrue(self.start(rows=2).json["ok"])
        self.assertTrue(reached.wait(2))
        self.assertFalse(self.client.post("/api/mode", json={"mode": "ir"}).json["ok"])
        self.assertFalse(self.client.post("/api/scan", json={"action": "start"}).json["ok"])
        self.assertEqual(self.start(batch_id="other").status_code, 409)
        self.client.post("/api/stage/stop")
        release.set()
        self.stage._scan_thread.join(5)
        self.assertEqual(self.stage.status()["scan_state"], "stopped")
        self.assertEqual(self.engine.out_root, str(self.root))


if __name__ == "__main__":
    unittest.main()
