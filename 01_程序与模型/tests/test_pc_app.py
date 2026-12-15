"""电脑工作台离线验证，临时目录中生成样本，不改动实验数据。"""

import io
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pc_app"))
import server
import device_service as device
import results
import pipeline_runner as runner
import cv2
import numpy as np


class Workbench(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "离线样本"
        self.root.mkdir()
        self.client = server.app.test_client()
        self.enter_patch(patch.object(server, "RUNS_DIR", self.root / "runs"))
        self.enter_patch(patch.object(server, "_job", {"id": None, "status": "idle"}))

    def enter_patch(self, target):
        self.addCleanup(target.stop)
        return target.start()

    def batch(self, mode="ir", images="01_原图", meta="02_识别结果", name="批次"):
        root = self.root / name
        (root / images).mkdir(parents=True)
        (root / meta).mkdir(parents=True, exist_ok=True)
        frame = np.full((480, 640, 3), 12, np.uint8)
        ok, buf = cv2.imencode(".jpg", frame)
        self.assertTrue(ok)
        buf.tofile(str(root / images / "grid_r01_c01.jpg"))
        cell = {"row": 1, "col": 1, "orig": "grid_r01_c01.jpg"}
        session = {"rows": 1, "cols": 1, "cells": {"r01c01": cell}, "pitch_mm": 2, "mode": mode}
        (root / meta / "scan_session.json").write_text(json.dumps(session), encoding="utf-8-sig")
        return root

    def run_job(self, root, **data):
        response = self.client.post("/api/run", json={"path": str(root), **data})
        self.assertEqual(response.status_code, 200, response.json)
        deadline = time.monotonic() + 80
        progress = 0
        while time.monotonic() < deadline:
            job = self.client.get("/api/status").json
            self.assertGreaterEqual(job["progress"], progress)
            progress = job["progress"]
            if job["status"] not in ("queued", "running"):
                self.assertEqual(job["status"], "done", job["logs"][-12:])
                return job
            time.sleep(.08)
        self.fail("处理超时")

    def test_layouts_and_missing(self):
        for i, (images, meta) in enumerate([("grids", "."), (".", "."), ("01_原图", "02_识别结果"),
                                            ("_stitch_input/grids", "_stitch_input")]):
            folder = self.batch(images=images, meta=meta, name=str(i))
            self.assertEqual(server.inspect_batch(str(folder))["frame_count"], 1)
        root = self.batch()
        path = root / "02_识别结果" / "scan_session.json"
        session = json.loads(path.read_text(encoding="utf-8-sig"))
        session["rows"] = 2
        path.write_text(json.dumps(session))
        self.assertEqual(self.client.post("/api/probe", json={"path": str(root)}).status_code, 400)
        session["cells"]["r02c01"] = {"row": 2, "col": 1}
        path.write_text(json.dumps(session))
        with self.assertRaisesRegex(ValueError, "r02c01"):
            server.inspect_batch(str(root))

    def test_mode_from_frame_and_mixed(self):
        path = self.batch(mode=None)
        frame = path / "02_识别结果" / "grid_r01_c01.json"
        frame.write_text(json.dumps({"mode": "vis"}))
        self.assertEqual(server.inspect_batch(str(path))["mode"], "vis")
        other = self.batch(name="混合")
        (other / "02_识别结果" / frame.name).write_bytes(frame.read_bytes())
        with self.assertRaisesRegex(ValueError, "混有"):
            server.inspect_batch(str(other))

    def test_hosts(self):
        for host in ("192.168.0.1", "orangepi.local", "10.1.1.1", "169.254.2.4"):
            self.assertEqual(device._device_host(host), host)
        for host in ("8.8.8.8", "example.org", "a..local", "http://x", "-bad.local", ".local"):
            with self.assertRaises(ValueError):
                device._device_host(host)

    def test_report_and_stats(self):
        path = self.root / "拼接报告.txt"
        path.write_text("画布: 800x640\n全局对齐残差 RMS: 1.33px\n"
                        "边统计: 共 24 条，SIFT 成功 13 条，退回机械先验 11 条", encoding="utf-8")
        summary = results._parse_report(path)
        self.assertEqual(summary["edges"]["prior"], 11)
        self.assertEqual(summary["canvas"], [800, 640])
        self.assertAlmostEqual(summary["rms"], 1.33)
        stats = results.statistics([{"cat": "颗粒", "eq_d_um": v} for v in (48, 50, 100, 500)])
        self.assertEqual(stats["bins"], [1, 1, 1, 0, 1])
        self.assertEqual(stats["diameters"], [48, 75, 500])

    def test_empty_and_visible_and_history(self):
        first = self.run_job(self.batch(), preset="custom", params={"px_per_mm": 125, "classes": 4})
        result = first["result"]
        self.assertFalse(result["warning"], first["logs"][-15:])
        self.assertEqual(result["stats"]["total"], 0)
        self.assertIn("未检出", first["message"])
        self.assertIn("手动标定", result["calibration"])
        self.assertIn("mask", result["files"])
        self.assertNotIn("labeled", result["files"])
        second = self.run_job(self.batch(mode="vis", name="可见光"), preset="fluorescence")
        self.assertEqual(second["result"]["params"]["preset"], "stitch")
        self.assertNotIn("mask", second["result"]["files"])
        self.assertEqual(len(self.client.get("/api/runs").json), 2)
        old = first["id"]
        self.assertEqual(self.client.get(f"/api/runs/{old}/targets").json["rows"], [])
        with self.client.get(f"/runs/{old}/csv?download=1") as response:
            self.assertIn("attachment", response.headers["Content-Disposition"])
            self.assertIn(b"eq_d_um", response.data)
        with self.client.get(f"/runs/{old}/mask") as response:
            self.assertEqual(response.mimetype, "image/png")
        for url in (f"/runs/{old}/other.txt", "/runs/invalid/total", f"/runs/{old}/../server.py"):
            self.assertEqual(self.client.get(url).status_code, 404)

    def test_invalid_settings(self):
        folder = self.batch()
        for params in ({"classes": 3}, {"min_area": -1}, {"th_low": 5}, {"px_per_mm": 0}, {"unknown": 1}):
            response = self.client.post("/api/run", json={"path": str(folder), "preset": "custom", "params": params})
            self.assertEqual(response.status_code, 400)

    def test_large_grid_progress_does_not_reverse(self):
        progress = []
        def fake_pipeline(folder, params, update, log):
            update(5, "读取")
            for row in range(1, 9):
                log(f"第 {row} 行")
                progress.append(server._job["progress"])
            update(75, "重建")
            log("总拼接图全局掩膜重建报告")
            progress.append(server._job["progress"])
            update(92, "标注")
            progress.append(server._job["progress"])
            return {"warning": "", "stats": None}
        server._job.update(id="test", status="running", progress=1, logs=[])
        with patch.object(server, "run_pipeline", side_effect=fake_pipeline):
            server._run_stitch("test", {}, self.root / "unused")
        self.assertEqual(progress, sorted(progress))
        self.assertEqual(server._job["progress"], 100)

    def test_partial_result(self):
        with patch.object(runner, "reconstruct", side_effect=RuntimeError("模拟标注失败")):
            job = self.run_job(self.batch())
        self.assertIn("模拟标注失败", job["result"]["warning"])
        self.assertIn("total", job["result"]["files"])

    def test_transfer(self):
        session = "/实验/out/batches/test_1/vis/scan_session.json"
        info = {"batch_id": "test_1", "mode": "vis", "session_file": session}
        self.enter_patch(patch.object(device, "_device", dict(info, connected=True, host="orangepi.local",
                                                             ssh_port=22, username="test", password="")))
        self.enter_patch(patch.object(device, "_transfer", {"status": "idle"}))
        self.enter_patch(patch.object(device, "TRANSFER_ROOT", self.root / "回传"))
        self.enter_patch(patch.object(device, "_device_http", return_value={"scan_state": "done", "scan_info": info}))
        ssh = Mock()
        self.enter_patch(patch.object(device, "_ssh_client", return_value=ssh))
        sftp = ssh.open_sftp.return_value
        cell = {"row": 1, "col": 1, "orig": "grid_r01_c01.jpg", "json": "grid_r01_c01.json",
                "mark": "grid_r01_c01_mark.jpg"}
        data = {"rows": 1, "cols": 1, "pitch_mm": 2, "cells": {"r01c01": cell}, "batch_id": "test_1"}
        sftp.open.return_value = io.BytesIO(json.dumps(data).encode())
        sftp.stat.return_value = SimpleNamespace(st_size=2)
        sftp.get.side_effect = lambda remote, local: Path(local).write_bytes(b"{}")
        response = self.client.post("/api/device/pull")
        self.assertEqual(response.status_code, 200, response.json)
        for _ in range(100):
            if device._transfer["status"] != "running":
                break
            time.sleep(.02)
        self.assertEqual(device._transfer["status"], "done", device._transfer)
        sftp.open.assert_called_once_with(session, "r")
        output = Path(device._transfer["output_dir"])
        self.assertTrue((output / "03_板端标记图" / cell["mark"]).exists())
        self.assertEqual(server.inspect_batch(str(output))["mode"], "vis")


if __name__ == "__main__":
    unittest.main()
