"""验证本机加密预设和表单密码选择，不连接设备。"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from test_pc_app import server, device
import device_defaults as defaults


@unittest.skipUnless(os.name == "nt", "DPAPI 仅适用于 Windows")
class DeviceDefaults(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        setting = patch.object(defaults, "CONFIG_FILE", Path(temp.name) / "default.json")
        setting.start()
        self.addCleanup(setting.stop)
        defaults.save_defaults("sample.local", "sample-user", "仅供测试-密码")
        self.client = server.app.test_client()

    def test_encrypted_and_public_metadata(self):
        text = defaults.CONFIG_FILE.read_text("utf-8")
        self.assertNotIn("仅供测试-密码", text)
        self.assertEqual(defaults.saved_password("sample-user"), "仅供测试-密码")
        response = self.client.get("/api/device/defaults")
        self.assertEqual(response.json["username"], "sample-user")
        self.assertTrue(response.json["has_saved_password"])
        self.assertNotIn("password_dpapi", response.json)
        self.assertNotIn("password", response.json)
        self.assertEqual(response.headers["Cache-Control"], "no-store")

    def test_connect_uses_selected_password_and_override(self):
        key = Mock()
        key.asbytes.return_value = b"test"
        with patch.object(device, "_device", {}), patch.object(device, "_probe_host_key", return_value=key), \
             patch.object(device, "_known_host_key", return_value=key), \
             patch.object(device, "_device_http", return_value={}), \
             patch.object(device, "_ssh_client") as ssh:
            payload = dict(host="sample.local", username="sample-user", use_saved_password=True)
            self.assertEqual(self.client.post("/api/device/connect", json=payload).status_code, 200)
            self.assertEqual(ssh.call_args.args[-1], "仅供测试-密码")
            payload["password"] = "手动覆盖"
            self.assertEqual(self.client.post("/api/device/connect", json=payload).status_code, 200)
            self.assertEqual(ssh.call_args.args[-1], "手动覆盖")
            self.client.post("/api/device/disconnect")
            self.assertNotIn("password", device._device)

    def test_wrong_user_and_unselected_default_are_rejected(self):
        with patch.object(device, "_probe_host_key") as probe:
            for payload in (
                dict(host="sample.local", username="other", use_saved_password=True),
                dict(host="sample.local", username="sample-user", use_saved_password=False),
            ):
                self.assertEqual(self.client.post("/api/device/connect", json=payload).status_code, 400)
            probe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
