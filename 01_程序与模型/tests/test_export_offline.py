# -*- coding: utf-8 -*-
"""离线验证 /api/export：不用板子、不用相机，把 webapp/app.py 的导出路由单独跑起来。

跑法（项目根目录）：
    python tests/test_export_offline.py

它会：
  1. 用桩模块顶掉 camera / scanner / stage_controller（本地没有昇腾推理模块）
  2. 造一个假的本轮输出目录 out/vis（两张 jpg + scan_session.json）
  3. 用 Flask test_client 请求 /api/export?stitch=0
  4. 断言返回的是 zip，且包里有 panorama.jpg / README.txt，README 里写清了限制

这测的是「交付链路」而不是推理链路，所以不需要 NPU。
"""

import io
import json
import os
import sys
import types
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WEBAPP = os.path.join(ROOT, "webapp")


def _install_stubs():
    """顶掉板端才有的依赖，让 app.py 能在普通电脑上 import。"""

    class _Dummy:
        def __init__(self, *a, **kw):
            pass

    cam = types.ModuleType("camera")
    cam.create_camera = lambda *a, **kw: None
    sys.modules["camera"] = cam

    sc = types.ModuleType("scanner")
    sc.ScanEngine = _Dummy
    sys.modules["scanner"] = sc

    st = types.ModuleType("stage_controller")
    st.StageController = _Dummy
    sys.modules["stage_controller"] = st


def _write_jpg(path, value=90):
    """写一张纯色 jpg。

    不用 cv2.imwrite：Windows 下临时目录路径带中文时，imwrite 内部用 ANSI fopen 会静默失败
    （返回 False 不报错），测试会误以为图已经存在。
    """
    import cv2
    import numpy as np

    ok, buf = cv2.imencode(".jpg", np.full((40, 60, 3), value, dtype=np.uint8))
    assert ok, "imencode 失败"
    with open(path, "wb") as f:
        f.write(buf.tobytes())


def _fake_out_dir(tmp):
    """造一个像板端 out/vis 的目录（图用纯色小 jpg，只为验证打包逻辑）。"""
    out_dir = os.path.join(tmp, "out", "vis")
    os.makedirs(out_dir, exist_ok=True)
    for name in ("grid_r01_c01.jpg", "grid_r01_c01_mark.jpg", "panorama.jpg"):
        _write_jpg(os.path.join(out_dir, name))
    with open(os.path.join(out_dir, "scan_session.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "rows": 8,
                "cols": 8,
                "pitch_mm": 2.5,
                "started_at": "2026-11-20 21:00:00",
                "cells": [],
            },
            f,
            ensure_ascii=False,
        )
    return out_dir


def main():
    import tempfile

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    _install_stubs()
    sys.path.insert(0, WEBAPP)
    import app as webapp_app  # noqa: E402  （必须在打完桩之后导入）

    tmp = tempfile.mkdtemp(prefix="mp_export_")
    out_dir = _fake_out_dir(tmp)

    eng = types.SimpleNamespace()
    eng.mode = "vis"
    eng.out_root = os.path.join(tmp, "out")
    eng.out_dir = out_dir
    webapp_app.ENGINE = eng

    client = webapp_app.app.test_client()
    resp = client.get("/api/export?stitch=0")
    assert resp.status_code == 200, "导出返回 {}：{}".format(resp.status_code, resp.data[:200])
    assert resp.mimetype == "application/zip", "不是 zip：{}".format(resp.mimetype)
    assert "attachment" in resp.headers.get("Content-Disposition", ""), "缺下载头"

    zf = zipfile.ZipFile(io.BytesIO(resp.data))
    names = zf.namelist()
    readme = zf.read("README.txt").decode("utf-8")

    print("包内文件：", names)
    print("包体积：  {:.1f} KB".format(len(resp.data) / 1024))
    print("--- README.txt ---")
    print(readme)

    assert "panorama.jpg" in names, "结果包必须含 panorama.jpg（喂给 PC 软件的那张）"
    assert "README.txt" in names, "必须带 README"
    assert "grid_r01_c01_mark.jpg" not in names, "默认不该打逐格图（what=full 才打）"
    assert "MicroplasticDetector" in readme, "README 要写清用哪个软件打开"
    assert "未标定" in readme, "README 必须声明 FOV 未标定"

    # full 包应该把逐格图也带上
    resp2 = client.get("/api/export?what=full&stitch=0")
    names2 = zipfile.ZipFile(io.BytesIO(resp2.data)).namelist()
    assert "grid_r01_c01_mark.jpg" in names2, "what=full 应包含逐格图"
    print("full 包文件数：", len(names2))
    print("\n✅ 全部通过")


if __name__ == "__main__":
    main()
