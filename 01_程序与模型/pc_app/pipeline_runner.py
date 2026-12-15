"""每次任务独立运行逐行拼接、荧光重建和中文标注。"""

from __future__ import annotations

import math
import hashlib
import os
import subprocess
import sys
from pathlib import Path

from results import FILES, REBUILD, _parse_report, find_file, read_targets, result_for, save_params

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parents[1]
TOOLS = APP_DIR.parent / "2026-12-01_荧光分析" / "tools"
STITCH_SCRIPT = TOOLS / "stitch_rowwise.py"
PRESET = {
    "board_mm": 20, "th_low": 1.4, "th_seed": 2.2, "g_floor": 24, "g_seed": 45,
    "min_area": 200, "min_area_b": 500, "line_pad": 12, "outside_margin": 40,
    "edge_inset": 30, "drop_blob_area": 400, "drop_blob_aspect": 1.8,
    "classes": 2, "fiber_fill": 0.25, "fiber_fill_min_um": 150,
}
# 名称、默认值以外的控制项范围与前端共用。
FIELDS = {
    "board_mm": ("板框边长 mm", 0.01, 1000, "any"),
    "px_per_mm": ("手动标定 px/mm", 0.01, 100000, "any"),
    "th_low": ("低阈值", 0.01, 100, "any"),
    "th_seed": ("亮种子阈值", 0.01, 100, "any"),
    "g_floor": ("绿色通道下限", 0, 255, 1),
    "g_seed": ("亮种子绿值", 0, 255, 1),
    "min_area": ("亮目标面积下限 px²", 1, 10000000, 1),
    "min_area_b": ("长条面积下限 px²", 1, 10000000, 1),
    "drop_blob_area": ("小点过滤面积 px²", 0, 10000000, 1),
    "edge_inset": ("边缘内缩 px", 0, 10000, 1),
    "classes": ("分类方式", 2, 4, 2),
}


def parameters(batch, payload):
    preset = payload.get("preset", "fluorescence" if batch["mode"] == "ir" else "stitch")
    if preset not in ("fluorescence", "custom", "stitch"):
        raise ValueError("请选择有效的处理方式。")
    if batch["mode"] == "vis":
        preset = "stitch"
    values = {} if preset == "stitch" else PRESET.copy()
    if preset == "custom":
        custom = payload.get("params", {})
        if not isinstance(custom, dict) or set(custom) - FIELDS.keys():
            raise ValueError("自定义参数格式无效。")
        for key, raw in custom.items():
            name, low, high, step = FIELDS[key]
            if key == "px_per_mm" and raw in ("", None):
                continue
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"请填写{name}。")
            if not low <= raw <= high or (step != "any" and (raw - low) % step):
                raise ValueError(f"{name}的取值范围为 {low} 至 {high}，请检查输入。")
            values[key] = int(raw) if step != "any" else raw
        if values["th_low"] > values["th_seed"] or values["g_floor"] > values["g_seed"]:
            raise ValueError("亮种子阈值和绿值不能低于对应的下限。")
    return {"preset": preset, "params": values, "batch": batch, "state": "running"}


def run_tool(script, args, log):
    command = [sys.executable, "-u", str(script), *map(str, args)]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(APP_DIR / ".deps"), env.get("PYTHONPATH")]))
    with subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                          env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
        for line in process.stdout:
            log(line)
        if process.wait():
            raise RuntimeError(f"{script.name} 退出码 {process.returncode}，请展开日志查看原因。")


def reconstruct(folder, params, progress, log):
    values = params["params"]
    summary = _parse_report(folder / FILES["report"])
    scale = summary.get("scale", [])
    if not values.get("px_per_mm") and scale and all(math.isfinite(x) and x > 0 for x in scale):
        values["scan_scale"] = sum(scale) / len(scale)
    save_params(folder, params)
    options = []
    for key, value in values.items():
        options.extend(["--" + key.replace("_", "-"), value])
    progress(75, "正在从本轮去重总图重建荧光掩膜")
    run_tool(TOOLS / "rebuild_masks.py", [
        "--dir", params["batch"]["root"], "--canvas", folder / FILES["total"],
        "--out-dir", folder / REBUILD, "--layout", "structured", *options,
    ], log)
    for key in ("mask", "boxed", "csv", "analysis"):
        if not find_file(folder, key):
            raise RuntimeError(f"重建缺少 {FILES[key].name}。")
    if not read_targets(folder / FILES["csv"]):
        log("本轮未检出符合阈值的目标，已保留去重总图和纯掩膜。")
        return
    progress(92, "正在绘制中文类别和编号")
    run_tool(TOOLS / "annotate_mask_red.py", ["--dir", folder / REBUILD], log)
    if not find_file(folder, "labeled"):
        raise RuntimeError("缺少掩膜红框汉字编号图。")


def run_pipeline(folder, params, progress, log):
    folder.mkdir(parents=True, exist_ok=False)
    params["script_sha256"] = {
        name: hashlib.sha256((TOOLS / name).read_bytes()).hexdigest()
        for name in ("stitch_rowwise.py", "stitch_v2.py", "rebuild_masks.py", "annotate_mask_red.py", "detect_grid.py")
    }
    save_params(folder, params)
    batch = params["batch"]
    progress(5, "正在载入扫描帧")
    try:
        run_tool(STITCH_SCRIPT, [
            "--dir", batch["root"], "--session", batch["session_path"],
            "--images-dir", batch["images_dir"], "--out-dir", folder,
        ], log)
        if not all(find_file(folder, key) for key in ("total", "report")):
            raise RuntimeError("拼接结束，但缺少去重总图或报告。")
    except Exception:
        params["state"] = "error"
        save_params(folder, params)
        raise
    if params["preset"] != "stitch":
        try:
            reconstruct(folder, params, progress, log)
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
            params["warning"] = f"拼接已完成，掩膜或标注未完成。{exc}"
            log(params["warning"])
    params["state"] = "partial" if params.get("warning") else "done"
    save_params(folder, params)
    return result_for(folder)
