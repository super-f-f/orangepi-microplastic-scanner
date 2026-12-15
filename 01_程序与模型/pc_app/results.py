"""按运行编号读取本机结果，统一预览与导出的文件范围。"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

REBUILD = Path("02_掩膜重建")
IMAGES = REBUILD / "02_总图"
FILES = {
    "total": Path("panorama_v2.jpg"),
    "coordinate": Path("panorama_v2_坐标.jpg"),
    "report": Path("panorama_v2_report.txt"),
    "mask": IMAGES / "重建_掩膜.png",
    "boxed": IMAGES / "重建_红框编号完整图.png",
    "labeled": IMAGES / "重建_掩膜_红框汉字编号.png",
    "csv": REBUILD / "04_表格" / "重建_目标表.csv",
    "analysis": REBUILD / "05_报告" / "重建报告.txt",
    "params": Path("run_params.json"),
}
RUN_NAME = re.compile(r"\d{4}-\d{2}-\d{2}_([a-f0-9]{12})_(\d{8}_\d{6})")


def find_file(folder: Path, key: str) -> Path | None:
    if key not in FILES:
        return None
    path = (folder / FILES[key]).resolve()
    if path.is_relative_to(folder.resolve()) and path.is_file() and path.stat().st_size:
        return path
    return None


def saved_runs(root: Path, job_id: str | None = None):
    if job_id is not None and not re.fullmatch(r"[a-f0-9]{12}", job_id):
        return
    if not root.is_dir():
        return
    for folder in sorted(root.glob(f"*_{job_id or '*'}_*"), reverse=True):
        match = RUN_NAME.fullmatch(folder.name)
        if not match or folder.resolve().parent != root.resolve() or folder.resolve().name != folder.name:
            continue
        if not find_file(folder, "total") or not find_file(folder, "report"):
            continue
        stamp = match[2]
        yield folder, {"id": match[1], "time": f"{folder.name[:10]} {stamp[9:11]}:{stamp[11:13]}:{stamp[13:]}"}


def read_params(folder):
    path = find_file(folder, "params")
    return json.loads(path.read_text(encoding="utf-8")) if path else {}


def save_params(folder, params):
    temp = folder / "run_params.tmp"
    temp.write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(folder / FILES["params"])


def _parse_report(report_path: Path) -> dict[str, Any]:
    text = report_path.read_text(encoding="utf-8-sig")
    patterns = {
        "frames": r"帧数:\s*(\d+)",
        "frame_size": r"帧尺寸:\s*(\d+)\s*x\s*(\d+)",
        "grid": r"网格:\s*(\d+)\s*行\s*x\s*(\d+)\s*列",
        "pitch_mm": r"标称步距:\s*([\d.]+)\s*mm",
        "overlap": r"重叠区:\s*X\s*(-?[\d.]+)px\s*\((-?[\d.]+)%\)\s*Y\s*(-?[\d.]+)px\s*\((-?[\d.]+)%\)",
        "canvas": r"画布:\s*(\d+)\s*x\s*(\d+)",
        "rms": r"全局对齐残差\s*RMS:\s*([\d.]+)px",
        "edges": r"边统计:\s*共\s*(\d+)\s*条，SIFT\s*成功\s*(\d+)\s*条，退回机械先验\s*(\d+)\s*条",
    }
    values: dict[str, Any] = {"text": text}
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        if not match:
            continue
        if key in {"frame_size", "grid", "canvas"}:
            values[key] = [int(part) for part in match.groups()]
        elif key == "overlap":
            parts = [float(part) for part in match.groups()]
            values[key] = {
                "x_px": parts[0], "x_pct": parts[1], "y_px": parts[2], "y_pct": parts[3]
            }
        elif key == "edges":
            values[key] = {
                "total": int(match.group(1)),
                "sift": int(match.group(2)),
                "prior": int(match.group(3)),
            }
        elif key == "rms":
            values[key] = float(match.group(1))
        elif key == "pitch_mm":
            values[key] = float(match.group(1))
        else:
            values[key] = int(match.group(1))
    scale = re.search(r"实测标定:\s*([\d.]+) px/mm \(X\)\s+([\d.]+) px/mm \(Y\)", text)
    if scale:
        values["scale"] = [float(x) for x in scale.groups()]
    return values


def read_targets(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = ("code", "cat", "area_px", "eq_d_um", "long_um", "short_um", "cx_px", "cy_px")
        if not set(columns).issubset(reader.fieldnames or []):
            raise ValueError("目标表缺少必要的表头，请查看重建日志。")
        return [{key: row[key] for key in columns} for row in reader]


def statistics(rows):
    counts = Counter(row["cat"] for row in rows)
    diameters = [float(row["eq_d_um"]) for row in rows]
    bins = [0] * 5
    for value in diameters:
        bins[sum(value >= limit for limit in (50, 100, 200, 500))] += 1
    return {
        "total": len(rows), "counts": dict(counts), "bins": bins,
        "diameters": [min(diameters), median(diameters), max(diameters)] if rows else [],
    }


def result_for(folder):
    params = read_params(folder)
    files = {key: path.name for key, path in FILES.items() if find_file(folder, key)}
    summary = _parse_report(find_file(folder, "report"))
    warning = params.get("warning", "")
    stats = None
    calibration = ""
    if "analysis" in files:
        report = find_file(folder, "analysis").read_text(encoding="utf-8-sig")
        calibration = next((line for line in report.splitlines() if line.startswith("标定")), "")
    if "csv" in files:
        try:
            stats = statistics(read_targets(find_file(folder, "csv")))
        except (ValueError, TypeError, csv.Error, OSError):
            files.pop("csv")
            warning = "目标表无法解析，当前只显示已保存的图片和报告。"
    if stats and not stats["total"]:
        files.pop("boxed", None)
        files.pop("labeled", None)
    if not params and "mask" in files and "labeled" not in files and not warning:
        warning = "历史任务未生成完整编号图，可查看已有结果。"
    return {
        "output_dir": str(folder), "files": files, "summary": summary,
        "params": params, "stats": stats, "calibration": calibration, "warning": warning,
    }
