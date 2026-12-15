"""扫描目录预检，兼容板端回传和旧实验目录。"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _clean_path(raw: str) -> Path:
    if not raw or not raw.strip():
        raise ValueError("请先选择或填写批次目录。")
    path = Path(raw.strip().strip('"')).expanduser().resolve()
    if not path.exists() or not path.is_dir():
        raise ValueError("找不到这个文件夹，请检查路径后重试。")
    return path


def _session_candidates(root: Path) -> list[Path]:
    candidates = [
        root / "scan_session.json",
        root / "02_识别结果" / "scan_session.json",
        root / "_stitch_input" / "scan_session.json",
    ]
    for child in sorted(root.iterdir(), key=lambda item: item.name.casefold()):
        if child.is_dir() and child.name not in {"04_拼接", "runs", "输出", "outputs"}:
            candidates.append(child / "scan_session.json")
    return [path for path in candidates if path.is_file()]


def _image_dirs(root: Path) -> list[Path]:
    candidates = [
        root / "grids",
        root / "原图",
        root / "01_原图",
        root / "-01原图",
        root / "_stitch_input" / "grids",
        root,
    ]
    for child in sorted(root.iterdir(), key=lambda item: item.name.casefold()):
        if child.is_dir() and child.name not in {"04_拼接", "runs", "输出", "outputs"}:
            candidates.append(child)
    seen: set[str] = set()
    result = []
    for path in candidates:
        key = str(path.resolve()).casefold()
        if key not in seen and path.is_dir():
            seen.add(key)
            result.append(path)
    return result


def inspect_batch(raw_path: str) -> dict[str, Any]:
    root = _clean_path(raw_path)
    session_paths = _session_candidates(root)
    if not session_paths:
        raise ValueError("没有找到 scan_session.json。请选择包含扫描记录的批次文件夹。")
    session_path = session_paths[0]
    try:
        session = json.loads(session_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"扫描记录无法读取：{exc}") from exc

    if not isinstance(session, dict):
        raise ValueError("扫描记录应为对象。")
    try:
        rows, cols = int(session["rows"]), int(session["cols"])
        pitch = float(session["pitch_mm"])
        if not math.isfinite(pitch) or pitch <= 0:
            raise ValueError
    except (TypeError, KeyError, ValueError, OverflowError) as exc:
        raise ValueError("请检查扫描记录中的行列数与正数步距。") from exc
    cells = session.get("cells") or {}
    if rows < 1 or cols < 1 or not isinstance(cells, dict):
        raise ValueError("扫描记录缺少有效的 rows、cols 或 cells 信息。")

    image_dir = None
    file_index: dict[str, Path] = {}
    for candidate in _image_dirs(root):
        files = [
            path
            for path in candidate.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
            and re.fullmatch(r"grid_r\d+_c\d+", path.stem, re.IGNORECASE)
        ]
        if files:
            image_dir = candidate
            file_index = {path.name.casefold(): path for path in files}
            break
    if image_dir is None:
        raise ValueError("扫描记录已找到，但没有找到 grid_rXX_cYY 格式的原图。")

    found = []
    missing = []
    seen = set()
    modes = {session.get("mode")} if session.get("mode") in ("vis", "ir") else set()
    for cell in cells.values():
        try:
            row, col = int(cell["row"]), int(cell["col"])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("扫描记录中存在无效格点。") from exc
        if not (1 <= row <= rows and 1 <= col <= cols) or (row, col) in seen:
            raise ValueError(f"格点 r{row:02d}c{col:02d} 重复或越界。")
        seen.add((row, col))
        if cell.get("error"):
            raise ValueError(f"格点 r{row:02d}c{col:02d} 拍摄失败，请检查扫描记录。")
        original = Path(str(cell.get("orig") or f"grid_r{row:02d}_c{col:02d}.jpg")).name
        grid = re.fullmatch(r"grid_r(\d+)_c(\d+)", Path(original).stem, re.I)
        if not grid or tuple(map(int, grid.groups())) != (row, col):
            raise ValueError(f"格点与文件名不匹配：{original}")
        image = file_index.get(original.casefold())
        if image is None:
            stem = Path(original).stem.casefold()
            image = next((p for p in file_index.values() if p.stem.casefold() == stem), None)
        if image is None:
            missing.append(f"r{row:02d}c{col:02d} · {original}")
        else:
            meta = session_path.parent / (image.stem + ".json")
            if meta.is_file():
                try:
                    mode = json.loads(meta.read_text(encoding="utf-8-sig")).get("mode")
                    if mode in ("vis", "ir"):
                        modes.add(mode)
                except (OSError, ValueError, AttributeError):
                    pass
            found.append({"row": row, "col": col, "name": image.name})

    found.sort(key=lambda cell: (cell["row"], cell["col"]))
    expected = rows * cols
    if len(modes) > 1:
        raise ValueError("批次中混有荧光和可见光记录，请分开处理。")
    if len(found) != expected and not missing:
        raise ValueError(f"扫描记录不完整，需 {expected} 帧，已记录 {len(found)} 帧。")
    if missing:
        raise ValueError(
            f"扫描记录需要 {expected} 帧，目前找到 {len(found)} 帧；缺少："
            + "、".join(missing[:8])
            + ("…" if len(missing) > 8 else "")
        )

    return {
        "root": str(root),
        "mode": next(iter(modes), "unknown"),
        "batch_id": str(session.get("batch_id") or ""),
        "session_path": str(session_path.resolve()),
        "images_dir": str(image_dir.resolve()),
        "rows": rows,
        "cols": cols,
        "pitch_mm": float(pitch) if pitch is not None else None,
        "frame_count": len(found),
        "expected_count": expected,
        "frame_size": session.get("frame_size") or session.get("size"),
        "cells": found,
        "ready": len(found) == expected,
    }
