"""将基线纤维框映射到原始格帧近似裁片，供人工核验。"""
from pathlib import Path
import csv, json, cv2, numpy as np
ROOT=Path(__file__).resolve().parents[2]
base=ROOT/'C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-29_荧光扫描/第二组/2026-12-01_流程复现与纤维复核'; out=base/'06_纤维原图复核'; out.mkdir(parents=True,exist_ok=True)
rows=list(csv.DictReader((base/'04_表格/重建_目标表.csv').open(encoding='utf-8-sig')))
# 每个输入帧在拼接总图的Voronoi中心位置，帧像素与总图比例依输出画布估计，裁片标记为近似。
try:
 meta=json.loads((ROOT/'C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-29_荧光扫描/第二组/02_识别结果/scan_session.json').read_text(encoding='utf-8-sig'))
except (OSError, json.JSONDecodeError) as exc:
 raise RuntimeError(f'扫描元数据读取失败：{exc}') from exc
print('扫描元数据键：',list(meta)[:30])
