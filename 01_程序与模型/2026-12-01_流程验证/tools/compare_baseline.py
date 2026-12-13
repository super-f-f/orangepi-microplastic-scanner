"""核对复现目标表和像素掩膜，保存可追溯证据。"""
from pathlib import Path
import csv, json, hashlib
import cv2
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
a = ROOT / 'C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-29_荧光扫描/第二组/2026-12-01_掩膜重建优化'
b = ROOT / 'C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-29_荧光扫描/第二组/2026-12-01_流程复现与纤维复核'
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def image(p):
    decoded = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE)
    if decoded is None:
        raise ValueError(f'图像读取失败：{p}')
    return np.asarray(decoded)
r1 = list(csv.DictReader((a/'04_表格/重建_目标表.csv').open(encoding='utf-8-sig')))
r2 = list(csv.DictReader((b/'04_表格/重建_目标表.csv').open(encoding='utf-8-sig')))
m1, m2 = [image(p/'02_总图/重建_掩膜.png') for p in (a,b)]
result = {'目标表逐字段相同':r1==r2,'目标数':len(r2),'纤维':sum(r['cat']=='纤维' for r in r2),'掩膜不同像素':int(np.count_nonzero(m1!=m2)), '脚本SHA256':digest(Path('C:/Desktop/gongke/orangepi_2026_0803/01_程序与模型/2026-12-01_荧光分析/tools/rebuild_masks.py')),'原图SHA256':digest(ROOT/'C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-29_荧光扫描/第二组/04_拼接/总拼接_去重.png'),'说明':'比较基于历史总图，不验证此前拼接的物理准确性；旧生成报告中的绝对表述和四分类文案尚未修订。'}
(b/'基线对比.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2))
assert r1==r2 and np.array_equal(m1,m2)
