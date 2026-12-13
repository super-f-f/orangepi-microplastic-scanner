# -*- coding: utf-8 -*-
"""诊断：重建目标的类别 vs 板端框的类别，找出「板端说是纤维、重建却算颗粒」的目标。"""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import csv
from rebuild_masks import load_board_boxes

root = os.path.join(HERE, '..')
boxes = load_board_boxes(os.path.join(HERE, '..', '..', 'C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-29_荧光扫描', '第二组', '_中间数据', 'particles_板端框与局部面积.csv'))
print('板端框', len(boxes), '其中纤维', sum(1 for b in boxes if '纤' in (b.get('cls') or '')))

rows = []
try:
    with open(root + '/04_表格/重建_目标表.csv', encoding='utf-8-sig', newline='') as fp:
        rows = list(csv.DictReader(fp))
except OSError as e:
    sys.exit('读不到目标表: %s' % e)
print('重建目标', len(rows))

# 每个重建目标覆盖了几个板端框、其中几个是纤维
for r in rows:
    x1, y1 = int(r['x_px']), int(r['y_px'])
    x2, y2 = x1 + int(r['w_px']), y1 + int(r['h_px'])
    nf = nb = 0
    for b in boxes:
        if x1 <= b['cx_px'] <= x2 and y1 <= b['cy_px'] <= y2:
            nb += 1
            if '纤' in (b.get('cls') or ''):
                nf += 1
    r['_nf'] = nf
    r['_nb'] = nb

mismatch = [r for r in rows if int(r['_nf']) >= 1 and r['cat'] != '纤维']
print('\n板端判纤维但重建算成颗粒的:', len(mismatch))
mismatch.sort(key=lambda d: -int(d['_nf']))
for r in mismatch[:20]:
    print('  code %-6s cat %-4s aspect %5.2f long %6.1fµm eqd %5.1f 板端框 %d(纤维%d) bbox %s,%s %sx%s'
          % (r['code'], r['cat'], float(r['aspect']), float(r['long_um']),
             float(r['eq_d_um']), r['_nb'], r['_nf'], r['x_px'], r['y_px'], r['w_px'], r['h_px']))

fib = [r for r in rows if r['cat'] == '纤维']
print('\n重建判为纤维的', len(fib), '个，aspect 分布:')
for r in sorted(fib, key=lambda d: -float(d['aspect']))[:15]:
    print('  code %-6s aspect %5.2f long %6.1fµm 板端框 %d(纤维%d) bbox %s,%s %sx%s'
          % (r['code'], float(r['aspect']), float(r['long_um']),
             r['_nb'], r['_nf'], r['x_px'], r['y_px'], r['w_px'], r['h_px']))

# aspect 分布总览
import collections
h = collections.Counter()
for r in rows:
    a = float(r['aspect'])
    h[min(int(a * 2) / 2.0, 6.0)] += 1
print('\naspect 分布（下限）:', dict(sorted(h.items())))