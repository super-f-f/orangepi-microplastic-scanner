# -*- coding: utf-8 -*-
"""产出物：把 64 格扫描图里的颗粒，变成一份带毫米坐标和归属格号的 CSV。

这是「拼接」之后的那半件事。两者共用同一套坐标（`webapp/grid_geom.py`），
所以拼图上的位置和 CSV 里的坐标永远是对得上的 —— 不会出现
「图上看着在中间，CSV 却写在边上」这种扯不清的问题。

核心规则（来自 `0920/待做_增量扫描与拼接_需求.md` §3）
----------------------------------------------------
**检测和裁切分开做，靠归属规则而不是去重算法保证「一个颗粒只算一次」：**

    ① 在每一格的完整原图上做检测      ← 颗粒是完整的，检测本来就最准
    ② 取颗粒质心 → 换算成样品毫米坐标
    ③ 质心落在哪一格就算哪一格        ← 一个质心只落一格，天然唯一
    ④ 裁切/拼图只用来给人看，不影响任何统计

额外的一层：**跨格重复合并**。若 FOV 大于格距，同一个颗粒会在相邻两格
都被检出，换算成毫米后两点非常接近 → 按 `--dedup-mm` 合并成一条
（保留置信度高的那条）。FOV ≤ 格距时这条几乎不触发。

用法
----
    # 电脑上，用已有扫描结果离线跑（不需要板子/相机）
    python tools/export_particles.py --dir saomiao/2026-11-14_1956

    # 板端结果目录（grid_rXX_cYY.jpg 命名）
    python tools/export_particles.py --dir out/vis --session out/vis/scan_session.json

    # FOV 实测后再跑，坐标才是真的
    python tools/export_particles.py --dir out/vis --fov-mm 3.5

输出
----
    particles.csv          每个颗粒一行（类别/面积/毫米坐标/归属格号）
    particles_marked.jpg   拼接图 + 每个颗粒的质心与格线（给人看）
    particles_report.txt   统计与自检（含覆盖能力警告）

CSV 列（给 Excel 直接看，utf-8-sig 不会乱码）
    id, 类别, 置信度, 面积_px, 面积_mm2, 等效直径_mm, 格号, X_mm, Y_mm, 来源格, 备注
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)                 # 为了 import detect_offline
sys.path.insert(0, os.path.join(ROOT, 'C:/Desktop/gongke/orangepi_2026_0803/01_程序与模型/webapp'))

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except (AttributeError, OSError):
    pass

try:
    from grid_geom import GridGeom, parse_cell_key
except ImportError as exc:               # pragma: no cover
    sys.exit('找不到 webapp/grid_geom.py：{}'.format(exc))

_GRID_RE = re.compile(r'^grid_r(\d+)_c(\d+)(_mark)?\.(jpg|jpeg|png)$', re.I)
# saomiao/index.txt 的行：01.jpg = 第 1 行 第 1 列 (grid_r01_c01)
_INDEX_RE = re.compile(r'(\S+\.jpe?g)\s*=\s*第\s*(\d+)\s*行\s*第\s*(\d+)\s*列', re.I)


# ---------------------------------------------------------------- 文件解析
def resolve_cells(directory):
    """把目录里的图变成 {(row, col): 原图路径}，两种命名都认。

    板端结果目录：grid_r01_c01.jpg（文件名直接带行列）
    回传目录：    01.jpg + index.txt（映射写在 index.txt 里）
    """
    cells = {}
    try:
        names = sorted(os.listdir(directory))
    except OSError as exc:
        print('目录读不了（{}）'.format(exc))
        return cells
    for name in names:
        m = _GRID_RE.match(name)
        if not m or m.group(3):          # 跳过 _mark 标注图
            continue
        cells[(int(m.group(1)), int(m.group(2)))] = os.path.join(directory, name)

    if not cells:
        idx = os.path.join(directory, 'index.txt')
        if os.path.isfile(idx):
            try:
                with open(idx, encoding='utf-8', errors='replace') as f:
                    lines = f.readlines()
            except OSError as exc:
                print('index.txt 读不了（{}），按无映射处理'.format(exc))
                lines = []
            for line in lines:
                m = _INDEX_RE.search(line)
                if not m:
                    continue
                p = os.path.join(directory, m.group(1))
                if os.path.isfile(p):
                    cells[(int(m.group(2)), int(m.group(3)))] = p
    return cells


def guess_size(cells):
    """从任意一张图读出 (宽, 高)。"""
    for p in cells.values():
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is not None:
            h, w = img.shape[:2]
            return w, h
    return None, None


# ---------------------------------------------------------------- 几何与去重
def centroid_of(mask, box):
    """掩膜质心 (u, v)；掩膜空（模型给了框没给有效像素）就退化成框中心。"""
    if mask is not None and mask.any():
        ys, xs = np.nonzero(mask)
        return float(xs.mean()), float(ys.mean()), int(mask.sum())
    x1, y1, x2, y2 = [float(v) for v in box]
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0, int(max(0.0, (x2 - x1) * (y2 - y1)))


def dedup_by_position(items, tol_mm):
    """按毫米坐标合并「同一个颗粒被相邻格各拍一次」的重复。

    用网格桶做近邻查询（颗粒总量几千级，O(n²) 没必要）。
    保留置信度高的那条；`merged_from` 记录合并了几条，方便核查。
    """
    if tol_mm <= 0 or len(items) < 2:
        return items
    order = sorted(items, key=lambda d: -d['conf'])
    buckets = {}
    kept = []
    for it in order:
        bx = int(np.floor(it['x_mm'] / tol_mm))
        by = int(np.floor(it['y_mm'] / tol_mm))
        hit = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for other in buckets.get((bx + dx, by + dy), ()):
                    if (other['x_mm'] - it['x_mm']) ** 2 + \
                       (other['y_mm'] - it['y_mm']) ** 2 < tol_mm ** 2:
                        hit = other
                        break
                if hit:
                    break
            if hit:
                break
        if hit is not None:
            hit['merged_from'].append(it['from_cell'])
            continue
        buckets.setdefault((bx, by), []).append(it)
        kept.append(it)
    return kept


# ---------------------------------------------------------------- 画图
def render(cells, geom, particles, out_path, scale):
    """拼接图 + 每个颗粒质心 + 格线，用来肉眼核对坐标对不对。"""
    tw, th = geom.tile_w, geom.tile_h
    cw, ch = geom.canvas_size()
    canvas = np.zeros((ch, cw, 3), np.uint8)
    for (r, c), p in cells.items():
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            continue
        if img.shape[:2] != (th, tw):
            img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        x0, y0 = geom.cell_origin_px(r, c)
        canvas[y0:y0 + th, x0:x0 + tw] = img

    # 格线 + 行列号
    for r in range(1, geom.rows + 1):
        for c in range(1, geom.cols + 1):
            x0, y0 = geom.cell_origin_px(r, c)
            cv2.rectangle(canvas, (x0, y0), (x0 + tw - 1, y0 + th - 1),
                          (70, 90, 90), 1)
            cv2.putText(canvas, 'R{}C{}'.format(r, c), (x0 + 4, y0 + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 220, 220), 1)

    # 颗粒质心：全局像素 ← 毫米
    for i, p in enumerate(particles, 1):
        gx = p['x_mm'] / geom.mm_per_px + tw / 2.0
        gy = p['y_mm'] / geom.mm_per_px + th / 2.0
        cv2.circle(canvas, (int(gx), int(gy)), 6, (60, 120, 255), 2)
        cv2.putText(canvas, str(i), (int(gx) + 7, int(gy) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 220, 255), 1)

    if scale and abs(scale - 1.0) > 1e-6:
        canvas = cv2.resize(canvas, None, fx=scale, fy=scale,
                            interpolation=cv2.INTER_AREA)
    cv2.imwrite(out_path, canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return canvas.shape[1], canvas.shape[0]


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser(
        description='扫描图 → 颗粒 CSV（毫米坐标 + 归属格号）')
    ap.add_argument('--dir', default=None, help='图片目录，默认取 saomiao 最新一轮')
    ap.add_argument('--session', default=None,
                    help='scan_session.json，默认在 --dir 里找')
    ap.add_argument('--model', default='fluo', choices=['fluo', 'vis'])
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--iou', type=float, default=0.45)
    ap.add_argument('--preproc', default='auto',
                    choices=['auto', 'rgb', 'bgr', 'gray', 'g3', 'clahe'])
    ap.add_argument('--pitch-mm', type=float, default=None,
                    help='格距，默认从 session 读，读不到用 2.5')
    ap.add_argument('--fov-mm', type=float, default=None,
                    help='实测视野宽度（毫米）。不给则按「一帧一格」占位，'
                         '坐标和面积都是假设值（报告里会标记）')
    ap.add_argument('--dedup-mm', type=float, default=None,
                    help='跨格重复合并的距离阈值（毫米）。默认 = 格距×0.05≈0.125mm，'
                         '给 0 关闭')
    ap.add_argument('--limit', type=int, default=0, help='只跑前 N 格（调试用）')
    ap.add_argument('--scale', type=float, default=0.25, help='标记图输出缩放')
    ap.add_argument('--out', default=None, help='输出目录，默认 <dir>/particles')
    ap.add_argument('--no-viz', action='store_true', help='不生成标记图（省时间）')
    args = ap.parse_args()

    # ---- 图源 ----
    src = args.dir
    if src is None:
        rounds = sorted(p for p in
                        __import__('glob').glob(os.path.join(ROOT, 'C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-14_扫描与离线验证/扫描批次', '*'))
                        if os.path.isdir(p))
        if not rounds:
            sys.exit('没找到 saomiao 目录，用 --dir 指定')
        src = rounds[-1]
    src = os.path.abspath(src)
    if not os.path.isdir(src):
        sys.exit('目录不存在: {}'.format(src))

    cells = resolve_cells(src)
    if not cells:
        sys.exit('{} 里没找到可识别的扫描图（grid_rXX_cYY.jpg 或 index.txt+NN.jpg）'
                 .format(src))
    if args.limit:
        cells = dict(sorted(cells.items())[:args.limit])
    print('图源 {}  共 {} 格'.format(src, len(cells)))

    # ---- 几何：像素 ↔ 毫米 的唯一真源 ----
    tw, th = guess_size(cells)
    if tw is None:
        sys.exit('图一张都读不出来')
    session = args.session or os.path.join(src, 'scan_session.json')
    pitch = args.pitch_mm
    rows = max(r for r, _ in cells)
    cols = max(c for _, c in cells)
    if os.path.isfile(session):
        try:
            geo_from_file = GridGeom.from_session(session, fov_mm=args.fov_mm,
                                                  tile_w=tw, tile_h=th)
            pitch = pitch or geo_from_file.pitch_mm
            rows = max(rows, geo_from_file.rows)
            cols = max(cols, geo_from_file.cols)
        except (OSError, ValueError) as exc:
            print('读 session 失败（用默认格距）: {}'.format(exc))
    geom = GridGeom(rows=rows, cols=cols, tile_w=tw, tile_h=th,
                    pitch_mm=pitch or 2.5, fov_mm=args.fov_mm)
    print('几何 {}'.format(geom.describe()))
    if not geom.fov_is_measured:
        print('  ⚠ FOV 未标定：mm_per_px 用的是占位假设（一帧一格）。'
              '面积和坐标能看趋势，不能当结论。实测后加 --fov-mm 重跑。')

    # ---- 模型 ----
    try:
        import onnxruntime as ort
        from detect_offline import MODELS, NAMES, run
    except ImportError as exc:
        sys.exit('离线推理依赖缺失：{}（需要 onnxruntime + tools/detect_offline.py）'
                 .format(exc))
    try:
        sess = ort.InferenceSession(MODELS[args.model],
                                    providers=['CPUExecutionProvider'])
    except Exception as exc:  # noqa: BLE001
        sys.exit('模型加载失败：{}（{}）'.format(MODELS[args.model], exc))
    print('模型 {}  conf={} iou={} preproc={}'
          .format(os.path.basename(MODELS[args.model]), args.conf, args.iou,
                  args.preproc))

    dedup_mm = args.dedup_mm
    if dedup_mm is None:
        dedup_mm = geom.pitch_mm * 0.05

    # ---- 逐格检测 → 质心 → 毫米 → 归属格 ----
    raw_items, per_cell = [], {}
    failed = []
    for (r, c), path in sorted(cells.items()):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            failed.append((r, c, '读不出图'))
            per_cell[(r, c)] = 0
            continue
        try:
            dets = run(img, sess, args.conf, args.iou, args.preproc)
        except Exception as exc:  # noqa: BLE001 —— 单格炸不中断整轮
            failed.append((r, c, str(exc)[:80]))
            per_cell[(r, c)] = 0
            continue
        per_cell[(r, c)] = len(dets)
        for cls, conf, box, mask in dets:
            u, v, area_px = centroid_of(mask, box)
            x_mm, y_mm = geom.px_to_mm(r, c, u, v)
            cell = geom.mm_to_cell(x_mm, y_mm)
            raw_items.append({
                'cls': int(cls), 'conf': float(conf),
                'area_px': area_px, 'u': u, 'v': v,
                'x_mm': x_mm, 'y_mm': y_mm,
                'from_cell': (r, c),
                'cell': cell,
                'merged_from': [],
            })
        print('  r{:02d}c{:02d} 检出 {:2d}'.format(r, c, len(dets)))

    if not raw_items:
        print('\n一个颗粒都没检出。先确认预处理：--preproc g3 / clahe 试一轮；'
              '如仍为 0，检查相机白平衡（见 今晚情况_2026-11-14.md §10）。')

    # ---- 跨格去重 ----
    kept = dedup_by_position(raw_items, dedup_mm)
    merged_n = sum(len(p['merged_from']) for p in kept)

    # ---- 归属格整理：越界的单独标记 ----
    for p in kept:
        if p['cell'] is None:
            p['cell_label'] = '越界'
            p['note'] = '质心落在板外（格距/零点需复核）'
        else:
            r2, c2 = p['cell']
            p['cell_label'] = 'r{:02d}c{:02d}'.format(r2, c2)
            if p['cell'] != p['from_cell']:
                p['note'] = '质心归属到相邻格 r{:02d}c{:02d}'.format(*p['cell'])
            else:
                p['note'] = ''
        if p['merged_from']:
            extra = '合并 {} 次重复'.format(len(p['merged_from']))
            p['note'] = (p['note'] + '；' + extra) if p['note'] else extra

    kept.sort(key=lambda d: (d['cell'] or (99, 99), -d['conf']))

    # ---- 落盘 ----
    out_dir = args.out or os.path.join(src, 'particles')
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        sys.exit('输出目录建不了：{}'.format(exc))

    csv_path = os.path.join(out_dir, 'particles.csv')
    try:
        fp = open(csv_path, 'w', newline='', encoding='utf-8-sig')
    except OSError as exc:
        sys.exit('CSV 写不进去：{}'.format(exc))
    with fp as f:
        w = csv.writer(f)
        w.writerow(['id', '类别', '置信度', '面积_px', '面积_mm2', '等效直径_mm',
                    '格号', 'X_mm', 'Y_mm', '来源格', '备注'])
        for i, p in enumerate(kept, 1):
            w.writerow([
                i, NAMES.get(p['cls'], str(p['cls'])),
                '{:.3f}'.format(p['conf']), p['area_px'],
                '{:.6f}'.format(geom.area_mm2(p['area_px'])),
                '{:.4f}'.format(geom.equivalent_diameter_mm(p['area_px'])),
                p['cell_label'],
                '{:.4f}'.format(p['x_mm']), '{:.4f}'.format(p['y_mm']),
                'r{:02d}c{:02d}'.format(*p['from_cell']), p['note'],
            ])

    viz_size = None
    if not args.no_viz:
        try:
            viz_size = render(cells, geom, kept,
                              os.path.join(out_dir, 'particles_marked.jpg'),
                              args.scale)
        except (OSError, cv2.error) as exc:
            print('标记图生成失败（不影响 CSV）: {}'.format(exc))

    # ---- 报告 ----
    by_cls, by_cell = {}, {}
    for p in kept:
        by_cls[p['cls']] = by_cls.get(p['cls'], 0) + 1
        by_cell[p['cell_label']] = by_cell.get(p['cell_label'], 0) + 1
    areas = [p['area_px'] for p in kept]
    rep = []
    rep.append('=== 产出物统计 ===')
    rep.append('图源: {}'.format(src))
    rep.append('几何: {}'.format(geom.describe()))
    if not geom.fov_is_measured:
        rep.append('⚠ FOV 未标定 → mm_per_px 为占位值，坐标/面积仅作趋势参考')
    cov = geom.coverage()
    if not (cov['covers_x'] and cov['covers_y']):
        rep.append('⚠ 覆盖不足: X 漏拍 {:.2f}mm/格, Y 漏拍 {:.2f}mm/格'
                   '（FOV 小于格距，颗粒可能从未进入画面）'
                   .format(cov['gap_mm_x'], cov['gap_mm_y']))
    rep.append('')
    rep.append('有效格: {}/{}'.format(len(cells) - len(failed), geom.rows * geom.cols))
    if failed:
        rep.append('失败格: ' + ', '.join('r{:02d}c{:02d}({})'.format(r, c, why)
                                          for r, c, why in failed))
    rep.append('原始检出: {} 条'.format(len(raw_items)))
    rep.append('跨格合并: {} 条（阈值 {:.3f}mm）→ 最终 {} 个颗粒'
               .format(merged_n, dedup_mm, len(kept)))
    rep.append('')
    rep.append('按类别:')
    for cls, n in sorted(by_cls.items(), key=lambda kv: -kv[1]):
        rep.append('  {:<8} {:>5} 个'.format(NAMES.get(cls, str(cls)), n))
    if areas:
        rep.append('')
        rep.append('面积: 均值 {:.4f} mm2 / 中位 {:.4f} mm2 / 最大 {:.4f} mm2'
                   .format(geom.area_mm2(np.mean(areas)),
                           geom.area_mm2(np.median(areas)),
                           geom.area_mm2(max(areas))))
        rep.append('等效直径: 均值 {:.4f} mm（{:.1f} um）'
                   .format(geom.equivalent_diameter_mm(np.mean(areas)),
                           geom.equivalent_diameter_mm(np.mean(areas)) * 1000))
    rep.append('')
    rep.append('每格颗粒数:')
    for r in range(1, geom.rows + 1):
        line = []
        for c in range(1, geom.cols + 1):
            line.append('{:>3}'.format(by_cell.get('r{:02d}c{:02d}'.format(r, c), 0)))
        rep.append('  r{:02d} '.format(r) + ' '.join(line))
    n_out = by_cell.get('越界', 0)
    if n_out:
        rep.append('  越界: {} 个（质心落在板外，检查零点/格距）'.format(n_out))
    rep.append('')
    rep.append('产物:')
    rep.append('  {}'.format(csv_path))
    if viz_size:
        rep.append('  {}{}  (×{})'.format(
            os.path.join(out_dir, 'particles_marked.jpg'),
            '', args.scale))

    text = '\n'.join(rep)
    print('\n' + text)
    try:
        with open(os.path.join(out_dir, 'particles_report.txt'), 'w',
                  encoding='utf-8') as f:
            f.write(text + '\n')
    except OSError as exc:               # 报告写不出不该让 CSV 白跑
        print('报告写不进去（{}），CSV 已生成'.format(exc))
    return 0


if __name__ == '__main__':
    sys.exit(main())
