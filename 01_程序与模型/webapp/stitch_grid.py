# -*- coding: utf-8 -*-
"""8×8 逐格扫描结果拼接 —— 把 grid_rXX_cYY.jpg 按格位拼成一张大图。

用法（板端）：
    /usr/local/miniconda3/bin/python3 stitch_grid.py --dir <结果目录>
    /usr/local/miniconda3/bin/python3 stitch_grid.py --dir <结果目录> --fov-mm 3.5 --label

不依赖特征匹配：格子是机械等间距定位的，直接按 (row, col) 平铺即可。
S 形扫法（偶数行反向）不影响拼接，因为文件名里带的是真实行列号。

几何全部来自 `grid_geom.GridGeom`（像素↔毫米↔格号的唯一真源），
本文件只负责「把图贴上去」和「写报告」。

输出：
    stitched.jpg          —— 原图拼接
    stitched_mark.jpg     —— 标注图（检测框）拼接
    stitched_report.txt   —— 每格 det 数 / 缺失统计 / 几何自检

2026-11-15 修：
    旧版在 `--overlap>0` 时用 `(c-1)*tile_w` 做步长、却只填 `tile_w-overlap`
    宽，于是每格之间留一条 overlap 像素宽的黑缝（拼出来一条条竖纹）。
    步长现在由 GridGeom.step_x = tile_w - overlap_x 给出，缝隙消失。
"""
import argparse
import json
import os
import re
import sys

import cv2
import numpy as np

try:                                    # 包内导入（本地 webapp/）
    from .grid_geom import GridGeom, parse_cell_key
except ImportError:                     # 平目录导入（板端 ~/microscope_app/）
    from grid_geom import GridGeom, parse_cell_key

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except (AttributeError, OSError):
    pass

_NAME_RE = re.compile(r'^grid_r(\d+)_c(\d+)(_mark)?\.(jpg|jpeg|png)$', re.I)
# 回传目录的 index.txt：01.jpg = 第 1 行 第 1 列 (grid_r01_c01)
_INDEX_RE = re.compile(r'(\S+\.jpe?g)\s*=\s*第\s*(\d+)\s*行\s*第\s*(\d+)\s*列', re.I)


def scan_files(directory):
    """返回 {(row, col): {'raw': path, 'mark': path}}，目录读不了返回空 dict。

    两种命名都认：
      - 板端结果目录：grid_r01_c01.jpg / grid_r01_c01_mark.jpg
      - 回传目录：    01.jpg / 01_mark.jpg + index.txt（映射在里面）
    """
    found = {}
    try:
        names = sorted(os.listdir(directory))
    except OSError as exc:
        print('目录读不了（{}），按空结果处理'.format(exc))
        return found
    for name in names:
        m = _NAME_RE.match(name)
        if not m:
            continue
        r, c = int(m.group(1)), int(m.group(2))
        slot = found.setdefault((r, c), {})
        slot['mark' if m.group(3) else 'raw'] = os.path.join(directory, name)

    if not found:                        # 回传目录：靠 index.txt 建映射
        idx = os.path.join(directory, 'index.txt')
        if os.path.isfile(idx):
            try:
                with open(idx, encoding='utf-8', errors='replace') as f:
                    lines = f.readlines()
            except OSError as exc:
                print('index.txt 读不了（{}）'.format(exc))
                lines = []
            for line in lines:
                m = _INDEX_RE.search(line)
                if not m:
                    continue
                r, c = int(m.group(2)), int(m.group(3))
                stem = os.path.splitext(m.group(1))[0]
                for suffix, key in (('', 'raw'), ('_mark', 'mark')):
                    p = os.path.join(directory, stem + suffix + '.jpg')
                    if os.path.isfile(p):
                        found.setdefault((r, c), {})[key] = p
    return found


def probe_tile_size(found, key):
    """探测单格真实像素尺寸：取出现次数最多的那个尺寸。

    拼图前必须知道这个数，因为 GridGeom 的毫米换算全建立在它上面。
    读不出图返回 (None, None)。
    """
    sizes = {}
    for slot in found.values():
        p = slot.get(key)
        if not p:
            continue
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            continue
        sizes[img.shape[:2]] = sizes.get(img.shape[:2], 0) + 1
    if not sizes:
        return None, None
    th, tw = max(sizes.items(), key=lambda kv: kv[1])[0]
    return int(tw), int(th)


def build(found, geom, key, label, missing_color, mm_map=None, scale=1.0):
    """拼一张。返回 (canvas, missing_list)。

    geom:    GridGeom，提供格数/尺寸/重叠/画布布局
    mm_map:  {(row, col): (x_mm, y_mm)}，只在 label=True 时用于在每格标出
             相对原点的毫米坐标（原点 = 第 1 行第 1 格格心）
    """
    rows, cols = geom.rows, geom.cols
    tw, th = geom.tile_w, geom.tile_h
    cw, ch = geom.canvas_size()
    canvas = np.zeros((ch, cw, 3), np.uint8)
    missing = []
    for r in range(1, rows + 1):
        for c in range(1, cols + 1):
            x0, y0 = geom.cell_origin_px(r, c)
            p = (found.get((r, c)) or {}).get(key)
            img = cv2.imread(p, cv2.IMREAD_COLOR) if p else None
            if img is None:
                missing.append((r, c))
                canvas[y0:y0 + th, x0:x0 + tw] = missing_color
                cv2.putText(canvas, 'MISSING R{}C{}'.format(r, c),
                            (x0 + 20, y0 + th // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                continue
            if img.shape[:2] != (th, tw):
                img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
            # 裁掉与下一格重叠的部分；末列/末行不裁（后面没有格子接上去）
            keep_w = tw if c == cols else geom.step_x
            keep_h = th if r == rows else geom.step_y
            piece = img[:keep_h, :keep_w]
            canvas[y0:y0 + piece.shape[0], x0:x0 + piece.shape[1]] = piece

    # 先缩放再画标注：否则 0.25 缩放下字和框会一起糊成一团
    if scale and abs(scale - 1.0) > 1e-6:
        canvas = cv2.resize(
            canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    if label:
        # 标注尺寸跟着 scale 走，保证无论缩多少，屏幕上看到的粗细一致
        bw = max(1, int(round(2 * scale)))
        thick = max(1, int(round(1.6 * scale)))
        fs = 0.40 * scale
        for r in range(1, rows + 1):
            for c in range(1, cols + 1):
                # 画布坐标 → 缩放后坐标
                gx0, gy0 = geom.cell_origin_px(r, c)
                x0, y0 = int(round(gx0 * scale)), int(round(gy0 * scale))
                w, h = int(round(tw * scale)), int(round(th * scale))
                cv2.rectangle(canvas, (x0, y0), (x0 + w - 1, y0 + h - 1),
                              (0, 200, 255), bw)
                txt = 'R{}C{}'.format(r, c)
                (tw_t, th_t), _ = cv2.getTextSize(
                    txt, cv2.FONT_HERSHEY_SIMPLEX, fs, thick)
                cv2.rectangle(canvas, (x0, y0), (x0 + tw_t + 6, y0 + th_t + 8),
                              (0, 0, 0), -1)
                cv2.putText(canvas, txt, (x0 + 3, y0 + th_t + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 255), thick)
                # 第二行：这一格相对原点的毫米坐标
                pos = (mm_map or {}).get((r, c))
                if pos is None:
                    pos = geom.cell_center_mm(r, c)
                txt2 = 'X{:.1f} Y{:.1f}mm'.format(float(pos[0]), float(pos[1]))
                (tw2, th2), _ = cv2.getTextSize(
                    txt2, cv2.FONT_HERSHEY_SIMPLEX, fs * 0.9, thick)
                cv2.rectangle(canvas, (x0, y0 + th_t + 8),
                              (x0 + tw2 + 6, y0 + th_t + th2 + 14), (0, 0, 0), -1)
                cv2.putText(canvas, txt2, (x0 + 3, y0 + th_t + th2 + 11),
                            cv2.FONT_HERSHEY_SIMPLEX, fs * 0.9,
                            (120, 255, 120), thick)

    return canvas, missing


def main():
    ap = argparse.ArgumentParser(description='8×8 逐格扫描拼接')
    ap.add_argument('--dir', default='.',
                    help='逐格图片所在目录（含 grid_rXX_cYY.jpg）')
    ap.add_argument('--rows', type=int, default=8)
    ap.add_argument('--cols', type=int, default=8)
    ap.add_argument('--overlap', type=int, default=None,
                    help='相邻格重叠像素，裁掉每格右侧/下侧这么多（默认由 FOV 推，无 FOV 则不裁）')
    ap.add_argument('--fov-mm', type=float, default=None,
                    help='实测视野宽度（毫米）。给了它就会自动算重叠像素和 mm/px，'
                         '拼出来的网格坐标才是真的；不给则按「一帧一格」占位')
    ap.add_argument('--scale', type=float, default=1.0,
                    help='输出缩放，大图存不下时用 0.5')
    ap.add_argument('--label', action='store_true', help='画出格线 + 行列号 + 毫米坐标')
    ap.add_argument('--out', default='stitched.jpg')
    ap.add_argument('--session', default=None,
                    help='scan_session.json，用于读格距/图尺寸/每格 det 统计（可省）')
    ap.add_argument('--pitch-mm', type=float, default=None,
                    help='格距（毫米）。默认从 scan_session.json 读，读不到用 2.5')
    args = ap.parse_args()

    d = os.path.abspath(args.dir)
    if not os.path.isdir(d):
        sys.exit('目录不存在: {}'.format(d))

    found = scan_files(d)
    if not found:
        sys.exit('{} 里没有 grid_rXX_cYY.jpg，先跑一遍扫描。'.format(d))
    print('找到 {} 格文件（应 {} 格）'.format(len(found), args.rows * args.cols))

    # ---- 1. 读进度 JSON：格距 + 每格 det 数 + 每格毫米坐标 ----
    det_map = {}
    mm_map = {}
    pitch_mm = args.pitch_mm
    session_path = args.session or os.path.join(d, 'scan_session.json')
    sj = {}
    if os.path.isfile(session_path):
        try:
            with open(session_path, encoding='utf-8') as f:
                sj = json.load(f)
            cells = sj.get('cells') or {}
            if pitch_mm is None and sj.get('pitch_mm'):
                pitch_mm = float(sj['pitch_mm'])
            for k, v in cells.items():
                det_map[k] = int(v.get('det', 0) or 0)
                r_i, c_i = parse_cell_key(k)
                if r_i is None:
                    continue
                mm_map[(r_i, c_i)] = (float(v.get('x_mm', 0.0) or 0.0),
                                      float(v.get('y_mm', 0.0) or 0.0))
        except Exception as e:  # noqa: BLE001 —— 进度文件坏了不该阻断出图
            print('读进度 JSON 失败（忽略）: {}'.format(e))
    if pitch_mm is None:
        pitch_mm = 2.5

    # ---- 2. 建几何：图尺寸用实测众数，不是硬编码 ----
    tw, th = probe_tile_size(found, 'raw')
    if tw is None:
        sys.exit('逐格原图一张都读不出来，检查文件是否损坏')
    rows = int(sj.get('rows') or args.rows)
    cols = int(sj.get('cols') or args.cols)
    geom = GridGeom(rows=rows, cols=cols, tile_w=tw, tile_h=th,
                    pitch_mm=pitch_mm, fov_mm=args.fov_mm,
                    overlap_x=args.overlap or 0, overlap_y=args.overlap or 0)
    print('几何: {}'.format(geom.describe()))

    base, ext = os.path.splitext(args.out)
    report = ['几何: ' + geom.describe()]
    cov = geom.coverage()
    if not cov['covers_x'] or not cov['covers_y']:
        report.append('⚠ 覆盖不足: X 每格漏拍 {:.2f}mm / Y 每格漏拍 {:.2f}mm'
                      .format(cov['gap_mm_x'], cov['gap_mm_y']))
        report.append('  → 这是采集参数问题（FOV 小于格距），拼图无法弥补；'
                      '要加行数/列数或减小格距')

    # ---- 3. 拼原图 ----
    canvas, missing = build(found, geom, 'raw', args.label, (40, 40, 40),
                            mm_map, args.scale)
    if canvas is not None:
        out_raw = base + ext
        cv2.imwrite(out_raw, canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print('已写 {}  ({}×{})'.format(out_raw, canvas.shape[1], canvas.shape[0]))
        report.append('原图拼接: {}  {}x{}'.format(
            os.path.basename(out_raw), canvas.shape[1], canvas.shape[0]))
    else:
        print('逐格原图一张都没读到（{}.jpg 缺失）'.format('grid_rXX_cYY'))
    del canvas

    # ---- 4. 拼标注图 ----
    marks = {k: v for k, v in found.items() if 'mark' in v}
    if marks:
        canvas, _missing_mark = build(marks, geom, 'mark', args.label,
                                      (20, 20, 60), mm_map, args.scale)
        if canvas is not None:
            out_mark = base + '_mark' + ext
            cv2.imwrite(out_mark, canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
            print('已写 {}  ({}×{})'.format(out_mark, canvas.shape[1],
                                           canvas.shape[0]))
            report.append('标注图拼接: {}'.format(os.path.basename(out_mark)))
        del canvas
    else:
        print('没有 _mark 图，跳过标注拼接')

    # ---- 5. 统计 ----
    total_det = sum(det_map.values())
    empty = [k for k, v in det_map.items() if v == 0]
    report.append('')
    report.append('有效格数: {}/{}'.format(
        rows * cols - len(missing), rows * cols))
    if missing:
        report.append('缺失格: ' + ', '.join('r{:02d}c{:02d}'.format(r, c)
                                            for r, c in missing))
    report.append('检出总数: {}'.format(total_det))
    report.append('零检出格: {} 个{}'.format(
        len(empty), ('  ' + ', '.join(sorted(empty))) if empty else ''))
    if det_map and total_det == 0:
        # 板上旧预处理（BGR→RGB）会把当前相机图像变成「红通道全黑」，恒 0 检出。
        # 详见 今晚情况_2026-11-14.md §10。拼图不受影响，但统计不能当真。
        report.append('⚠ 本 session 的 det 全为 0 —— 板上推理多半是预处理丢通道'
                     '（见 今晚情况_2026-11-14.md §10）；'
                     '重新出数用 tools/export_particles.py（会自己重跑推理）')
    text = '\n'.join(report)
    print('\n' + text)
    try:
        with open(base + '_report.txt', 'w', encoding='utf-8') as f:
            f.write(text + '\n')
    except OSError as exc:               # 只读目录 / 磁盘满 → 别把已出的图弄丢
        print('报告写不进去（{}），拼接图已生成'.format(exc))


if __name__ == '__main__':
    main()
