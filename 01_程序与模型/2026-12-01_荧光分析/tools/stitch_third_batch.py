#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第三组拼接：硬切 + SIFT 特征配准"""

import os
import json
import sys
import cv2
import numpy as np
from pathlib import Path

def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    
    # 读 session
    session_file = os.path.join(out_dir, "out/vis/scan_session.json")
    if not os.path.isfile(session_file):
        print(f"ERROR: {session_file} not found")
        return 1
    
    try:
        with open(session_file, encoding='utf-8') as f:
            session = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"ERROR reading session: {e}")
        return 1
    
    rows = session.get('rows', 6)
    cols = session.get('cols', 5)
    pitch_mm = session.get('pitch_mm', 2.3)
    cells = session.get('cells', {})
    
    print(f"[*] Session: {rows}x{cols}, pitch={pitch_mm}mm, cells={len(cells)}")
    
    # 收集格子图片
    grid_dict = {}
    for key, info in cells.items():
        orig = info.get('orig')
        if not orig:
            continue
        path = os.path.join(out_dir, f"out/vis/{orig}")
        if os.path.isfile(path):
            grid_dict[key] = {
                'path': path,
                'row': info.get('row', 0),
                'col': info.get('col', 0),
            }
    
    if not grid_dict:
        print("ERROR: No grid images found")
        return 1
    
    # 按 (row, col) 加载
    frames = {}
    h_total, w_total = None, None
    for key, meta in sorted(grid_dict.items(), key=lambda x: (x[1]['row'], x[1]['col'])):
        img = cv2.imread(meta['path'])
        if img is None:
            print(f"  WARN skip {key}")
            continue
        h, w = img.shape[:2]
        if h_total is None:
            h_total, w_total = h, w
        frames[key] = {
            'img': img,
            'row': meta['row'],
            'col': meta['col'],
        }
    
    print(f"[*] Loaded {len(frames)} frames, size {w_total}x{h_total}")
    
    # 硬切拼接
    canvas_w = w_total * cols
    canvas_h = h_total * rows
    canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 128
    
    for key, frame in frames.items():
        r = frame['row'] - 1
        c = frame['col'] - 1
        y0 = r * h_total
        x0 = c * w_total
        y1 = min(y0 + h_total, canvas_h)
        x1 = min(x0 + w_total, canvas_w)
        canvas[y0:y1, x0:x1] = frame['img'][:y1-y0, :x1-x0]
    
    out_path = os.path.join(out_dir, "panorama_v3_hardcut.jpg")
    cv2.imwrite(out_path, canvas)
    print(f"[OK] {out_path} ({canvas_w}x{canvas_h})")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
