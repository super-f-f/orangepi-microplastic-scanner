# -*- coding: utf-8 -*-
import os, sys, time
from collections import Counter
import numpy as np
import cv2
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, 'inference'))
from infer_seg_acl import SegInference
from yolo_seg_postprocess import seg_postprocess, draw_seg, CLASS_NAMES_SEG
import acl

def infer_one(infer, path, out_path, conf=0.25, iou=0.45):
    frame = cv2.imread(path)
    if frame is None:
        print('READ_FAIL', path); return None
    img, ratio, (dw, dh) = infer._letterbox(frame, (640, 640))
    img = img[:, :, ::-1].transpose(2, 0, 1)
    img = np.ascontiguousarray(img).astype(np.float32) / 255.0
    tensor = np.expand_dims(img, 0)
    out0, out1, infer_ms = infer.inference(tensor)
    boxes, scores, clses, masks = seg_postprocess(
        out0, out1, frame.shape[:2], ratio, dw, dh,
        conf_thres=conf, iou_thres=iou)
    cnt = Counter(CLASS_NAMES_SEG[c] for c in clses)
    draw_seg(frame, boxes, scores, clses, masks, class_names=CLASS_NAMES_SEG)
    cv2.imwrite(out_path, frame)
    info = 'det=%d %s infer=%.1fms' % (len(boxes), dict(cnt), infer_ms)
    print(os.path.basename(path), info, flush=True)
    return len(boxes)

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'vis'
    conf = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
    iou = float(sys.argv[3]) if len(sys.argv) > 3 else 0.45
    srcs = sys.argv[4:] or ['mock/microplastic.jpg']
    mdl = {'vis': 'models_0825/vis_seg.om', 'ir': 'models_0825/fluo_seg.om'}[mode]
    infer = SegInference(os.path.join(_HERE, mdl)); infer.init()
    outd = 'photo_test'; os.makedirs(outd, exist_ok=True)
    td = 0
    for s in srcs:
        if not os.path.exists(s):
            print('NO_SUCH', s, flush=True); continue
        r = infer_one(infer, s, os.path.join(outd, '%s_%s.jpg' % (mode, os.path.basename(s))), conf, iou)
        if r: td += r
    print('TOTAL_DET', td, flush=True)

if __name__ == '__main__':
    main()
