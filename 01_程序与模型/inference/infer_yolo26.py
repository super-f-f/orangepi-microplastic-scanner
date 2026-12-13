# -*- coding: utf-8 -*-
"""
YOLO26s 推理脚本（Orange Pi AIpro 20T · MindSpore Lite）
用法: python3 infer_yolo26.py [模型.om] [图片路径] [可选: 输出图片路径]
依赖: mindspore_lite (CANN 自带环境, HwHiAiUser 的 (base) 下)

YOLO26s 端到端输出: (1, 300, 6)
  每行 = [x1, y1, x2, y2, confidence, class_id]（左上+右下，像素坐标，需还原 letterbox）
"""
import sys
import numpy as np
import cv2


def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    """等比缩放 + 填充，返回 (padded_img, ratio, (dw, dh))"""
    shape = img.shape[:2]  # (h, w)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw, dh = dw // 2, dh // 2
    img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=color)
    return img, r, (dw, dh)


def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else "best.om"
    img_path = sys.argv[2] if len(sys.argv) > 2 else "test.jpg"
    out_path = sys.argv[3] if len(sys.argv) > 3 else "out.jpg"

    import mindspore_lite as mslite

    # 1. 加载模型（不传 context，build 时自动用本机 Ascend 设备）
    model = mslite.Model()
    model.build_from_file(model_path, mslite.ModelType.MINDIR)

    # 2. 读取并预处理图片
    img0 = cv2.imread(img_path)
    if img0 is None:
        print("无法读取图片:", img_path)
        sys.exit(1)
    img, ratio, (dw, dh) = letterbox(img0, (640, 640))
    img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR->RGB + HWC->CHW
    img = np.ascontiguousarray(img).astype(np.float32) / 255.0
    tensor = np.expand_dims(img, 0)  # (1,3,640,640)

    # 3. 推理
    inputs = [mslite.Tensor(tensor)]
    outputs = model.predict(inputs)
    pred = outputs[0].get_data_to_numpy()  # (1,300,6)
    print("原始输出 shape:", pred.shape)
    print("输出个数:", len(outputs))

    # 4. 解析 (1,300,6)：过滤置信度，model_1 输出为 [x1,y1,x2,y2,conf,cls]
    pred = np.squeeze(pred)  # (300,6)
    boxes, scores, clses = [], [], []
    for row in pred:
        x1p, y1p, x2p, y2p, conf, cls_id = row
        if conf <= 0.25:  # 置信度阈值
            continue
        # 还原 letterbox
        x1, y1 = (x1p - dw) / ratio, (y1p - dh) / ratio
        x2, y2 = (x2p - dw) / ratio, (y2p - dh) / ratio
        boxes.append([x1, y1, x2, y2])
        scores.append(conf)
        clses.append(int(cls_id))
        print(f"检测: cls={int(cls_id)} conf={conf:.3f} "
              f"box=({x1:.0f},{y1:.0f})-({x2:.0f},{y2:.0f})")

    # 5. 画框 + 保存
    for (x1, y1, x2, y2), conf, c in zip(boxes, scores, clses):
        cv2.rectangle(img0, (int(x1), int(y1)), (int(x2), int(y2)),
                      (0, 255, 0), 2)
        cv2.putText(img0, f"cls{c} {conf:.2f}", (int(x1), int(y1) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imwrite(out_path, img0)
    print(f"共检测 {len(boxes)} 个目标，结果已保存: {out_path}")


if __name__ == "__main__":
    main()