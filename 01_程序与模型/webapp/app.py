# -*- coding: utf-8 -*-
"""Flask 控制服务（唯一后端）— 浏览器 + PyQt 触摸界面共用
板端运行（先 export LD_LIBRARY_PATH 并用 /usr/local/miniconda3/bin/python3）：
    export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/lib64:$LD_LIBRARY_PATH
    cd <app目录>
    /usr/local/miniconda3/bin/python3 app.py --model model_1/best.om --camera 0
监听 0.0.0.0:8080；PC 浏览器访问 http://<板子IP>:8080
"""

import argparse
import io
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from datetime import datetime

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from camera import create_camera  # noqa: E402
from flask import Flask, Response, abort, jsonify, request, send_file  # noqa: E402
from scanner import ScanEngine  # noqa: E402
from stage_controller import StageController  # noqa: E402

app = Flask(__name__, static_folder="static")

# 三个全局在 main() 里赋值后才 start 服务，所以运行期永远不会是 None；
# 标注成具体类型（忽略“None 不能赋给非 Optional”的提示）后，下面所有
# ENGINE.xxx / STAGE.xxx 都不用每处加断言，pyright 也不再报一堆假错。
ENGINE: ScanEngine = None  # pyright: ignore[reportAssignmentType]
STAGE: StageController = None  # pyright: ignore[reportAssignmentType]
ARGS: argparse.Namespace = None  # pyright: ignore[reportAssignmentType]

# ---------- 扫描网格参数（2026-11-20 晚：镜头已能一帧盖住 4 小格） ----------
# 物理事实：计数板 8×8 小格、每小格 2.5mm（0918 实物量过），整板 20mm×20mm。
BOARD_CELLS = 8
CELL_PITCH_MM = 2.5
# 经测试，扫描参数改为 6 行 5 列、步距 2.3mm，获得最优拼接效果
# （Y 重叠 60%+ 以确保垂直边配准），单次约 30 帧，完整覆盖且无缝隙。
CELLS_PER_FRAME = 2
SCAN_COLS = 5  # 改为 5 列
SCAN_ROWS = 6  # 改为 6 行
SCAN_PITCH_MM = 2.3  # 改为 2.3mm 步距


def _release_camera_if_idle():
    """逐格扫描结束后释放摄像头（连续抓拍还在跑时不能抢设备）"""
    if ENGINE is not None and not ENGINE.running and not STAGE.status().get("scanning"):
        ENGINE.release_camera()


def _stop_engine_for_stage():
    """逐格扫描要独占摄像头。

    预览/连拍线程如果还在跑，它和 capture_once 会同时 read 同一个
    cv2.VideoCapture（两个线程抢一个设备），拿到的帧会乱。所以开扫前
    先停引擎、等它真的退出，再释放设备。
    """
    if ENGINE is None:
        return
    if ENGINE.running:
        ENGINE.stop()
        t0 = time.time()
        while ENGINE.running and time.time() - t0 < 3.0:
            time.sleep(0.05)
    ENGINE.release_camera()


# ---------- 页面 ----------
@app.route("/")
def index():
    return app.send_static_file("index.html")


# ---------- REST API ----------
@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify(ENGINE.status())


@app.route("/api/capabilities", methods=["GET"])
def api_capabilities():
    return jsonify({"stage_control": True, "batch_scan_isolation": True,
                    "per_scan_output": True, "sftp_layout": "grid-v1"})


@app.route("/api/mode", methods=["POST"])
def api_mode():
    """切换光源/模型（vis 可见光 / ir 荧光）。

    2026-11-29 加：触摸界面原来只在本地改 self.mode，后端根本没收到切换，
    而界面每秒用后端 mode 覆盖本地选择 —— 点「荧光」1 秒内就被弹回
    「可见光」，开扫时还带着错的模型。现在点一下就直接落到引擎。
    """
    data = request.get_json(force=True, silent=True) or {}
    mode = str(data.get("mode") or "").strip().lower()
    if STAGE.status().get("scanning"):
        return jsonify({"ok": False, "message": "扫描中不能切换采集模式。"})
    ok, msg = ENGINE.set_mode(mode)
    return jsonify({"ok": ok, "message": msg})


@app.route("/api/scan", methods=["POST"])
def api_scan():
    data = request.get_json(force=True, silent=True) or {}
    action = data.get("action", "start")
    if action == "start":
        if STAGE.status().get("scanning"):
            return jsonify({"ok": False, "message": "逐格扫描中，不能启动连续抓拍。"})
        if data.get("interval") is not None:
            ENGINE.interval = max(0.05, float(data["interval"]))
        if data.get("conf") is not None:
            ENGINE.conf = float(data["conf"])
        if data.get("iou") is not None:
            ENGINE.iou = float(data["iou"])
        # 分块推理：tile=0 关闭分块（整图推理）；不传则用当前模式的默认值
        if data.get("tile") is not None:
            ENGINE.tile = int(data["tile"])
        if data.get("overlap") is not None:
            ENGINE.overlap = int(data["overlap"])
        ok, msg = ENGINE.start(
            mode=data.get("mode", "") or None,
            preview=bool(data.get("preview", False)),
            # live=true → 预览也跑推理（只出框、不存图），给现场看检出情况用
            live_infer=bool(data.get("live", False)),
        )
        return jsonify({"ok": ok, "message": msg})
    if action == "stop":
        ok, msg = ENGINE.stop()
        return jsonify({"ok": ok, "message": msg})
    return jsonify({"ok": False, "message": "未知 action: {}".format(action)}), 400


# ---------- 载物台 API ----------
@app.route("/api/stage/status", methods=["GET"])
def api_stage_status():
    st = STAGE.status()
    # 扫描自然结束（done/stopped/error）后释放摄像头：连续抓拍未开时才动它
    if st.get("scan_state") in ("done", "stopped", "error"):
        _release_camera_if_idle()
    return jsonify(st)


@app.route("/api/stage/ping", methods=["GET"])
def api_stage_ping():
    ok, msg = STAGE.ping()
    return jsonify({"ok": ok, "message": msg})


@app.route("/api/stage/reset", methods=["POST"])
def api_stage_reset():
    ok, msg = STAGE.reset_origin()
    return jsonify({"ok": ok, "message": msg})


# ---------- 限位 / 回零 ----------
@app.route("/api/stage/limit", methods=["GET"])
def api_stage_limit():
    """读限位开关状态（1=触发）。先手动压一下开关验证极性，再跑 HOME。"""
    lim = STAGE.limit()
    if lim is None:
        return jsonify({"ok": False, "message": "限位状态读取失败"})
    return jsonify({"ok": True, "x": bool(lim[0]), "y": bool(lim[1])})


@app.route("/api/stage/limit", methods=["POST"])
def api_stage_limit_cfg():
    data = request.get_json(force=True, silent=True) or {}
    results = []
    if data.get("enable") is not None:
        results.append(STAGE.limit_enable(bool(data["enable"])))
    if data.get("far_side") is not None:
        results.append(STAGE.limit_dir(bool(data["far_side"])))
    ok = all(r[0] for r in results) if results else False
    # limit_enable()/limit_dir() 的第二个返回值是固件原始字节，直接 join 会 TypeError → 500
    msg = (
        "; ".join(
            r[1].decode("utf-8", "replace") if isinstance(r[1], bytes) else str(r[1])
            for r in results
        )
        or "未指定 enable/far_side"
    )
    return jsonify({"ok": ok, "message": msg})


@app.route("/api/stage/home", methods=["POST"])
def api_stage_home():
    """回零：axis='X'/'Y'，或 all=true 两轴依次回零。压限位后自动退让 0.3mm 清零。"""
    data = request.get_json(force=True, silent=True) or {}
    if data.get("all"):
        ok, msg = STAGE.home_all()
    else:
        axis = (data.get("axis") or "X").upper()
        ok, msg = STAGE.home(axis)
    return jsonify({"ok": ok, "message": msg})


@app.route("/api/stage/zero", methods=["POST"])
def api_stage_zero():
    """只把当前位置当 0 点（不动电机）——手动把物镜对到第 1 格时用"""
    ok, msg = STAGE.zero()
    return jsonify({"ok": ok, "message": msg})


@app.route("/api/stage/move", methods=["POST"])
def api_stage_move():
    data = request.get_json(force=True, silent=True) or {}
    axis = data.get("axis", "X")
    mm = data.get("mm", 0.0)
    ok, msg = STAGE.move(axis, mm)
    return jsonify({"ok": ok, "message": msg})


@app.route("/api/stage/scan", methods=["POST"])
def api_stage_scan():
    data = request.get_json(force=True, silent=True) or {}
    action = data.get("action", "start")
    if action == "start":
        cols = int(data.get("cols", SCAN_COLS))
        rows = int(data.get("rows", SCAN_ROWS))
        pitch = float(data.get("pitch_mm", SCAN_PITCH_MM))
        resume = bool(data.get("resume", True))
        settle = float(data.get("settle_s", 1.2))
        batch_id = str(data.get("batch_id") or "")
        if STAGE.status().get("scan_state") == "scanning":
            return jsonify({"ok": False, "message": "已有扫描正在运行"}), 409
        mode = ENGINE.mode
        output = ENGINE.out_dir
        if batch_id:
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", batch_id):
                return jsonify({"ok": False, "message": "批次编号格式无效"}), 400
            # 只把本次目录传给抓拍回调，图库和连续抓拍一直使用默认目录。
            output = os.path.join(ENGINE.out_root, "batches", batch_id, mode)
            if os.path.exists(output) and not resume:
                return jsonify({"ok": False, "message": "批次已存在，请使用新批次编号。"}), 409
        output = os.path.abspath(output)
        # 逐格：走到格位 → 停稳 → 抓一帧 → 推理 → 按 grid_r01_c01 落盘
        _stop_engine_for_stage()  # 摄像头独占：先把预览/连拍停掉
        ok, msg = STAGE.start_scan(
            cols=cols,
            rows=rows,
            pitch_mm=pitch,
            on_capture=lambda r, c: ENGINE.capture_once(row=r, col=c, out_dir=output),
            session_file=os.path.join(output, "scan_session.json"),
            resume=resume,
            settle_s=settle,
            # 一个扫描点包含几个小格（镜头 FOV 决定），写进 session 供拼接/CSV/README 用
            extra={
                "cells_per_frame": CELLS_PER_FRAME,
                "board_cells": BOARD_CELLS,
                "mode": mode,
                "batch_id": batch_id,
            },
        )
        return jsonify({"ok": ok, "message": msg})
    if action == "stop":
        ok, msg = STAGE.stop_scan()
        _release_camera_if_idle()
        return jsonify({"ok": ok, "message": msg})
    return jsonify({"ok": False, "message": "未知 action: {}".format(action)}), 400


@app.route("/api/stage/stop", methods=["POST"])
def api_stage_stop():
    ok, msg = STAGE.stop_scan()
    _release_camera_if_idle()
    return jsonify({"ok": ok, "message": msg})


@app.route("/api/result", methods=["GET"])
def api_result():
    return jsonify({"results": ENGINE.results})


@app.route("/api/image", methods=["GET"])
def api_image():
    name = os.path.basename(request.args.get("name", ""))
    if not name:
        abort(400)
    if name.startswith("ir_"):
        img_dir = os.path.join(ENGINE.out_root, "ir")
    else:
        img_dir = os.path.join(ENGINE.out_root, "vis")
    path = os.path.join(img_dir, name)
    if not os.path.isfile(path):
        abort(404)
    return send_file(path, mimetype="image/jpeg")


@app.route("/api/gallery", methods=["GET"])
def api_gallery():
    # 列出输出目录图片（mode=vis/ir 分区，按时间倒序）
    mode = request.args.get("mode", ENGINE.mode)
    if mode not in ("vis", "ir"):
        mode = ENGINE.mode
    d = os.path.join(ENGINE.out_root, mode)
    if not os.path.isdir(d):
        return jsonify({"files": []})
    files = sorted(os.listdir(d), reverse=True)
    imgs = [f for f in files if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    return jsonify({"files": imgs[:300]})


@app.route("/api/video", methods=["GET"])
def api_video():
    """MJPEG 实时流：推最近一帧标注图"""

    def gen_frames():
        while True:
            frame = ENGINE.latest_frame()
            if frame is None:
                frame = np.zeros((360, 480, 3), dtype=np.uint8)
                frame[:] = (30, 30, 30)
                cv2.putText(
                    frame, "NO FRAME", (140, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2
                )
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if not ok:
                time.sleep(0.1)
                continue
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n")
            time.sleep(0.1)

    return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/frame", methods=["GET"])
def api_frame():
    """最近一帧标注图（单张 JPEG，供 PyQt / 浏览器轮询；缩放减小传输量）"""
    max_w = int(request.args.get("w", 960))
    frame = ENGINE.latest_frame()
    if frame is None:
        frame = np.zeros((360, 480, 3), dtype=np.uint8)
        frame[:] = (30, 30, 30)
        cv2.putText(
            frame, "NO FRAME", (140, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2
        )
    else:
        # 按 max_w 等比缩放（局域网可传 w=1280/1600 看更清细节）
        h, w = frame.shape[:2]
        if w > max_w:
            frame = cv2.resize(frame, (max_w, int(h * max_w / w)))
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        abort(500)
    return Response(jpg.tobytes(), mimetype="image/jpeg")


# ---------- 结果导出（老师端零命令行：连热点 → 浏览器点一下） ----------
def _as_int(val, default):
    """session 里存的可能是字符串，转不成整数就用默认值（导出不能因脏数据挂掉）。"""
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _scan_meta(out_dir):
    """读这轮扫描的参数；缺字段就用默认值补，绝不让导出失败。"""
    meta = {
        "rows": SCAN_ROWS,
        "cols": SCAN_COLS,
        "pitch_mm": SCAN_PITCH_MM,
        "cells_per_frame": CELLS_PER_FRAME,
        "started_at": "",
    }
    try:
        with open(os.path.join(out_dir, "scan_session.json"), encoding="utf-8") as f:
            sess = json.load(f)
    except (OSError, ValueError):
        return meta
    for key in ("rows", "cols", "pitch_mm", "cells_per_frame", "started_at"):
        val = sess.get(key)
        if val not in (None, ""):
            meta[key] = val
    return meta


def _run_stitch(out_dir, rows, cols):
    """在板上重新拼一次全景图。返回 (是否成功, 说明)，永不抛异常。"""
    script = os.path.join(_HERE, "stitch_grid.py")
    if not os.path.isfile(script):
        return False, "板上没有 stitch_grid.py"
    cmd = [
        sys.executable,
        script,
        "--dir",
        out_dir,
        "--rows",
        str(rows),
        "--cols",
        str(cols),
        "--scale",
        "0.25",
        "--label",
        "--out",
        os.path.join(out_dir, "panorama.jpg"),
    ]
    session = os.path.join(out_dir, "scan_session.json")
    if os.path.isfile(session):
        cmd += ["--session", session]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240, cwd=_HERE)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, "拼接异常：{}".format(exc)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        return False, "拼接失败：{}".format(tail[-1] if tail else proc.returncode)
    return True, "拼接完成"


# 与 scanner.py 保持一致：板端识别总开关
#   2026-11-28：默认开（在板端原分辨率逐帧识别）；SCAN_INFER=0 可退回「只拍照」。
_INFER_ENABLED = os.environ.get("SCAN_INFER", "1").strip().lower() not in (
    "0",
    "false",
    "off",
    "no",
)


def _readme_text(meta, names):
    """给老师看的 README，直接写进压缩包根目录。"""
    has_pano = "panorama.jpg" in names
    lines = [
        "微塑料扫描结果包",
        "================",
        "扫描时间：{}".format(meta.get("started_at") or "（未记录）"),
        "网格：{} 行 × {} 列扫描点，步距 {} mm，每个点覆盖 {}×{} 小格".format(
            meta["rows"],
            meta["cols"],
            meta["pitch_mm"],
            meta.get("cells_per_frame", CELLS_PER_FRAME),
            meta.get("cells_per_frame", CELLS_PER_FRAME),
        ),
        "",
        "怎么用（两步）：",
        "  1. 解压本压缩包",
        *(
            [
                "  2. 板端已逐帧识别：每帧的框/分数/类别在 grid_rNN_cNN.json 里，",
                "     PC 端用 tools/board_results.py 直接拼图+统计（也可用 MicroplasticDetector 看 panorama.jpg）",
            ]
            if _INFER_ENABLED
            else [
                "  2. 打开 MicroplasticDetector，选择根目录的 panorama.jpg",
            ]
        ),
        "",
        "文件说明：",
        "  panorama.jpg        合成全景图（喂给分析软件的就是这张）"
        if has_pano
        else "  panorama.jpg        ⚠ 本次未生成（拼接失败或缺图），请先重跑扫描再导出",
        *(
            [
                "  panorama_mark.jpg   在全景图上叠加了检出框，仅供人工核对",
                "  grid_rNN_cNN.json   每帧识别结果（框/分数/类别/推理耗时），PC 端统计的数据源",
                "  particles.csv       颗粒明细（面积/等效直径/归属于哪一格）",
            ]
            if _INFER_ENABLED
            else [
                "  （板端识别已关：不生成标注图/颗粒 CSV，",
                "    颗粒数据由 MicroplasticDetector 分析 panorama.jpg 后导出）",
            ]
        ),
        "  scan_session.json   逐格扫描原始记录（每格文件名/走位信息）",
        "",
        "已知限制：",
        "  · 视野(FOV)未标定：CSV 里的毫米/面积为按「一帧一格」推算的占位值，",
        "    可信的是像素值。标定后带 --fov-mm 重跑即可变成真值。",
        "  · 画面四角/右半边可能有暗角，该区域漏检属于光照问题，不是没有颗粒。",
    ]
    return "\n".join(lines) + "\n"


@app.route("/api/export", methods=["GET"])
def api_export():
    """把这一轮结果打成 zip 直接下载（板子开热点后，老师只需点一下）。

    查询参数：
        what=result  只打结果包：panorama*.jpg + particles.* + scan_session.json（默认）
        what=full    连逐格原图一起打（体积大，留档用）
        stitch=0     不重跑拼接，直接打包板上已有的 panorama.jpg
    """
    out_dir = ENGINE.out_dir
    if not os.path.isdir(out_dir):
        # 纯文本 + 404，不走 abort()/jsonify()：少一层抛异常，前端看 r.ok 就够了
        # 扫描没跑过时走这里（正常的空目录提示，不是错误）
        return f"还没有扫描输出目录：{out_dir}（先跑一次扫描）", 404
    try:
        what = str(request.args.get("what", "result"))
    except (KeyError, TypeError, ValueError):
        what = "result"
    try:
        meta = _scan_meta(out_dir)
        stitch_on = request.args.get("stitch", "1") != "0"
    except (OSError, ValueError, TypeError):
        meta = {"rows": SCAN_ROWS, "cols": SCAN_COLS, "pitch_mm": SCAN_PITCH_MM, "started_at": ""}
        stitch_on = True
    stitch_ok, stitch_msg = True, "跳过拼接"
    if stitch_on:
        rows = _as_int(meta["rows"], SCAN_ROWS)
        cols = _as_int(meta["cols"], SCAN_COLS)
        stitch_ok, stitch_msg = _run_stitch(out_dir, rows, cols)

    result_prefix = ("panorama", "particles", "scan_session.json", "index.txt")
    try:
        entries = sorted(os.listdir(out_dir))
    except OSError as exc:
        return f"读取输出目录失败：{exc}", 409
    names = []
    for name in entries:
        if not os.path.isfile(os.path.join(out_dir, name)):
            continue
        if what == "full" or name.startswith(result_prefix):
            names.append(name)

    buf = io.BytesIO()
    try:
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for name in names:
                try:
                    zf.write(os.path.join(out_dir, name), arcname=name)
                except OSError:
                    continue  # 打包途中文件被清掉也不让整个导出失败
            zf.writestr("README.txt", _readme_text(meta, names))
            if not stitch_ok:
                zf.writestr("拼接失败.txt", stitch_msg + "\n（不影响已打包的文件）\n")
    except (OSError, ValueError) as exc:
        return "打包失败：{}（看 app.py 日志）".format(exc), 500

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = "microparticle_{}.zip".format(stamp)
    resp = Response(buf.getvalue(), mimetype="application/zip")
    resp.headers["Content-Disposition"] = 'attachment; filename="{}"'.format(fname)
    resp.headers["X-Stitch"] = "ok" if stitch_ok else "fail"
    return resp


# ---------- 启动 ----------
def main():
    global ENGINE, ARGS, STAGE
    parser = argparse.ArgumentParser(description="微塑料扫描 Flask 控制服务")
    parser.add_argument("--camera", default="0", help="摄像头索引(数字) 或 Mock 图源目录路径")
    parser.add_argument("--cam-w", type=int, default=0, help="采集宽，0=环境变量 CAM_W 或 1280")
    parser.add_argument("--cam-h", type=int, default=0, help="采集高，0=环境变量 CAM_H 或 720")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--out", default="out", help="输出根目录(out/vis, out/ir)")
    parser.add_argument("--interval", type=float, default=0.5, help="抓帧间隔秒")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值")
    parser.add_argument(
        "--tile",
        type=int,
        default=-1,
        help="tile 切块边长；-1=用模型配置（荧光 640，整图推理才传 0）",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=-1,
        help="块间重叠像素；-1=用模型配置（荧光 128）",
    )
    parser.add_argument(
        "--stage-port",
        default=os.environ.get("STM32_PORT", "/dev/ttyAMA0"),
        help="STM32 串口（默认 /dev/ttyAMA0）",
    )
    ARGS = parser.parse_args()

    ENGINE = ScanEngine(
        mode="vis",
        camera=create_camera(ARGS.camera, ARGS.cam_w or None, ARGS.cam_h or None),
        out_root=ARGS.out,
        interval=ARGS.interval,
        conf=ARGS.conf,
        iou=ARGS.iou,
        # -1 表示“听模型配置的”。2026-11-29 修的坑：这里以前默认传 0，
        # 把 MODEL_TABLE["ir"] 的 tile=640 覆盖掉了 —— 结果是整张 2592x1944 被缩到
        # 640 再推理，颗粒从 25px 变 6px，耗时 37ms、只检出 2 个巨框。
        tile=None if ARGS.tile < 0 else ARGS.tile,
        overlap=None if ARGS.overlap < 0 else ARGS.overlap,
    )
    STAGE = StageController(port=ARGS.stage_port)
    print(
        "[webapp] 采集分辨率: {}x{}（--cam-w/--cam-h 或 CAM_W/CAM_H 可改；"
        "相机支持 3840x2160/2592x1944/1920x1080）".format(
            ARGS.cam_w or os.environ.get("CAM_W", 1280),
            ARGS.cam_h or os.environ.get("CAM_H", 720),
        )
    )
    print("[webapp] 模型: 可见光(model_2) / 荧光(model_3) 双模型")
    print(
        "[webapp] 板端识别: {}".format(
            "开（NPU 原分辨率逐帧检出，每帧落 json）"
            if _INFER_ENABLED
            else "关（只拍照/拼接/导出，SCAN_INFER=1 可恢复）"
        )
    )
    print(
        "[webapp] 通道预处理: {}（SCAN_CSC=auto/rgb/bgr/gray/g3/clahe）".format(
            os.environ.get("SCAN_CSC", "auto").strip().lower()
        )
    )
    print("[webapp] 图源: {}".format(ENGINE.camera.name))
    print("[webapp] 输出: {}".format(ARGS.out))
    print("[webapp] 载物台串口: {}".format(ARGS.stage_port))
    print(
        "[webapp] 服务: http://{}:{}/  (PC 浏览器访问 http://<板子IP>:{}/)".format(
            ARGS.host, ARGS.port, ARGS.port
        )
    )
    app.run(host=ARGS.host, port=ARGS.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
