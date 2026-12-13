"""把板子上这一轮扫描的图全部拉回电脑，按时间戳建文件夹、按序号命名。

用法:
    python tools/fetch_scan.py                  # 拉 out/vis 这一轮，自动建时间戳文件夹
    python tools/fetch_scan.py --mode ir        # 拉 out/ir
    python tools/fetch_scan.py --no-stitch      # 不重新拼接，只用板上已有的 panorama
    python tools/fetch_scan.py --tag 手动备注    # 文件夹名后面加备注

落盘结构（默认根目录 C:\\Desktop\\gongke\\orangepi_2026_0803\\saomiao）：
    saomiao/2026-11-14_1930_手动备注/
        01.jpg  01_mark.jpg      ← 第 1 格（第 1 行第 1 列）
        02.jpg  02_mark.jpg      ← 第 2 格（第 1 行第 2 列）
        ...
        64.jpg 64_mark.jpg
        panorama.jpg  panorama_mark.jpg   ← 8×8 拼接图
        index.txt                          ← 序号 → 原格名 对照
        scan_session.json                  ← 板端的逐格进度原始记录
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pi_ssh

BOARD_DIR = "/home/HwHiAiUser/microscope_app"
DEFAULT_OUT = Path('C:/Desktop/gongke/orangepi_2026_0803/02_实验数据/2026-11-14_扫描与离线验证/扫描批次')
BANK_PY = "/usr/local/miniconda3/bin/python3"


def _grid_tag(row: int, col: int) -> str:
    return "grid_r{:02d}_c{:02d}".format(row, col)


def _stitch(client, out_dir: str, rows: int, cols: int) -> str:
    """在板子上跑 stitch_grid.py 出拼接图，返回远端路径（失败返回空串）。

    用 client.exec_command（paramiko 的 SSHClient 没有 .exec）。
    """
    cmd = (
        f"cd {BOARD_DIR} && {BANK_PY} stitch_grid.py --dir {out_dir} "
        f"--rows {rows} --cols {cols} --scale 0.25 --label "
        f"--session {out_dir}/scan_session.json --out {out_dir}/panorama.jpg"
    )
    _in, out_f, err_f = client.exec_command(cmd, timeout=180)
    out = out_f.read().decode("utf-8", "replace")
    err = err_f.read().decode("utf-8", "replace")
    code = out_f.channel.recv_exit_status()
    if code != 0:
        print("  拼接失败:", (err or out).strip()[:300])
        return ""
    print("  拼接完成:", (out or "").strip().splitlines()[-1][:120])
    return f"{out_dir}/panorama.jpg"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="vis", choices=["vis", "ir"], help="取哪一路输出目录")
    ap.add_argument("--root", default=str(DEFAULT_OUT), help="本地根目录")
    ap.add_argument("--tag", default="", help="文件夹名后缀备注")
    ap.add_argument("--no-stitch", action="store_true", help="跳过重新拼接")
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--cols", type=int, default=8)
    args = ap.parse_args()

    client = pi_ssh.client()
    out_dir = f"{BOARD_DIR}/out/{args.mode}"
    sftp = client.open_sftp()
    if sftp is None:  # 理论上不会发生，但让类型检查知道这里不是 None
        raise SystemExit("无法建立 sftp 通道")

    # 拿板端 scan_session.json 看这轮是什么时候开始、多少行多少列
    started = ""
    rows, cols = args.rows, args.cols
    try:
        with sftp.open(f"{out_dir}/scan_session.json") as f:
            import json

            sess = json.loads(f.read().decode("utf-8", "replace"))
        started = str(sess.get("started_at") or "")
        rows = int(sess.get("rows") or rows)
        cols = int(sess.get("cols") or cols)
    except OSError:
        pass

    stamp = time.strftime("%Y-%m-%d_%H%M")
    if started:
        # 板端 started_at 形如 2026-11-14 19:30:12
        try:
            stamp = time.strftime("%Y-%m-%d_%H%M", time.strptime(started, "%Y-%m-%d %H:%M:%S"))
        except ValueError:
            pass
    folder_name = stamp + (f"_{args.tag}" if args.tag else "")
    local = Path(args.root) / folder_name
    local.mkdir(parents=True, exist_ok=True)

    pano = ""
    if not args.no_stitch:
        print("在板子上重新拼接 8×8 …")
        pano = _stitch(client, f"out/{args.mode}", rows, cols)
    if not pano:
        print("  拼接图这次没生成，文件夹里只会是逐格原图")

    # 按 S 型（先行后列）顺序拉图，序号连续编
    index_lines = []
    seq = 0
    missing = []
    for r in range(1, rows + 1):
        for c in range(1, cols + 1):
            seq += 1
            tag = _grid_tag(r, c)
            got = False
            for suffix, name in (
                (f"{seq:02d}.jpg", tag + ".jpg"),
                (f"{seq:02d}_mark.jpg", tag + "_mark.jpg"),
            ):
                remote = f"{out_dir}/{name}"
                try:
                    sftp.get(remote, str(local / suffix))
                    got = True
                except OSError:
                    missing.append(name)
            if got:
                index_lines.append(f"{seq:02d}.jpg = 第 {r} 行 第 {c} 列 ({tag})")

    # 拼图 + 原始会话记录
    for name, dest in (
        ("panorama.jpg", "panorama.jpg"),
        ("panorama_mark.jpg", "panorama_mark.jpg"),
    ):
        try:
            sftp.get(f"{out_dir}/{name}", str(local / dest))
        except OSError:
            pass
    try:
        sftp.get(f"{out_dir}/scan_session.json", str(local / "scan_session.json"))
    except OSError:
        pass

    (local / "index.txt").write_text(
        "\n".join(index_lines) + f"\n\n缺失 {len(missing)} 个文件\n", encoding="utf-8"
    )
    sftp.close()
    client.close()

    files = sorted(p.name for p in local.iterdir())
    print(f"已回传到 {local}")
    print(f"  图片 {sum(1 for f in files if f.endswith('.jpg'))} 张（含标注图与拼接图）")
    if missing:
        print(f"  缺失 {len(missing)} 个：{missing[:6]}{' …' if len(missing) > 6 else ''}")
    print(f"  拼接图：{'有' if 'panorama.jpg' in files else '无（跑 stitch_grid.py 生成）'}")
    print(f"  对照表：{local / 'index.txt'}")
    return 0 if not missing else 2


if __name__ == "__main__":
    sys.exit(main())
