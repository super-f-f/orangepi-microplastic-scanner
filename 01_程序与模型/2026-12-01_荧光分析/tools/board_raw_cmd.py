"""在板子上直接跟 STM32 串口对话（绕过 app.py），用来测线/测方向。

app.py 会独占 /dev/ttyAMA0，所以这个脚本会：
    1. 先停掉 app.py；
    2. 用 pyserial 直接开串口，发你给的命令，打印回包；
    3. 全程结束后（--restart 时）把 app.py 重新拉起来。

用法（在电脑上执行）:
    python tools/board_raw_cmd.py "PING" "POS?" "LIMIT?"
    python tools/board_raw_cmd.py "DIR Y 1"          # 把 Y 方向脚拉高，用万用表量 PA5/PB5/PB7
    python tools/board_raw_cmd.py "DIR Y 0"          # 拉低
    python tools/board_raw_cmd.py "MOVE Y -1"        # 手动走 1mm（不受软限位约束）
    python tools/board_raw_cmd.py --restart "STATUS?"

注意：MOVE/STOP 会真的动电机，测试时手别放在台面上。
"""

from __future__ import annotations

import argparse
import sys

import pi_ssh

BOARD_DIR = "/home/HwHiAiUser/microscope_app"
BANK_PY = "/usr/local/miniconda3/bin/python3"

REMOTE_TMPL = r"""
import os, select, sys, termios, time
cmds = {cmds!r}

# 板上没有 pyserial，app.py 也是 os.open + termios 直搮，这里照抄一套。
fd = os.open("/dev/ttyAMA0", os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
attrs = termios.tcgetattr(fd)
iflag, oflag, cflag, lflag, ispeed, ospeed, cc = attrs
iflag &= ~(termios.IXON | termios.IXOFF | termios.IXANY)
iflag &= ~(termios.ICRNL | termios.INLCR | termios.INPCK | termios.ISTRIP)
lflag &= ~(termios.ICANON | termios.ECHO | termios.ECHOE | termios.ISIG)
cflag &= ~(termios.CSIZE | termios.PARENB | termios.CSTOPB)
cflag |= termios.CS8 | termios.CREAD | termios.CLOCAL
cc[termios.VMIN] = 0
cc[termios.VTIME] = 0
termios.tcsetattr(fd, termios.TCSANOW, [iflag, oflag, cflag, lflag, ispeed, ospeed, cc])


def drain(wait):
    buf = b""
    t0 = time.time()
    while time.time() - t0 < wait:
        r, _, _ = select.select([fd], [], [], 0.05)
        if r:
            try:
                buf += os.read(fd, 512)
            except BlockingIOError:
                pass
    return buf.decode("utf-8", "replace").strip()


for c in cmds:
    drain(0.05)
    os.write(fd, (c + "\r\n").encode())
    txt = drain(0.4)
    print(">>> " + c)
    print(txt or "(无回包)")
    if c.upper().startswith("MOVE") or c.upper().startswith("HOME"):
        t0 = time.time()
        while time.time() - t0 < 25:
            more = drain(0.2)
            if more:
                print(more)
                if "DONE" in more or "ERR" in more or "STOP" in more:
                    break
os.close(fd)
"""


def _stop_backend(client) -> None:
    cmd = 'for p in $(pgrep -f "python3 app[.]py"); do kill $p; done; sleep 2; echo stopped'
    _in, out, _err = client.exec_command(cmd, timeout=30)
    print("停后端:", out.read().decode("utf-8", "replace").strip())


def _start_backend(client) -> None:
    # 注意：不能把后台进程的 stdout 挂在 ssh 通道上，否则 out.read() 会一直等到超时。
    cmd = (
        f"cd {BOARD_DIR} && export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/lib64 && "
        f"nohup {BANK_PY} app.py --camera 0 --out out > webapp.log 2>&1 < /dev/null & "
        "sleep 8; pgrep -af 'python3 app[.]py'"
    )
    _in, out, _err = client.exec_command(cmd, timeout=60)
    try:
        print("后端:", out.read().decode("utf-8", "replace").strip() or "(没起来)")
    except (TimeoutError, OSError):
        print("后端: 启动命令已下发，但没读到回显（不影响，自己去 curl 确认）")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmds", nargs="+", help="要发给 STM32 的命令，按顺序发")
    ap.add_argument("--restart", action="store_true", help="测完把 app.py 重新拉起来")
    ap.add_argument("--settle", type=float, default=0.35, help="每条命令等回包的时间")
    args = ap.parse_args()

    client = pi_ssh.client()
    _stop_backend(client)
    remote = REMOTE_TMPL.format(cmds=args.cmds).replace("#SETTLE#", str(args.settle))
    try:
        _in, out, err = client.exec_command(f"{BANK_PY} - <<'EOF'\n{remote}\nEOF", timeout=180)
        try:
            print(out.read().decode("utf-8", "replace"))
        except (TimeoutError, OSError):
            print("(读串口回包超时，可能后端没停干净)")
        e = err.read().decode("utf-8", "replace").strip()
        if e:
            print("stderr:", e)
        try:
            rc = out.channel.recv_exit_status()
        except Exception:  # noqa: BLE001
            rc = 1
    finally:
        if args.restart:
            _start_backend(client)
        client.close()
    return rc


if __name__ == "__main__":
    sys.exit(main())
