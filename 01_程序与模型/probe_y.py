import os, time, termios, select
fd = os.open('/dev/ttyAMA0', os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
a = termios.tcgetattr(fd)
a[0] = a[1] = a[3] = 0
a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
a[4] = a[5] = termios.B115200
termios.tcsetattr(fd, termios.TCSANOW, a)
def cmd(c, wait=0.5):
    termios.tcflush(fd, termios.TCIFLUSH)
    os.write(fd, (c + '\r').encode())
    end = time.time() + wait
    buf = b''
    while time.time() < end:
        r, _, _ = select.select([fd], [], [], 0.05)
        if r:
            try:
                buf += os.read(fd, 256)
            except (BlockingIOError, OSError):
                pass
    return buf.decode('utf-8', 'replace').strip().replace('\r\n', ' | ')
for c in ['PING', 'LIMIT?', 'POS?', 'LIMENA 0', 'MOVE Y -2', 'POS?', 'MOVE Y -2', 'POS?', 'MOVE Y +2', 'POS?']:
    print('%-12s -> %s' % (c, cmd(c)), flush=True)
