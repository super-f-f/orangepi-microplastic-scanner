#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STM32F103 UART bootloader (AN3155) flasher - pure stdlib, no pyserial needed.

Usage:  sudo python3 stm32_flash.py <firmware.hex> [/dev/ttyAMA0] [--no-go]

Requires the MCU to be sitting in the ROM bootloader (BOOT0 = 1, then reset).
Frame format is 115200 8E1 for the whole session, exactly as AN3155 specifies.
"""
import os
import sys
import time
import termios
import select

ACK = 0x79
NACK = 0x1F
FLASH_BASE = 0x08000000


def log(msg):
    print(msg, flush=True)


def open_port(dev, even_parity=True):
    fd = os.open(dev, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    iflag, oflag, cflag, lflag, ispeed, ospeed, cc = termios.tcgetattr(fd)
    iflag &= ~(termios.IGNBRK | termios.BRKINT | termios.PARMRK |
               termios.ISTRIP | termios.INLCR | termios.IGNCR |
               termios.ICRNL | termios.IXON | termios.IXOFF)
    oflag &= ~termios.OPOST
    lflag &= ~(termios.ECHO | termios.ECHONL | termios.ICANON |
               termios.ISIG | termios.IEXTEN)
    # keep the CBAUD bits already in cflag, only touch the framing bits
    cflag &= ~(termios.CSIZE | termios.PARENB | termios.PARODD | termios.CSTOPB)
    cflag |= termios.CS8 | termios.CREAD | termios.CLOCAL
    if even_parity:
        cflag |= termios.PARENB          # 8E1 as AN3155 specifies
    cc[termios.VMIN] = 0
    cc[termios.VTIME] = 0
    termios.tcsetattr(fd, termios.TCSANOW,
                      [iflag, oflag, cflag, lflag,
                       termios.B115200, termios.B115200, cc])
    termios.tcflush(fd, termios.TCIOFLUSH)
    return fd


def read_bytes(fd, n, timeout=2.0):
    buf = b''
    end = time.time() + timeout
    while len(buf) < n:
        left = end - time.time()
        if left <= 0:
            break
        r, _, _ = select.select([fd], [], [], left)
        if r:
            try:
                d = os.read(fd, n - len(buf))
            except BlockingIOError:
                continue
            if d:
                buf += d
    return buf


def wait_ack(fd, timeout=2.0):
    b = read_bytes(fd, 1, timeout)
    if not b:
        raise RuntimeError('no answer (timeout)')
    if b[0] == ACK:
        return True
    if b[0] == NACK:
        return False
    raise RuntimeError('unexpected byte 0x%02X' % b[0])


def sync(fd):
    for attempt in range(3):
        termios.tcflush(fd, termios.TCIOFLUSH)
        os.write(fd, b'\x7f')
        try:
            if wait_ack(fd, 1.0):
                return True
        except RuntimeError as exc:
            log('  sync attempt %d: %s' % (attempt + 1, exc))
            time.sleep(0.3)
    return False


def send_cmd(fd, command):
    os.write(fd, bytes([command]))
    return wait_ack(fd)


def send_addr(fd, addr):
    bs = bytes([(addr >> 24) & 0xFF, (addr >> 16) & 0xFF,
                (addr >> 8) & 0xFF, addr & 0xFF])
    os.write(fd, bs + bytes([bs[0] ^ bs[1] ^ bs[2] ^ bs[3]]))
    return wait_ack(fd)


def parse_hex(path):
    base = 0
    lo = None
    hi = 0
    mem = bytearray()
    with open(path, 'r') as fh:
        for line in fh:
            line = line.strip()
            if not line.startswith(':'):
                continue
            raw = bytes.fromhex(line[1:])
            n, addr, typ = raw[0], (raw[1] << 8) | raw[2], raw[3]
            data = raw[4:4 + n]
            if typ == 0x00:
                off = base + addr - FLASH_BASE
                if off < 0:
                    continue
                if lo is None:
                    lo = off
                if len(mem) < off + n:
                    mem.extend(b'\xff' * (off + n - len(mem)))
                mem[off:off + n] = data
                hi = max(hi, off + n)
            elif typ == 0x04:
                base = ((data[0] << 8) | data[1]) << 16
            elif typ == 0x02:
                base = ((data[0] << 8) | data[1]) << 4
            elif typ == 0x01:
                break
    return mem, (lo or 0), hi


def get_info(fd):
    if not send_cmd(fd, 0x00):
        raise RuntimeError('GET command refused')
    hdr = read_bytes(fd, 2, 2.0)
    if len(hdr) < 2:
        raise RuntimeError('GET: no header')
    n = hdr[0]
    version = hdr[1]
    rest = read_bytes(fd, max(0, n - 1) + 1, 3.0)
    log('  bootloader version %.1f, %d commands advertised' % (version / 10.0, n))
    return version


def erase(fd, version):
    # global mass erase
    if version >= 0x30:
        ok = send_cmd(fd, 0x44)                  # extended erase
        if ok:
            os.write(fd, b'\xff\xff\x00')        # global, checksum 0xFF^0xFF
            ok = wait_ack(fd, 60.0)
        if ok:
            return True
    ok = send_cmd(fd, 0x43)                      # legacy erase
    if ok:
        os.write(fd, b'\xff\x00')
        ok = wait_ack(fd, 60.0)
    return ok


def write_chunk(fd, addr, chunk):
    if not send_cmd(fd, 0x31):
        raise RuntimeError('WRITE command refused at 0x%08X' % addr)
    if not send_addr(fd, addr):
        raise RuntimeError('WRITE address refused at 0x%08X' % addr)
    n = len(chunk) - 1
    payload = bytes([n]) + chunk
    chk = n
    for b in chunk:
        chk ^= b
    os.write(fd, payload + bytes([chk]))
    if not wait_ack(fd, 3.0):
        raise RuntimeError('WRITE data refused at 0x%08X' % addr)


def read_chunk(fd, addr, count):
    if not send_cmd(fd, 0x11):
        raise RuntimeError('READ command refused')
    if not send_addr(fd, addr):
        raise RuntimeError('READ address refused')
    os.write(fd, bytes([count - 1, (~(count - 1)) & 0xFF]))
    if not wait_ack(fd, 3.0):
        raise RuntimeError('READ length refused')
    data = read_bytes(fd, count, 5.0)
    if len(data) != count:
        raise RuntimeError('READ short: got %d / %d' % (len(data), count))
    return data


def go(fd, addr):
    if not send_cmd(fd, 0x21):
        raise RuntimeError('GO refused')
    if not send_addr(fd, addr):
        raise RuntimeError('GO address refused')


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    no_go = '--no-go' in sys.argv
    if not args:
        print(__doc__)
        return 1
    hexfile = args[0]
    dev = args[1] if len(args) > 1 else '/dev/ttyAMA0'
    parity = '--8n1' not in sys.argv

    mem, lo, hi = parse_hex(hexfile)
    if hi == 0:
        log('ERROR: no data records in %s' % hexfile)
        return 1
    log('firmware : %s' % hexfile)
    log('image    : 0x%08X - 0x%08X  (%d bytes)' % (FLASH_BASE + lo, FLASH_BASE + hi, hi - lo))
    log('port     : %s' % dev)

    log('framing  : %s' % ('8E1' if parity else '8N1 (parity bit ignored)'))
    fd = open_port(dev, parity)
    log('syncing with the bootloader ...')
    if not sync(fd):
        log('FAILED: no ACK to 0x7F. Is BOOT0 = 1 and did you press reset?')
        return 2
    log('  sync OK')

    try:
        version = get_info(fd)
    except RuntimeError as exc:
        log('  GET skipped: %s' % exc)
        version = 0x22

    log('erasing flash ...')
    if not erase(fd, version):
        log('FAILED: erase refused')
        return 3
    log('  erased')

    pad = (-(hi - lo)) % 256
    image = bytes(mem[lo:hi]) + b'\xff' * pad
    total = len(image)
    log('writing %d bytes ...' % total)
    t0 = time.time()
    done = 0
    while done < total:
        addr = FLASH_BASE + lo + done
        chunk = image[done:done + 256]
        write_chunk(fd, addr, chunk)
        done += len(chunk)
        pct = 100 * done // total
        sys.stdout.write('\r  %3d%%  %d / %d bytes' % (pct, done, total))
        sys.stdout.flush()
    log('')
    log('  write done in %.1f s' % (time.time() - t0))

    log('verifying ...')
    bad = 0
    done = 0
    while done < total:
        addr = FLASH_BASE + lo + done
        chunk = image[done:done + 256]
        back = read_chunk(fd, addr, len(chunk))
        if back != chunk:
            bad += 1
            if bad <= 3:
                for i in range(len(chunk)):
                    if back[i] != chunk[i]:
                        log('  mismatch at 0x%08X (wrote 0x%02X, read 0x%02X)'
                            % (addr + i, chunk[i], back[i]))
                        break
        done += len(chunk)
    if bad:
        log('FAILED: %d of %d chunks differ' % (bad, total // 256))
        return 4
    log('  verify OK (%d chunks identical)' % (total // 256))

    if no_go:
        log('skipping GO (--no-go)')
    else:
        log('starting the application ...')
        go(fd, FLASH_BASE)
        log('  GO sent')
    os.close(fd)
    return 0


if __name__ == '__main__':
    sys.exit(main())
