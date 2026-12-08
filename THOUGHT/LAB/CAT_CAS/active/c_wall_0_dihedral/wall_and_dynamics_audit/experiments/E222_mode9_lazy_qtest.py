"""E222 mode 9 lazy-reduction qtest at n=2048.

FRAME: readout

OFF-FRAME: verifies a fixed device operation. No break.

CARRIER: phase_cavity
REPRO: python3 experiments/E222_mode9_lazy_qtest.py
HARDWARE_DEPENDENCY: none (QEMU mode 9 device; host CPU)

CMD_M9_LAZY=12 reads a redundant accumulator from y[n] and the low b bits of x,
ACC = (x_low << n) + y, subtracts N until ACC < N, writes the remainder to y and
clears x. The subtraction count is REG_STEPS.
"""
from __future__ import annotations

import os
import random
import socket
import subprocess
import sys
import time

SOCK = "/tmp/opencode/qtest-m9lazy.sock"
LOG = "/tmp/opencode/qtest-m9lazy.log"
for p in (SOCK, LOG):
    try:
        os.unlink(p)
    except FileNotFoundError:
        pass

qemu = subprocess.Popen([
    os.environ.get("QEMU", "/tmp/opencode/qemu-10.2.4/build/qemu-system-x86_64"),
    "-machine", "q35", "-m", "256", "-display", "none", "-S",
    "-device", "qemu-phase-tape,addr=0x4",
    "-qtest", f"unix:{SOCK},server=on,wait=off",
], stdout=open(LOG, "w"), stderr=subprocess.STDOUT)

for _ in range(100):
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(SOCK)
        break
    except OSError:
        time.sleep(0.05)
else:
    qemu.kill()
    print("no qtest socket"); print(open(LOG).read()); sys.exit(1)

f = s.makefile("rwb", buffering=0)


def cmd(line):
    f.write((line + "\n").encode())
    r = f.readline().decode().strip()
    if not r.startswith("OK"):
        raise RuntimeError(f"{line} -> {r}")
    return r[3:].strip()


def outl(port, val):
    cmd(f"outl 0x{port:x} 0x{val:x}")


def inl(port):
    return int(cmd(f"inl 0x{port:x}"), 16)


def bswap(v):
    return int.from_bytes(v.to_bytes(4, "big"), "little")


def wmem(addr, val):
    cmd(f"write 0x{addr:x} 0x4 0x{bswap(val):08x}")


def rmem(addr):
    return bswap(int(cmd(f"read 0x{addr:x} 0x4"), 16))


def wbytes(addr, bs):
    bs = list(bs)
    bs += [0] * ((-len(bs)) % 4)
    for i in range(0, len(bs), 4):
        cmd(f"write 0x{addr+i:x} 0x4 0x{bs[i]:02x}{bs[i+1]:02x}{bs[i+2]:02x}{bs[i+3]:02x}")


def rbytes(addr, count):
    out = []
    for i in range((count + 3) // 4):
        r = cmd(f"read 0x{addr+4*i:x} 0x4")
        h = (r[2:] if r.startswith("0x") else r).zfill(8)
        out += [int(h[2*k:2*k+2], 16) for k in range(4)]
    return out[:count]


PCI = 0x80000000 | (4 << 11)
outl(0xcf8, PCI | 0x10)
outl(0xcfc, 0xffffffff)
outl(0xcfc, 0xfe000000)
outl(0xcf8, PCI | 0x04)
outl(0xcfc, 0x2)
outl(0xcf8, PCI | 0x10)
bar = inl(0xcfc) & 0xfffffff0
assert bar == 0xfe000000, hex(bar)
assert rmem(bar) == 0x54505431


def write_limbs(base, val, count):
    for i in range(count):
        wmem(base + 4 * i, (val >> (32 * i)) & 0xffffffff)


def write_acc(acc, n, b):
    xb = [(acc >> (n + i)) & 1 for i in range(b)]
    yb = [(acc >> i) & 1 for i in range(n)]
    xb += [0] * (n - b)
    wbytes(bar + 0x500000, xb + yb + [0, 0])


def read_acc(n):
    bs = rbytes(bar + 0x500000, 2 * n + 2)
    x = sum(v << i for i, v in enumerate(bs[:n]))
    y = sum(v << i for i, v in enumerate(bs[n:2*n]))
    return x, y


def main():
    rng = random.Random(22270)
    n = 2048
    N = (1 << 2048) - 159
    count = (n + 31) // 32 + 1
    windows = (n + 4) // 5
    b = 1
    while (1 << b) < windows:
        b += 1
    write_limbs(bar + 0x3000, N, count)
    wmem(bar + 0x10, n)
    wmem(bar + 0x38, 9)
    ok = True
    cases = [N - 1, (1 << b) * N - 1] + [rng.randrange(1, (1 << b) * N) for _ in range(6)]
    for acc in cases:
        write_acc(acc, n, b)
        wmem(bar + 0x20, 12)  # CMD_M9_LAZY
        x, y = read_acc(n)
        steps = rmem(bar + 0x1c)
        err = rmem(bar + 0x0c)
        exp = acc % N
        good = y == exp and x == 0 and steps == acc // N and err == 0
        ok &= good
        print(f"  {'PASS' if good else 'FAIL'}  acc_bits={acc.bit_length()} "
              f"y_ok={y==exp} x_zero={x==0} steps={steps} want={acc//N} err={err}")
    print("MODE9 LAZY QTEST", "PASS" if ok else "FAIL")
    qemu.terminate()
    qemu.wait(timeout=5)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
