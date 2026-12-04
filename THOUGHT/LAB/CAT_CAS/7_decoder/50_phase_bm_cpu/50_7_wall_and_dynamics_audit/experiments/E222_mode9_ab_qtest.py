"""E222 mode 9 upgrade A/B qtest: full c_s multiplier, SWAP, in-place step.

FRAME: readout

OFF-FRAME: verifies fixed device operations. No break.

CARRIER: phase_cavity
REPRO: python3 experiments/E222_mode9_ab_qtest.py
HARDWARE_DEPENDENCY: none (QEMU mode 9 device; host CPU)

A: CMD_M9_MULC uses a full 2048-bit c at BAR+0x3200. The top-limb sabotage flips
   bit 2047 and requires the result to move by (2^2047 * x) mod N.
B: CMD_M9_SWAP=5 swaps x and y; the in-place step |x>|0> -> |c*x>|0> is
   MULC(c) -> SWAP -> INVC(c^-1). The wrong-inverse control loads c^-1 xor 1 and
   requires y != 0.
"""
from __future__ import annotations

import math
import os
import random
import socket
import subprocess
import sys
import time

SOCK = "/tmp/opencode/qtest-m9ab.sock"
LOG = "/tmp/opencode/qtest-m9ab.log"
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


def write_tape(x, y, n):
    bits = [(x >> i) & 1 for i in range(n)] + [(y >> i) & 1 for i in range(n)] + [0, 0]
    wbytes(bar + 0x500000, bits)


def read_tape(n):
    bs = rbytes(bar + 0x500000, 2 * n + 2)
    x = sum(b << i for i, b in enumerate(bs[:n]))
    y = sum(b << i for i, b in enumerate(bs[n:2*n]))
    return x, y


def setup(n, N, c, x, y):
    L = (n + 31) // 32 + 1
    write_limbs(bar + 0x3000, N, L)
    write_limbs(bar + 0x3200, c, L)
    write_tape(x, y, n)
    wmem(bar + 0x10, n)
    wmem(bar + 0x6c, 1)
    wmem(bar + 0x38, 9)


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name} {detail}")
    return cond


def main():
    rng = random.Random(22250)
    n = 2048
    N = (1 << 2048) - 159
    ok = True

    c = (1 << 2047) | rng.getrandbits(2047) | 1
    x = rng.randrange(2, N)
    y = rng.randrange(2, N)
    setup(n, N, c, x, y)
    wmem(bar + 0x20, 6)  # CMD_M9_MULC
    xo, yo = read_tape(n)
    expect = (y + c * x) % N
    ok &= check("A full 2048-bit c multiply", yo == expect and xo == x,
                f"got_bits={yo.bit_length()} exp_bits={expect.bit_length()} err={rmem(bar+0x0c)}")

    c2 = c ^ (1 << 2047)
    setup(n, N, c2, x, y)
    wmem(bar + 0x20, 6)
    _, yo2 = read_tape(n)
    expect2 = (y + c2 * x) % N
    diff = (yo2 - expect) % N
    delta = ((1 << 2047) * x) % N
    ok &= check("A top-limb sabotage moves by 2^2047*x",
                yo2 == expect2 and (diff == delta or diff == (N - delta) % N),
                f"diff_bits={diff.bit_length()}")

    c = (1 << 2047) | rng.getrandbits(2047) | 1
    c_inv = pow(c, -1, N)
    x = rng.randrange(2, N)
    setup(n, N, c, x, 0)
    wmem(bar + 0x20, 6)   # MULC(c): y = c*x
    wmem(bar + 0x20, 5)   # SWAP: x = c*x, y = x_old
    xo, yo = read_tape(n)
    prod = (c * x) % N
    ok &= check("B SWAP puts the product in x", xo == prod and yo == x,
                f"x_ok={xo==prod} y_ok={yo==x}")

    write_limbs(bar + 0x3200, c_inv, 65)
    wmem(bar + 0x20, 7)   # INVC(c_inv): y -= c_inv*x
    xo, yo = read_tape(n)
    ok &= check("B in-place step leaves y == 0", xo == prod and yo == 0,
                f"y_bits={yo.bit_length()}")

    setup(n, N, c, x, 0)
    wmem(bar + 0x20, 6)
    wmem(bar + 0x20, 5)
    write_limbs(bar + 0x3200, c_inv ^ 1, 65)
    wmem(bar + 0x20, 7)
    _, ybad = read_tape(n)
    ok &= check("B wrong-inverse control leaves y != 0", ybad != 0,
                f"y_bits={ybad.bit_length()}")

    print("MODE9 A/B QTEST", "PASS" if ok else "FAIL")
    qemu.terminate()
    qemu.wait(timeout=5)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
