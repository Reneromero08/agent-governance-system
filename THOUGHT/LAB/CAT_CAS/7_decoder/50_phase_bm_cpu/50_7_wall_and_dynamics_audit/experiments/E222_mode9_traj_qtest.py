"""E222 mode 9 trajectory qtest: the 3084-step short-DLP basis-state evolution.

FRAME: readout

OFF-FRAME: verifies a fixed device trajectory. No break.

CARRIER: phase_cavity
REPRO: python3 experiments/E222_mode9_traj_qtest.py
HARDWARE_DEPENDENCY: none (QEMU mode 9 device; host CPU)

CMD_M9_TRAJ=8 runs L1=m+l in-place steps with c=g2^(2^s), squaring g2 and its inverse
each step, then L2=l steps with c=x^(-2^s). With all controls one, the final x is
g2^(2^L1-1) * x^(-(2^L2-1)) mod N and y is zero after every step.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time

SOCK = "/tmp/opencode/qtest-m9traj.sock"
LOG = "/tmp/opencode/qtest-m9traj.log"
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


def main():
    n = 2048
    N = (1 << 2048) - 159
    g = 3
    g2 = pow(g, 2, N)
    g2_inv = pow(g2, -1, N)
    x = pow(g2, (N - 1) // 2, N)
    x_inv = pow(x, -1, N)
    m = n // 2
    l = m + 6
    L1 = m + l
    L2 = l
    count = (n + 31) // 32 + 1

    write_limbs(bar + 0x3000, N, count)
    write_limbs(bar + 0x3000 + 4 * 192, x_inv, count)
    write_limbs(bar + 0x3000 + 4 * 256, g2, count)
    write_limbs(bar + 0x3000 + 4 * 320, g2_inv, count)
    write_limbs(bar + 0x3000 + 4 * 384, x, count)
    write_tape(1, 0, n)
    wmem(bar + 0x10, n)
    wmem(bar + 0x6c, 1)
    wmem(bar + 0x38, 9)

    t0 = time.time()
    wmem(bar + 0x20, 8)  # CMD_M9_TRAJ
    wall = time.time() - t0
    xo, yo = read_tape(n)
    expected = pow(g2, (1 << L1) - 1, N) * pow(x_inv, (1 << L2) - 1, N) % N
    err = rmem(bar + 0x0c)
    steps = rmem(bar + 0x1c)
    print(f"trajectory steps={steps} (want {L1 + L2}) wall={wall:.1f}s error={err}")
    print(f"  x match={xo == expected} got_bits={xo.bit_length()} exp_bits={expected.bit_length()}")
    print(f"  y zero={yo == 0}")
    ok = steps == L1 + L2 and err == 0 and xo == expected and yo == 0

    wmem(bar + 0x20, 9)  # CMD_M9_TRAJ_REV
    xr, yr = read_tape(n)
    fixed = rmem(bar + 0x18)
    err_r = rmem(bar + 0x0c)
    steps_r = rmem(bar + 0x1c)
    print(f"reverse steps={steps_r} x_one={xr == 1} y_zero={yr == 0} "
          f"fixed={fixed} error={err_r}")
    ok = ok and steps_r == L1 + L2 and err_r == 0 and xr == 1 and yr == 0 and fixed == 1
    print("MODE9 TRAJECTORY QTEST", "PASS" if ok else "FAIL")
    qemu.terminate()
    qemu.wait(timeout=5)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
