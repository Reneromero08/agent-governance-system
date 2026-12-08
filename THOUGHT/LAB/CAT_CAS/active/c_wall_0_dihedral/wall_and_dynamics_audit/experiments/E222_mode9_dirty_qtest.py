"""E222 mode 9 dirty-independent adder qtest at n=2048.

FRAME: readout

OFF-FRAME: verifies a fixed device operation. No break.

CARRIER: phase_cavity
REPRO: python3 experiments/E222_mode9_dirty_qtest.py
HARDWARE_DEPENDENCY: none (QEMU mode 9 device; host CPU)

CMD_M9_BITADD_DIRTY=13 runs the Cuccaro add and then subtracts the initial carry
from the sum, so y_out = (y + c) mod 2^n for every ancilla state. The overflow
ancilla still records the uncorrected carry. CMD_M9_BITADD=10 keeps the carry-in
semantics and is the control.
"""
from __future__ import annotations

import os
import random
import socket
import subprocess
import sys
import time

SOCK = "/tmp/opencode/qtest-m9dirty.sock"
LOG = "/tmp/opencode/qtest-m9dirty.log"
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


def write_tape(y, anc, n):
    bits = [0] * n + [(y >> i) & 1 for i in range(n)] + [anc & 1, (anc >> 1) & 1]
    wbytes(bar + 0x500000, bits)


def read_tape(n):
    bs = rbytes(bar + 0x500000, 2 * n + 2)
    y = sum(b << i for i, b in enumerate(bs[n:2*n]))
    anc = bs[2*n] | (bs[2*n+1] << 1)
    return y, anc


def main():
    rng = random.Random(22280)
    n = 2048
    N = (1 << 2048) - 159
    c = (1 << 2047) | rng.getrandbits(2047) | 1
    count = (n + 31) // 32 + 1
    write_limbs(bar + 0x3000, N, count)
    write_limbs(bar + 0x3200, c, count)
    wmem(bar + 0x10, n)
    wmem(bar + 0x38, 9)
    M = 1 << n
    y0 = rng.randrange(1, M)
    ok = True
    for anc in range(4):
        a0 = anc & 1
        a1 = (anc >> 1) & 1
        write_tape(y0, anc, n)
        wmem(bar + 0x20, 13)  # CMD_M9_BITADD_DIRTY
        y, anco = read_tape(n)
        expect = (y0 + c) % M
        cout = (y0 + c + a0) >> n
        exp_anc = a0 | ((a1 ^ cout) << 1)
        steps = rmem(bar + 0x1c)
        err = rmem(bar + 0x0c)
        good = y == expect and anco == exp_anc and steps == 2 * n and err == 0
        ok &= good
        print(f"  {'PASS' if good else 'FAIL'}  anc={anc} independent={y==expect} "
              f"anc_ok={anco==exp_anc} ccx={steps} err={err}")

    write_tape(y0, 1, n)
    wmem(bar + 0x20, 10)  # control: uncorrected carry-in
    y, _ = read_tape(n)
    ctrl_ok = y == (y0 + c + 1) % M and y != (y0 + c) % M
    ok &= ctrl_ok
    print(f"  {'PASS' if ctrl_ok else 'FAIL'}  control keeps the carry-in (y differs by 1)")
    print("MODE9 DIRTY-INDEPENDENT ADD QTEST", "PASS" if ok else "FAIL")
    qemu.terminate()
    qemu.wait(timeout=5)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
