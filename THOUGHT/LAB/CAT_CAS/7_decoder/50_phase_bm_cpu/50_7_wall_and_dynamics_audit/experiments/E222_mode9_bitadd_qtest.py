"""E222 mode 9 upgrade C qtest: the bit-level Cuccaro adder on the tape.

FRAME: readout

OFF-FRAME: verifies a fixed device primitive. No break.

CARRIER: phase_cavity
REPRO: python3 experiments/E222_mode9_bitadd_qtest.py
HARDWARE_DEPENDENCY: none (QEMU mode 9 device; host CPU)

CMD_M9_BITADD=10 adds the n-bit constant c to y with the Cuccaro MAJ/UMA chain,
the carry in m9[2n] and the overflow XORed into m9[2n+1]. The clean adder gives
y_out = (y + c + anc0) mod 2^n, restores anc0, and reports 2n CCX in REG_STEPS and
the carry toggles in REG_ITER. CMD_M9_BITADD_SAB=11 skips the final UMA and must
report error=3.
"""
from __future__ import annotations

import os
import random
import socket
import subprocess
import sys
import time

SOCK = "/tmp/opencode/qtest-m9c.sock"
LOG = "/tmp/opencode/qtest-m9c.log"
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
    bits = [0] * n + [(y >> i) & 1 for i in range(n)] + [(anc >> 0) & 1, (anc >> 1) & 1]
    wbytes(bar + 0x500000, bits)


def read_tape(n):
    bs = rbytes(bar + 0x500000, 2 * n + 2)
    y = sum(b << i for i, b in enumerate(bs[n:2*n]))
    anc = bs[2*n] | (bs[2*n+1] << 1)
    return y, anc


def main():
    rng = random.Random(22260)
    n = 2048
    N = (1 << 2048) - 159
    c = (1 << 2047) | rng.getrandbits(2047) | 1
    count = (n + 31) // 32 + 1
    write_limbs(bar + 0x3000, N, count)
    write_limbs(bar + 0x3200, c, count)
    wmem(bar + 0x10, n)
    wmem(bar + 0x38, 9)
    M = 1 << n
    ok = True
    y0 = rng.randrange(1, M)
    for anc0 in range(4):
        y = y0
        a0 = anc0 & 1
        a1 = (anc0 >> 1) & 1
        write_tape(y, anc0, n)
        wmem(bar + 0x20, 10)  # CMD_M9_BITADD
        yo, anco = read_tape(n)
        s = y + c + a0
        expect = s % M
        cout = s >> n
        exp_anc = a0 | ((a1 ^ cout) << 1)
        steps = rmem(bar + 0x1c)
        toggles = rmem(bar + 0x28)
        err = rmem(bar + 0x0c)
        good = yo == expect and anco == exp_anc and steps == 2 * n and err == 0
        ok &= good
        print(f"  {'PASS' if good else 'FAIL'}  anc={anc0} y_ok={yo==expect} "
              f"anc_ok={anco==exp_anc} ccx={steps} toggles={toggles} err={err}")

    write_tape(y0, 0, n)
    wmem(bar + 0x20, 11)  # CMD_M9_BITADD_SAB
    yo, anco = read_tape(n)
    err = rmem(bar + 0x0c)
    status = rmem(bar + 0x08)
    sab_ok = err == 3 and status == 2
    ok &= sab_ok
    print(f"  {'PASS' if sab_ok else 'FAIL'}  sabotage detected err={err} status={status}")
    print("MODE9 C BITADD QTEST", "PASS" if ok else "FAIL")
    qemu.terminate()
    qemu.wait(timeout=5)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
