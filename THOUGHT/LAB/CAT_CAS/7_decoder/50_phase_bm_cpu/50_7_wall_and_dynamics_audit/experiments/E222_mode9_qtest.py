"""E222 mode 9 qtest: drive qemu-phase-tape mode 9 over the QEMU qtest socket.

FRAME: readout

OFF-FRAME: verifies the C device's exact modular multiply and byte restoration. No break.

CARRIER: phase_cavity
REPRO: python3 experiments/E222_mode9_qtest.py
HARDWARE_DEPENDENCY: none (QEMU mode 9 device; host CPU)

The device source is experiments/hw/qemu-phase-tape-mode9.c. The qtest programs BAR0,
writes the modulus limbs to the phase area and x/y/ancilla to the 4098-byte tape at
BAR+0x500000, then runs CMD_M9_MUL and CMD_M9_INV and checks REG_FIXED.
"""
import os, socket, subprocess, time, sys

SOCK = "/tmp/opencode/qtest-m9.sock"
LOG = "/tmp/opencode/qtest-m9.log"
for p in (SOCK, LOG):
    try: os.unlink(p)
    except FileNotFoundError: pass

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

def outl(port, val): cmd(f"outl 0x{port:x} 0x{val:x}")
def inl(port): return int(cmd(f"inl 0x{port:x}"), 16)
def bswap(v): return int.from_bytes(v.to_bytes(4, "big"), "little")
def wmem(addr, val): cmd(f"write 0x{addr:x} 0x4 0x{bswap(val):08x}")
def rmem(addr): return bswap(int(cmd(f"read 0x{addr:x} 0x4"), 16))

PCI = 0x80000000 | (4 << 11)
outl(0xcf8, PCI | 0x10); outl(0xcfc, 0xffffffff)
mask = inl(0xcfc)
outl(0xcfc, 0xfe000000)
outl(0xcf8, PCI | 0x04); outl(0xcfc, 0x2)
outl(0xcf8, PCI | 0x10); bar = inl(0xcfc) & 0xfffffff0
print(f"BAR mask=0x{mask:08x} bar=0x{bar:08x}")
assert bar == 0xfe000000, bar

magic = rmem(bar)
print(f"MAGIC=0x{magic:08x}")
assert magic == 0x54505431

def wbytes(addr, bs):
    bs = list(bs)
    bs += [0] * ((-len(bs)) % 4)
    for i in range(0, len(bs), 4):
        cmd(f"write 0x{addr+i:x} 0x4 0x{bs[i]:02x}{bs[i+1]:02x}{bs[i+2]:02x}{bs[i+3]:02x}")

def rbytes(addr, count):
    out = []
    for i in range((count + 3) // 4):
        r = cmd(f"read 0x{addr+4*i:x} 0x4")
        h = r[2:] if r.startswith("0x") else r
        h = h.zfill(8)
        out += [int(h[2*k:2*k+2], 16) for k in range(4)]
    return out[:count]

def write_bits(n, x, y, anc=0):
    bits = [(x >> i) & 1 for i in range(n)]
    bits += [(y >> i) & 1 for i in range(n)]
    bits += [(anc >> i) & 1 for i in range(2)]
    wbytes(bar + 0x500000, bits)
    return bits

def read_bits(n):
    bs = rbytes(bar + 0x500000, 2 * n + 2)
    return bs[:n], bs[n:2*n], bs[2*n] + 2 * bs[2*n+1]

def case(x, y, expect, n=16, a=3, N=10403):
    write_bits(n, x, y)
    xb, yb, anc = read_bits(n)
    assert xb == [(x >> i) & 1 for i in range(n)]
    L = (n + 31) // 32 + 1
    for i in range(L):
        wmem(bar + 0x3000 + 4 * i, (N >> (32 * i)) & 0xffffffff)
    wmem(bar + 0x10, n); wmem(bar + 0x6c, a); wmem(bar + 0x38, 9)
    print(f"regs n={rmem(bar+0x10)} a={rmem(bar+0x6c)} mode={rmem(bar+0x38)} "
          f"Nphase={rmem(bar+0x3000)}")
    wmem(bar + 0x20, 3)  # CMD_M9_MUL
    print(f"after mul status={rmem(bar+0x08)} error={rmem(bar+0x0c)} "
          f"steps={rmem(bar+0x1c)} fixed={rmem(bar+0x18)}")
    xb, yb, anc = read_bits(n)
    got = sum(b << i for i, b in enumerate(yb))
    err = rmem(bar + 0x0c)
    print(f"case n={n} xbits={x.bit_length()} ybits={y.bit_length()}: "
          f"mul={'PASS' if got == expect else 'FAIL'} error={err}")
    assert got == expect and err == 0
    wmem(bar + 0x20, 4)  # CMD_M9_INV
    xb, yb, anc = read_bits(n)
    back = sum(b << i for i, b in enumerate(yb))
    fixed = rmem(bar + 0x18)
    err = rmem(bar + 0x0c)
    print(f"case n={n} restore={'PASS' if back == y else 'FAIL'} "
          f"fixed={fixed} error={err}")
    assert back == y and fixed == 1 and err == 0

case(1234, 5678, (5678 + 3 * 1234) % 10403)
case(10000, 10000, (10000 + 3 * 10000) % 10403)
N2048 = (1 << 2048) - 159
case(N2048 // 3, N2048 // 5, (N2048 // 5 + 3 * (N2048 // 3)) % N2048, 2048, 3, N2048)
print("MODE9 QTEST PASS")
qemu.terminate(); qemu.wait(timeout=5)
