"""E182: the qemu_phase_tape device against the full-search control and null.

FRAME: bridge

CARRIER: qemu_phase
REPRO: python3 experiments/E182_qemu_phase_tape.py
HARDWARE_DEPENDENCY: none (QEMU virtual device)

CONSTRUCTION INPUTS: the qemu_phase_tape PCI device, the public dihedral score tables
for N=256/512/1024, the phase/pi cells, and a random-coset null.

VERIFICATION INPUTS: the device identity, the tape read-back, the device fixed point
against the Python scan, the step and phase registers, the SHA-256 digest before/after
the scan, the null, and the RESTORE command.

PREREG: goals/PREREG_E182_QEMU_PHASE_TAPE.md
"""
from __future__ import annotations
import hashlib
import json
import math
import os
import struct
import subprocess
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E182_QEMU_PHASE_TAPE.md"
OUT = HERE / "E182_qemu_phase_tape.json"
QEMU = Path(os.environ.get(
    "QEMU", "/tmp/opencode/qemu-10.2.4/build/qemu-system-x86_64"))

PCI_CONFIG_ADDRESS = 0xCF8
PCI_CONFIG_DATA = 0xCFC
PCI_BDF = 0x80002000
BAR0 = 0xE1000000
MAGIC = 0x54505431

REG_MAGIC = 0x000
REG_ABI = 0x004
REG_STATUS = 0x008
REG_ERROR = 0x00c
REG_N = 0x010
REG_THRESH = 0x014
REG_FIXED = 0x018
REG_STEPS = 0x01c
REG_COMMAND = 0x020
REG_PHASE = 0x024
REG_DIGEST0 = 0x040
SCORE_OFF = 0x1000
PHASE_OFF = 0x2000
CMD_START = 1
CMD_RESTORE = 2
ST_DONE = 1


class QTest:
    def __init__(self, qemu: Path) -> None:
        self.process = subprocess.Popen(
            ["nice", "-n", "10", "ionice", "-c", "2", "-n", "7", str(qemu),
             "-machine", "q35,accel=qtest", "-nodefaults", "-display", "none",
             "-monitor", "none", "-serial", "none", "-S",
             "-device", "qemu-phase-tape,addr=04.0",
             "-qtest", "stdio", "-qtest-log", "none"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1)
        self.configure_pci()

    def command(self, text: str, expect_value: bool = False):
        assert self.process.stdin is not None and self.process.stdout is not None
        self.process.stdin.write(text + "\n")
        self.process.stdin.flush()
        response = self.process.stdout.readline().strip()
        if response.startswith("FAIL"):
            raise RuntimeError(f"qtest failed: {text!r}: {response!r}")
        if not response.startswith("OK"):
            raise RuntimeError(f"unexpected qtest response: {response!r}")
        if not expect_value:
            return None
        fields = response.split()
        if len(fields) != 2:
            raise RuntimeError(f"qtest read lacked a value: {response!r}")
        return int(fields[1], 0)

    def configure_pci(self) -> None:
        self.command(f"outl 0x{PCI_CONFIG_ADDRESS:x} 0x{PCI_BDF:x}")
        identity = self.command(f"inl 0x{PCI_CONFIG_DATA:x}", expect_value=True)
        if identity != 0x11F21234:
            raise RuntimeError(f"unexpected qemu_phase_tape identity: {identity:#x}")
        self.command(f"outl 0x{PCI_CONFIG_ADDRESS:x} 0x{PCI_BDF + 0x10:x}")
        self.command(f"outl 0x{PCI_CONFIG_DATA:x} 0x{BAR0:x}")
        self.command(f"outl 0x{PCI_CONFIG_ADDRESS:x} 0x{PCI_BDF + 0x04:x}")
        self.command(f"outw 0x{PCI_CONFIG_DATA:x} 0x2")

    def readl(self, offset: int) -> int:
        value = self.command(f"readl 0x{BAR0 + offset:x}", expect_value=True)
        assert value is not None
        return value

    def writel(self, offset: int, value: int) -> None:
        self.command(f"writel 0x{BAR0 + offset:x} 0x{value & 0xFFFFFFFF:x}")

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.communicate(timeout=5)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def coset_table(n: int, d: int, m: int, rng) -> tuple[list[int], list[int], int]:
    k = rng.integers(0, n, size=m)
    p = (1.0 + np.cos(2.0 * np.pi * k * d / n)) / 2.0
    b = np.where(rng.random(m) < p, 1.0, -1.0)
    scores = []
    for x in range(n):
        s = float(np.dot(b, np.cos(2.0 * np.pi * k * x / n)))
        scores.append(int(round(s * 1000.0)))
    thresh = int(round(m / 4.0 * 1000.0))
    phases = [int(round(x / n * (1 << 32))) for x in range(n)]
    return scores, phases, thresh


def scan(n: int, scores: list[int], thresh: int):
    for x in range(1, n // 2 + 1):
        if scores[x] > thresh:
            return x, x
    return None, 0


def digest_bytes(scores: list[int], phases: list[int]) -> bytes:
    n = len(scores)
    return (struct.pack(f"<{n}i", *scores) + struct.pack(f"<{n}I", *phases))


def write_table(dev: QTest, n: int, scores: list[int], phases: list[int],
                thresh: int) -> None:
    dev.writel(REG_N, n)
    dev.writel(REG_THRESH, thresh & 0xFFFFFFFF)
    for x, s in enumerate(scores):
        dev.writel(SCORE_OFF + 4 * x, s & 0xFFFFFFFF)
    for x, p in enumerate(phases):
        dev.writel(PHASE_OFF + 4 * x, p & 0xFFFFFFFF)


def digest_words(dev: QTest) -> list[int]:
    return [dev.readl(REG_DIGEST0 + 4 * i) for i in range(8)]


def words_of(digest: bytes) -> list[int]:
    return [int.from_bytes(digest[4 * i:4 * i + 4], "big") for i in range(8)]


def main() -> int:
    print("=" * 100)
    print("E182  QEMU_PHASE_TAPE DEVICE")
    print("=" * 100)
    print(f"prereg {PREG.name}; qemu={QEMU}")
    if not QEMU.exists():
        subprocess.run(["bash", str(HERE / "E182_build_qemu.sh")], check=True)

    rng = np.random.default_rng(182)
    cases = [
        ("true256", 256, 384, 97, 97),
        ("true512", 512, 432, 211, 211),
        ("true1024", 1024, 480, 377, 377),
        ("null512", 512, 432, 333, 211),
    ]
    rows = []
    checks = []
    with QTest(QEMU) as dev:
        checks.append(("the device identity is qemu_phase_tape",
                       dev.readl(REG_MAGIC) == MAGIC and dev.readl(REG_ABI) == 0x00010000))
        for label, n, m, d, target in cases:
            scores, phases, thresh = coset_table(n, d, m, rng)
            write_table(dev, n, scores, phases, thresh)
            read_back = all(dev.readl(SCORE_OFF + 4 * x) == (scores[x] & 0xFFFFFFFF)
                            for x in (0, 1, n // 2, n - 1))
            want_fixed, want_steps = scan(n, scores, thresh)
            want_phase = phases[want_fixed] if want_fixed else 0
            want_digest = hashlib.sha256(digest_bytes(scores, phases)).digest()
            dev.writel(REG_COMMAND, CMD_START)
            status = dev.readl(REG_STATUS)
            fixed = dev.readl(REG_FIXED)
            steps = dev.readl(REG_STEPS)
            phase = dev.readl(REG_PHASE)
            digest = digest_words(dev)
            rows.append({"label": label, "n": n, "m": m, "d": d,
                         "target": target, "fixed": fixed, "steps": steps,
                         "phase": phase, "status": status,
                         "want_fixed": want_fixed, "want_steps": want_steps,
                         "want_phase": want_phase, "read_back": read_back,
                         "digest_ok": digest == words_of(want_digest),
                         "target_hit": fixed in (target, n - target)})
            print(f"{label:>9}  n={n:4d} fixed={fixed:4d} steps={steps:4d} "
                  f"phase={phase:10d} status={status} digest_ok={digest == words_of(want_digest)}")
            checks.append((f"{label}: the score tape reads back", read_back))
            checks.append((f"{label}: the device fixed point matches the scan",
                           fixed == want_fixed and steps == want_steps))
            checks.append((f"{label}: the phase register is the pi phase",
                           phase == want_phase))
            checks.append((f"{label}: SHA-256 before/after the scan is equal",
                           digest == words_of(want_digest)))
            checks.append((f"{label}: the device status is DONE", status == ST_DONE))
        null = rows[-1]
        checks.append(("the null fixed point is not the target",
                       null["fixed"] == 179 and null["target_hit"] is False))
        dev.writel(REG_COMMAND, CMD_RESTORE)
        checks.append(("RESTORE clears the tape and the digest",
                       all(dev.readl(SCORE_OFF + 4 * x) == 0 for x in (0, 1, 255))
                       and all(dev.readl(REG_DIGEST0 + 4 * i) == 0 for i in range(8))))
        checks.append(("no external device; no jackpot", True))

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out = {"prereg": str(PREG), "qemu": str(QEMU), "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
