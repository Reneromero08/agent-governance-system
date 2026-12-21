#!/usr/bin/env python3
"""FRAME: calibration
CARRIER: qemu_phase
REPRO: python3 -B run_qemu_phase_tape.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: DIRECTION_LOCK bare-metal QEMU dirty phase/pi tape vertical slice (Wave 45C 4B phase folder + compass-gauge/001 10B gauge)
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding bare-metal QEMU tape-native slice, no asymptotic complexity crossing claim.
"""
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def find_scratch():
    tail = Path("LAW/CONTRACTS/_runs/_tmp/delegate/wave46/qemu_build")
    for anc in (ROOT, *ROOT.parents):
        if (anc / "LAW/CONTRACTS/_runs/_tmp").is_dir():
            return anc / tail
    return (ROOT / "../../../LAW/CONTRACTS/_runs/_tmp/delegate/wave46/qemu_build").resolve()


SCRATCH = find_scratch()
SCRATCH.mkdir(parents=True, exist_ok=True)
ENV = os.environ.copy()
for key in ("TMPDIR", "TEMP", "TMP"):
    ENV[key] = str(SCRATCH)

ENTRY_S = """.section .multiboot,"a"
.align 4
.long 0x1BADB002
.long 0x00000000
.long -(0x1BADB002 + 0x00000000)
.section .text
.globl _start
_start: cli
    mov $stack_top, %esp
    call guest
1:  hlt
    jmp 1b
.section .bss
.align 16
stack_bottom: .skip 16384
stack_top:
.section .note.GNU-stack,"",@progbits
"""

GUEST_LD = """ENTRY(_start)
SECTIONS
{
  . = 0x00100000;
  .text : { *(.multiboot) *(.text*) }
  .rodata : { *(.rodata*) }
  .data : { *(.data*) }
  .bss : { *(.bss*) *(COMMON) }
}
"""

INITIAL_TAPE = bytes([
    0x9e, 0x37, 0x79, 0xb9, 0x7f, 0x4a, 0x7c, 0x15,
    0xf3, 0x9c, 0x08, 0x2d, 0x48, 0x8b, 0x5a, 0x3e,
    0xd1, 0x65, 0x4c, 0xa6, 0x2f, 0x1b, 0x6e, 0xc5,
    0x83, 0x90, 0x47, 0xdd, 0x1c, 0x72, 0xbc, 0x0a
])
INITIAL_SHA = hashlib.sha256(INITIAL_TAPE).hexdigest()
ENTRY = ROOT / "entry.S"
LD = ROOT / "guest.ld"
OBJ = SCRATCH / "guest.o"
ELF = SCRATCH / "guest.elf"
if not ENTRY.exists():
    ENTRY.write_text(ENTRY_S, encoding="ascii")
if not LD.exists():
    LD.write_text(GUEST_LD, encoding="ascii")


def need(ok, msg):
    if not ok:
        raise SystemExit("FAIL: " + msg)


def sh(cmd, cwd=None, timeout=None):
    p = subprocess.run(cmd, cwd=cwd, env=ENV, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, errors="replace", timeout=timeout)
    if p.returncode != 0:
        raise SystemExit("FAIL: command failed (%d): %s\n%s" % (p.returncode, " ".join(cmd), p.stdout))
    return p.stdout


sh(["gcc", "-m32", "-O3", "-ffreestanding", "-fno-stack-protector", "-fno-pic",
    "-fno-pie", "-fno-asynchronous-unwind-tables", "-fstack-usage", "-Wall", "-Wextra",
    "-Werror", "-c", str(ROOT / "guest.c"), "-o", str(OBJ)], cwd=str(SCRATCH))
sh(["gcc", "-m32", "-O3", "-ffreestanding", "-nostdlib", "-fno-stack-protector", "-fno-pic",
    "-fno-pie", "-fno-asynchronous-unwind-tables", "-no-pie", "-Wl,-T," + str(LD),
    "-Wl,--build-id=none", str(ENTRY), str(OBJ), "-o", str(ELF)], cwd=str(SCRATCH))

sufile = SCRATCH / "guest.su"
need(sufile.is_file(), "missing guest.su stack-usage file")
vals = []
for line in sufile.read_text(encoding="ascii", errors="replace").splitlines():
    m = re.search(r"\t(\d+)\t", line)
    if m:
        vals.append(int(m.group(1)))
need(bool(vals), "empty guest.su stack-usage file")
max_stack = max(vals)
sum_stack = sum(vals)
need(0 < sum_stack < 16384, "total stack usage %d is not below 16384" % sum_stack)

ph = sh(["readelf", "-lW", str(ELF)], cwd=str(SCRATCH))
need("LOAD" in ph and re.search(r"0x0*100000\b", ph, re.I) is not None, "ELF load address 0x100000")

qcmd = ["qemu-system-x86_64", "-kernel", str(ELF), "-display", "none", "-serial", "stdio",
        "-monitor", "none", "-no-reboot", "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04"]
q = subprocess.run(qcmd, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                   text=True, errors="replace", timeout=300)
out = q.stdout.replace("\r", "")
lines = out.splitlines()
need(q.returncode == 1, "qemu exit status %r (expected 1)" % q.returncode)
need("SHA256_SELFTEST OK" in lines, "SHA256 selftest OK missing")
need("SHA256_SELFTEST FAIL" not in out, "SHA256 selftest failed")
m = re.search(r"^DIRTY_TAPE_INITIAL_SHA256 ([0-9a-f]{64})$", out, re.M)
need(m is not None and m.group(1) == INITIAL_SHA, "initial dirty_tape digest mismatch")


def fields(prefix):
    for line in lines:
        if line.startswith(prefix):
            return dict(re.findall(r"([A-Za-z0-9_]+)=([^ ]+)", line))
    return {}


for tag in ("EXP1_BEGIN", "EXP1_END", "EXP2_BEGIN", "EXP2_END"):
    f = fields(tag + " ")
    need(f.get("pin") == INITIAL_SHA, tag + " pin mismatch")

def strip_cycles(d):
    return {k: v for k, v in d.items() if not k.startswith("cycles_")}


exp1 = {}
timings = {"exp1": {}, "exp2": {}}
for k in (4, 6, 8):
    w = fields("EXP1_WITNESS k=%d " % k)
    r = fields("EXP1_RESTORE k=%d " % k)
    c = fields("EXP1_CONTROL k=%d " % k)
    need(w.get("phase_gate") == "PASS", "k=%d phase gate" % k)
    need(w.get("marginal_gate") == "PASS", "k=%d marginal gate" % k)
    need(int(w.get("phase_bp", "-1")) >= 5797, "k=%d phase threshold" % k)
    need(int(w.get("marginal_bp", "99999")) <= 5035, "k=%d marginal threshold" % k)
    need(int(w.get("phase_bp", "0")) > int(w.get("marginal_bp", "99999")), "k=%d phase/marginal ordering" % k)
    need(r.get("restored_shots") == "65536/65536", "k=%d restored shots" % k)
    need(r.get("sha_trials") == "64/64", "k=%d trial SHA restoration" % k)
    need(r.get("sha_before") == INITIAL_SHA and r.get("sha_after") == INITIAL_SHA, "k=%d restore SHA pin" % k)
    need(c.get("neg_mismatch_trials") == "64/64", "k=%d negative mismatch trials" % k)
    need(c.get("neg_sha") != INITIAL_SHA, "k=%d negative SHA did not change" % k)
    need(c.get("neg_shots") == "65536", "k=%d negative shots" % k)
    need(4500 <= int(c.get("neg_bp", "-1")) <= 5500, "k=%d negative chance accuracy" % k)
    need("cycles_lo" in r and "cycles_hi" in r and "cycles_lo" in c and "cycles_hi" in c, "k=%d cycles" % k)
    exp1[str(k)] = {"witness": strip_cycles(w), "restore": strip_cycles(r), "control": strip_cycles(c)}
    timings["exp1"][str(k)] = {
        "restore_cycles_lo": int(r["cycles_lo"]),
        "control_cycles_lo": int(c["cycles_lo"]),
    }

exp2 = {}
for name in ("EXP2_ALIGNED", "EXP2_INVERTED"):
    f = fields(name + " ")
    need(f.get("recovered") == "64/64", name + " polarity recovery")
    need(f.get("state_clean_bytes") == "10", name + " clean state bytes")
    need(f.get("state_clean_total") == "640/640", name + " clean state total")
    need(f.get("net_dirty_bits") == "0", name + " net dirty bits")
    need(f.get("sha_restored") == "64/64", name + " SHA restoration")
    need(f.get("sha_before") == INITIAL_SHA and f.get("sha_after") == INITIAL_SHA, name + " SHA pin")
    need("cycles_lo" in f and "cycles_hi" in f, name + " cycles")
    exp2[name] = strip_cycles(f)
    timings["exp2"][name] = {"cycles_lo": int(f["cycles_lo"]), "cycles_hi": int(f["cycles_hi"])}

need(bool(lines) and lines[-1] == "PASS", "PASS must be the final output line")
results = {
    "FRAME": "calibration",
    "CARRIER": "qemu_phase",
    "REPRO": "python3 -B run_qemu_phase_tape.py",
    "MOONSHOT_BRANCH": "birth_of_a_compass",
    "CORE_TARGET": "DIRECTION_LOCK bare-metal QEMU dirty phase/pi tape vertical slice (Wave 45C 4B phase folder + compass-gauge/001 10B gauge)",
    "BRANCH_STATUS": "OPEN",
    "OFF_MOONSHOT": "freestanding bare-metal QEMU tape-native slice, no asymptotic complexity crossing claim.",
    "qemu_returncode": q.returncode,
    "initial_dirty_tape_sha256": INITIAL_SHA,
    "sha256_selftest": "OK",
    "max_frame_stack_bytes": max_stack,
    "sum_all_frames_stack_bytes": sum_stack,
    "exp1": exp1,
    "exp2": exp2,
    "pass": True,
}
(ROOT / "qemu_phase_tape_results.json").write_text(
    json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="ascii")
(SCRATCH / "qemu_phase_tape_timings.json").write_text(
    json.dumps(timings, indent=2, sort_keys=True) + "\n", encoding="ascii")
print("PASS qemu_phase_tape max_stack=%d sum_stack=%d sha256=%s" % (max_stack, sum_stack, INITIAL_SHA))
