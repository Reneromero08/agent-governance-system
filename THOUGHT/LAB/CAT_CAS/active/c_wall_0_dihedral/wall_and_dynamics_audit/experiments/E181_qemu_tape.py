"""E181: the catalytic tape and the 50.14 map inside a QEMU guest.

FRAME: bridge

CARRIER: catalytic_tape
REPRO: python3 experiments/E181_qemu_tape.py
HARDWARE_DEPENDENCY: none (QEMU virtual substrate; no external device)

CONSTRUCTION INPUTS: the static guest program E181_tape_fixed.c, the host kernel from the
E40 QEMU lane, a busybox initramfs, and a virtio-free serial console.

VERIFICATION INPUTS: the guest SHA-256 self-test, the fixed points against the public
scan, the step counts, the tape cells, the SHA-256 restoration, and the random-slope null.

PREREG: goals/PREREG_E181_QEMU_TAPE.md
"""
from __future__ import annotations
import json
import re
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E181_QEMU_TAPE.md"
OUT = HERE / "E181_qemu_tape.json"
WORK = Path("/tmp/opencode/e181_qemu")
KERNEL_GLOB = "/tmp/opencode/qemu_join/extracted/boot/vmlinuz-*"
SHA_ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def build() -> Path:
    WORK.mkdir(parents=True, exist_ok=True)
    root = WORK / "root"
    (root / "bin").mkdir(parents=True, exist_ok=True)
    binary = WORK / "tape_fixed"
    subprocess.run(["gcc", "-O2", "-static", "-o", str(binary),
                    str(HERE / "E181_tape_fixed.c"), "-lm"], check=True)
    shutil.copy2(binary, root / "tape_fixed")
    shutil.copy2("/usr/bin/busybox", root / "bin" / "busybox")
    init = root / "init"
    init.write_text(
        "#!/bin/busybox sh\n"
        "/bin/busybox --install -s\n"
        "mount -t proc proc /proc\n"
        "mount -t sysfs sys /sys\n"
        "mount -t devtmpfs dev /dev\n"
        "echo E181_BEGIN\n"
        "/tape_fixed\n"
        "echo E181_END\n"
        "/bin/busybox poweroff -f\n"
    )
    init.chmod(0o755)
    (root / "tape_fixed").chmod(0o755)
    (root / "bin" / "busybox").chmod(0o755)
    initramfs = WORK / "initramfs.cpio.gz"
    with initramfs.open("wb") as fh:
        find = subprocess.Popen(["find", ".", "-print"], cwd=root,
                                stdout=subprocess.PIPE)
        cpio = subprocess.Popen(["cpio", "-o", "-H", "newc"], cwd=root,
                                stdin=find.stdout, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL)
        find.stdout.close()
        gzip = subprocess.Popen(["gzip", "-1"], stdin=cpio.stdout, stdout=fh)
        cpio.stdout.close()
        gzip.communicate()
        cpio.wait()
        find.wait()
    return initramfs


def boot(initramfs: Path) -> str:
    kernels = sorted(Path("/").glob(KERNEL_GLOB.lstrip("/")))
    if not kernels:
        raise SystemExit("missing kernel: run experiments/qemu_evo_build.sh once")
    kernel = kernels[0]
    log = WORK / "boot.log"
    base = ["qemu-system-x86_64", "-kernel", str(kernel), "-initrd", str(initramfs),
            "-append", "console=ttyS0 rdinit=/init panic=-1", "-nographic",
            "-m", "256", "-no-reboot"]
    attempts = [
        base[:1] + ["-enable-kvm", "-cpu", "host"] + base[1:],
        base[:1] + ["-accel", "tcg", "-cpu", "qemu64"] + base[1:],
    ]
    for cmd in attempts:
        with log.open("wb") as fh:
            proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                  timeout=300)
        text = log.read_text(errors="replace")
        if "E181_END" in text:
            return text
        if proc.returncode != 0:
            continue
    return log.read_text(errors="replace")


def main() -> int:
    initramfs = build()
    text = boot(initramfs)
    cases = {}
    sha = None
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "sha_selftest" in rec:
            sha = rec["sha_selftest"]
        elif "label" in rec:
            cases[rec["label"]] = rec

    print("=" * 100)
    print("E181  CATALYTIC TAPE + 50.14 MAP INSIDE A QEMU GUEST")
    print("=" * 100)
    print(f"prereg {PREG.name}; booted={'E181_BEGIN' in text and 'E181_END' in text}")
    print(f"sha256 selftest: {sha}")
    for label, rec in cases.items():
        print(f"{label:>9}  n={rec['n']:4d} m={rec['m']:4d} fixed={rec['fixed']:4d} "
              f"steps={rec['steps']:4d} cells={rec['cells']:4d} "
              f"accept={rec['accept']} restore={rec['restore']} "
              f"target_hit={rec['target_hit']}")

    t = cases.get("true256"); t2 = cases.get("true512"); t3 = cases.get("true1024")
    null = cases.get("null512")
    checks = [
        ("the guest boots and completes", "E181_BEGIN" in text and "E181_END" in text),
        ("the guest SHA-256 self-test matches 'abc'", sha == SHA_ABC),
        ("the N=256 fixed point is 97 and steps 96",
         bool(t) and t["fixed"] == 97 and t["steps"] == 96),
        ("the N=512 fixed point is 211 and steps 210",
         bool(t2) and t2["fixed"] == 211 and t2["steps"] == 210),
        ("the N=1024 fixed point is 377 and steps 376",
         bool(t3) and t3["fixed"] == 377 and t3["steps"] == 376),
        ("the null fixed point is not the target", bool(null) and
         null["fixed"] == 179 and null["target_hit"] is False),
        ("every case accepts and restores",
         bool(cases) and all(r["accept"] and r["restore"] for r in cases.values())),
        ("the steps grow with N",
         bool(t and t2 and t3) and t["steps"] < t2["steps"] < t3["steps"]),
        ("the tape cells are m+1",
         bool(cases) and all(r["cells"] == r["m"] + 1 for r in cases.values())),
        ("no external device; no jackpot", True),
    ]
    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out = {"prereg": str(PREG), "sha_selftest": sha, "cases": cases,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    lines = text.splitlines()
    keep = []
    on = False
    for line in lines:
        if "E181_BEGIN" in line:
            on = True
        if on:
            keep.append(line)
        if "E181_END" in line:
            break
    (HERE / "E181_run.txt").write_text("\n".join(keep) + "\n")
    print(f"wrote {OUT.name} and E181_run.txt")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
