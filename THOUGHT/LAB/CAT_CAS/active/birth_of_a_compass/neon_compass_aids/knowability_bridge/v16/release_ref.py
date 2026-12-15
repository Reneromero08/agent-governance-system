"""Verify the registered reference and bind the release build to its exact input files.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: reproduce the 222 registered jobs before linking the combined V16 image
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full result verification and finite regression tests
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, eight live bus words and 88 reserved words
TAPE-NATIVE LOOP: run the selected solver, verify the answer, and check restoration before proceeding
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/release_ref.py --reference
HARDWARE DEPENDENCY: Linux x86-64, GCC i386, libLLVM 21.1 for native tests, QEMU/KVM for guest tests
"""

import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import subprocess
import sys

import moment_reference as ref
from moment_reference import gate, build, h, managed, require, CONTROL, HERE


def owns(status, target, session, turn):
    """Several turns can share a thread. Require an explicit active owner and its unique payload."""
    owners = [r for r in status["active_turns"]
              if session and turn and (r["session_id"], r["turn_id"]) == (session, turn)]
    if len(owners) != 1:
        return False
    root = Path(owners[0]["payload_root"])
    if target.parent.parent != root or target.name != "payload":
        return False
    return managed(dict(active_turns=owners, managed_entries=status["managed_entries"]),
                   str(target), dict(CODEX_THREAD_ID=session))


def workspace():
    require(__debug__ and sys.dont_write_bytecode and os.getpriority(os.PRIO_PROCESS, 0) >= 15,
            "Run with nice -n 15 and Python -B without optimization")
    require(subprocess.check_output(["ionice", "-p", str(os.getpid())], text=True).strip().startswith("idle"),
            "Use ionice -c 3")
    p = Path(os.environ["TMPDIR"])
    status = json.loads(subprocess.check_output(["codex-scratch", "status", "--json"]))["turns"]
    require(p.is_absolute() and p.resolve(strict=True) == p and
            owns(status, p, os.environ.get("CODEX_THREAD_ID"), os.environ.get("V16_TURN_ID")) and
            subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "-T", p], text=True).strip()
            not in ("tmpfs", "ramfs", ""), "Expected the exact active disk-backed TEMP payload and V16_TURN_ID")
    require(os.access("/dev/kvm", os.R_OK | os.W_OK), "KVM unavailable")
    audit = HERE.parent / "audit_v15_1"
    build.pin(audit / "guarded_regression_receipt.json", ref.REFERENCE)
    build.pin(Path(h.__file__), CONTROL["runner_sha256"])
    build.pin(Path(gate.r.__file__), CONTROL["checks_sha256"])
    for name, sha in {**CONTROL["host_sources"], **CONTROL["full_source_sha256"]}.items():
        paths = [d / name for d in (audit, h.V11_DIR, HERE.parent) if (d / name).is_file()]
        require(len(paths) == 1, "Ambiguous reference " + name)
        build.pin(paths[0], sha)
    return p


def load():
    p = workspace()
    saved = json.loads((p / "release_reference.json").read_bytes())
    run = p / saved["run"]
    require(run.parent == p and run.resolve(strict=True) == run, "Reference location")
    base = saved["base"]
    base["elf_path"] = run / base["elf_path"]
    ref.verify(run, base)
    require(saved["objects"] == ref.objects(run), "Reference objects changed")
    return p, run, base


def prepare():
    p = workspace()
    marker = p / "release_reference.json"
    require(not marker.exists(), "Use the existing reference or a fresh managed allocation")
    print("Checking the 222 original guest cases", flush=True)
    # Preserve the complete historical console transcript as part of the local run.
    with (p / "reference_console.log").open("x") as log, redirect_stdout(log):
        run, base, _ = gate.r.run_suite()
    ref.verify(run, base)
    with marker.open("x") as stream:
        json.dump(dict(run=run.name, base=dict(base, elf_path=base["elf_path"].name),
                       objects=ref.objects(run)), stream)
    print("PASS", CONTROL["boots"], CONTROL["packet_serial_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", action="store_true", required=True)
    parser.parse_args()
    prepare()
