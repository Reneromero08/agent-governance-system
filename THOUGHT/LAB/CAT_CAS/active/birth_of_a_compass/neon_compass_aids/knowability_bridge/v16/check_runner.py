"""Exercise public batch results, a wrong image and a late failure after a good group.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: ensure the verified result is all-or-nothing across separate boots
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: a 16-stage OP18 packet followed by a direct OP57
TAPE-NATIVE LOOP: run, undo, verify, refuse a bad commitment and withhold output
REPRO: python -B -W error v16/check_runner.py with managed TMPDIR
HARDWARE DEPENDENCY: none beyond QEMU/KVM
"""

import json
from pathlib import Path
from unittest.mock import patch

import run_verified as cli
from gram_search import h, sha


def invoke(*args, error=None):
    prev = h.SCRATCH
    try:
        with patch("sys.argv", [str(cli.__file__), *map(str, args)]):
            cli.main()
    except ValueError as exc:
        if error is None or error not in str(exc):
            raise
    else:
        if error:
            raise AssertionError(f"Expected {error}")
    assert h.SCRATCH != prev and (h.SCRATCH/"verified.json").exists() == (not error)
    return h.SCRATCH


if __name__ == "__main__":
    root = h.prepare_run()
    print("Runner workspace", root, flush=True)
    parent = invoke("--demo")
    alternative = invoke("--demo", "--method", "dispatch")
    a,b = [json.loads((folder/"verified.json").read_text()) for folder in (parent, alternative)]
    assert all(a[key] == b[key] for key in ("input_sha256","results","packet_serial"))
    assert len(a["results"]) == 17 and len(a["packet_serial"]) == 2
    assert [x["guarded_feedback"]["dense_fallback_mask"] for x in a["results"][:2]] == [15,9]
    elf = parent/"burst_16/guest.elf"
    wrong = invoke("--demo", "--method", "dispatch", "--elf", elf, error="Unverified dispatch build")
    assert not (wrong/"boots").exists()
    paths = []
    for i, job in enumerate(cli.load_jobs([], True)):
        path = root/f"input_{i:02}.n571"
        if i == 16:
            job = job[:-1]+bytes([job[-1]^1])
        with path.open("xb") as stream:
            stream.write(job)
        paths.append(path)
    failed = invoke("--elf", elf, *paths, error="v16_16: guest refusal")
    assert len(list((failed/"boots").glob("*.serial.txt"))) == 2
    assert sha((failed/"boots/v16_0.serial.txt").read_bytes()) == a["packet_serial"]["v16_0.holo.bin"][1]
    assert b"wlow_commitment_mismatch" in (failed/"boots/v16_16.serial.txt").read_bytes()
    record = dict(jobs=17, methods=[a["method"], b["method"]], inputs=a["input_sha256"],
                  packet_serial=a["packet_serial"], images=[a["elf_sha256"],b["elf_sha256"]],
                  mismatch_before_boot=True, refused_job=17, partial_results_published=False,
                  sources={p.name:sha(p.read_bytes()) for p in [Path(__file__), Path(cli.__file__),
                                                               cli.HERE/"frontier.json"]})
    with (root/"runner.json").open("x") as f:
        json.dump(record, f, indent=2, sort_keys=True)
        f.write("\n")
    print("PASS matching results and both refusals")
