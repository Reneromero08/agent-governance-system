"""Rebuild V15.1 r2 and compare it with V16, including an equally batched baseline.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: verify equivalence of common scientific outputs and charge full verification
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: 4096 occupied words with 4000 work words inside the router
TAPE-NATIVE LOOP: run, restore, verify the trace and compare every shared field
REPRO: python -B -W error v16/compare_revision.py with managed TMPDIR
HARDWARE DEPENDENCY: none beyond QEMU/KVM
"""

import itertools
import json
from pathlib import Path
import statistics
import subprocess
import time
from types import ModuleType

import serial_search as uart
from stage_search import CONTROL, HERE, bs, h, link, sha

AUDIT = HERE.parent / "audit_v15_1"
HISTORY = AUDIT / "hardening_receipt.json"
ANCESTOR = "76bcb86a5619430535465f79c32deffe962aff52795e6aa1a37fbf80b72c5c84"
PLUGIN = "plugin_factored_neural_patch.c"


def historical(path, spans, expected):
    """Recover exact pre-addition input in memory. Fail closed on either hash or marker drift."""
    source = path.read_bytes().decode()
    for start, end in spans:
        if source.count(start) != 1 or source.count(end) != 1:
            raise ValueError(f"Revision markers changed in {path.name}")
        i = source.index(start)
        source = source[:i] + source[source.index(end, i):]
    if sha(source.encode()) != expected:
        raise ValueError(f"Wrong revision of {path.name}")
    return source


def ancestor(run, base):
    record = HISTORY.read_bytes()
    if sha(record) != ANCESTOR:
        raise ValueError("Revision 2 receipt differs")
    old = json.loads(record)
    if base["elf_sha256"] != CONTROL["build"]:
        raise ValueError("Guarded image differs")
    for name, digest in old["full_source_sha256"].items():
        path = h.V10_C_SRC if name == h.V10_C_SRC.name else h.V11_DIR/name
        if name != PLUGIN and sha(path.read_bytes()) != digest:
            raise ValueError(f"Historical source differs at {name}")
    runner = Path(h.__file__)
    code = historical(runner, [('    # Independently advance only',
                                 '    draft = struct.unpack_from("<4I", payload, len(payload)-224)')],
                      old["runner_sha256"])
    host = ModuleType("r2_runner")
    host.__file__ = str(runner)
    exec(compile(code, str(runner), "exec"), host.__dict__)

    src = historical(h.V11_DIR/PLUGIN, [
        ("/* Guarded inference", "/* One bad equation"),
        ("    P57Guard guard;", "    uint32_t svec[16]"),
        ("    p57_emit_guard(&guard);", r'    v11_serial_puts(",\"factored_causal')
    ], old["full_source_sha256"][PLUGIN])
    dest = run/"r2"
    dest.mkdir()
    # Restore the translation unit name emitted by file-based GCC builds.
    asm = subprocess.check_output(["gcc", *h.CFLAGS_V151, "-I", h.V11_DIR, "-x", "c", "-S",
                                   "-", "-o", "-"], input=src, text=True)
    if asm.count('\t.file\t"<stdin>"') != 1:
        raise ValueError("GCC source label changed")
    asm = asm.replace('\t.file\t"<stdin>"', f'\t.file\t"{PLUGIN}"')
    obj = dest/Path(PLUGIN).with_suffix(".o")
    subprocess.run(["gcc", "-m32", "-x", "assembler", "-c", "-", "-o", obj],
                   input=asm, text=True, check=True)
    elf = link(run, base["source_sha256"], run/"v11_core_registry.o", dest/"guest.elf", overrides=dest)
    if sha(elf.read_bytes()) != old["build"]:
        raise ValueError("Reconstructed ELF differs from revision 2")
    return host, elf


def measure(folder, host, elf, seed, jobs, width):
    host.SCRATCH = folder
    tag = f"comparison_{seed}"
    start = time.perf_counter_ns()
    if width == 1:
        results = [host.run_kvm_checked(elf, 57, job, seed, f"{tag}_{i}")["data"]
                   for i, job in enumerate(jobs)]
    elif width == len(jobs):
        body = bs.pipeline([(57, job) for job in jobs])
        r = host.run_kvm_checked(elf, 18, body, seed, tag)
        if r["data"]["stage_bus_snapshots"] != [[0]*8]*width:
            raise ValueError("Batch changed bus")
        results = r["stages"]
    else:
        raise ValueError("Bad comparison width")
    elapsed = time.perf_counter_ns()-start
    if len(results) != len(jobs):
        raise ValueError("Missing results")
    common = [{k:v for k,v in result.items() if k not in bs.ENVELOPE and k != "guarded_feedback"}
              for result in results]
    if host is h:
        for result, payload in zip(results, jobs, strict=True):
            raw, ref, proposals, mask = bs.gf.oracle(payload)
            assert result["guarded_feedback"]["dense_fallback_mask"] == mask
            assert result["guarded_feedback"]["selected_step_sha256"] == list(map(bs.gf.report_hash, ref))
            assert result["guarded_feedback"]["factored_step_sha256"] == list(map(bs.gf.report_hash, proposals))
            assert result["first_step_flip"]["feedback"]["step_sha256"][0] == list(map(bs.gf.report_hash, raw))
    packets = sorted((folder/"boots").glob(tag+"*.holo.bin"))
    outputs = sorted((folder/"boots").glob(tag+"*.serial.txt"))
    assert len(packets) == len(outputs) == len(jobs)//width
    return dict(wall_ns=elapsed, boots=len(packets),
                input_bytes=sum(p.stat().st_size for p in packets),
                serial_bytes=sum(p.stat().st_size for p in outputs),
                packet_sha256=[sha(p.read_bytes()) for p in packets],
                serial_sha256=[sha(p.read_bytes()) for p in outputs],
                shared_fields_sha256=sha(json.dumps(common, sort_keys=True, separators=(",", ":")).encode()))


def trial(run, variants, number, order):
    seed = 0x16C60000+number
    jobs = bs.fixtures(seed, True)
    rows = {name:measure(run/name, host, elf, seed, jobs, width)
            for name in order for host, elf, width in [variants[name]]}
    if len({x["shared_fields_sha256"] for x in rows.values()}) != 1:
        raise ValueError("Shared outputs differ")
    if len({tuple(x["packet_sha256"]) for x in rows.values() if x["boots"] == 1}) != 1:
        raise ValueError("Batched input differs")
    if rows["guarded"]["serial_sha256"] != rows["v16"]["serial_sha256"]:
        raise ValueError("Guarded receipt changed")
    ratios = {k:v["wall_ns"]/rows["v16"]["wall_ns"] for k,v in rows.items() if k != "v16"}
    print("paired", number, ratios, flush=True)
    return dict(order=order, seed=seed, workload_sha256=sha(b"".join(jobs)), rows=rows, ratios=ratios)


def sizes(elf):
    text, data, bss = subprocess.check_output(["size", elf], text=True).splitlines()[1].split()[:3]
    return dict(sha256=sha(elf.read_bytes()), text=int(text), data=int(data), bss=int(bss))


def main():
    run = h.prepare_run()
    print("Revision comparison workspace", run, flush=True)
    base = h.compile_vm_v151(run)
    old, r2 = ancestor(run, base)
    selected = json.loads((HERE/"serial_verification.json").read_text())
    v16 = uart.build(run, base, selected["burst"])
    if sha(v16.read_bytes()) != selected["images"]["native"] or selected["width"] != 16:
        raise ValueError("V16 candidate differs")
    variants = dict(r2_single=(old, r2, 1), r2_batch=(old, r2, 16),
                    guarded=(h, base["elf_path"], 16), v16=(h, v16, 16))
    images = {name:sizes(elf) for name, (_, elf, _) in variants.items()}
    print("Verified images", images, flush=True)
    held = []
    for i, order in enumerate(itertools.permutations(("r2_batch", "guarded", "v16"))):
        order = order+("r2_single",) if i%2 else ("r2_single",)+order
        held.append(trial(run, variants, i, order))
    gains = {name:statistics.median(x["ratios"][name] for x in held) for name in held[0]["ratios"]}
    report = dict(images=images, trials=held, median_paired_speedup=gains, jobs=16, cpu=0,
                  metric="wall ns for packet preparation, KVM, serial collection and host verification",
                  boots=sum(v["boots"] for row in held for v in row["rows"].values()),
                  sources={p.name:sha(p.read_bytes()) for p in [Path(__file__), HISTORY,
                           HERE/"serial_verification.json", Path(bs.__file__), Path(bs.gf.__file__),
                           AUDIT/"guarded_regression_receipt.json"]})
    with (run/"revision_comparison.json").open("x") as f:
        json.dump(report, f, sort_keys=True, indent=2)
        f.write("\n")
    print("PASS", report["boots"], gains, flush=True)


if __name__ == "__main__":
    main()
