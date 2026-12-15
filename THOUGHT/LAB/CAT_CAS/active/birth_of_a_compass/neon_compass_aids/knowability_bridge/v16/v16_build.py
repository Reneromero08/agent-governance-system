"""Link V16 in managed Scratch. All source substitutions require one exact match.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: combine the packed solver, verified rollback, OP56 index and verified leaf modules
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full result verification and finite regression tests
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, eight live bus words and 88 reserved words
TAPE-NATIVE LOOP: run the selected solver, verify the answer, and check restoration before proceeding
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/v16_build.py --profile standard
HARDWARE DEPENDENCY: Linux x86-64, GCC i386, libLLVM 21.1 for native tests, QEMU/KVM for guest tests
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import adaptive_routes
import check_live_fixed as fixed
import check_live_wide as wide
import flip_build
import moment_guest as guest
import release_ref
import verify_chain
from moment_guest import build, digest, h, live, policy, read, require, HERE
from seal_build import replace

PROFILES = ("standard", "wide")
MODULES = {60: "R601", 61: "F611_FIXED_MODEL", 62: "R621", 64: "S641_WIDE_K2"}
SHA_SERVICE = """
void v16_compress(uint32_t state[8], const uint8_t block[64]) {
    sha256_compress(state, block);
}
"""
CHAIN_SERVICES = """
#include "holo_v11_abi.h"
void v16_compress(uint32_t state[8], const uint8_t block[64]);
#define sha256_compress v16_compress
"""


def codes(profile):
    require(profile in PROFILES, "Unknown V16 profile")
    return tuple(k for k in MODULES if k != 64 or profile == "wide")


def chains():
    record = read("occupied_preflight")
    require(record["selection"] == "rank250", "Unexpected routing policy")
    source = adaptive_routes.guest(250)
    require(digest(source.encode()) == record["source"], "Changed OP62 implementation")
    for code, text in [(60, verify_chain.source()), (62, source)]:
        text = replace(text, '#include "serial_guest.c"', CHAIN_SERVICES)
        if code == 62:
            # The adaptive router uses r62_route and shares only the arithmetic.
            header = (HERE / "reversible.h").read_text()
            header = header[:header.index("static R60Route r60_route(")] + header[header.index("static uint32_t r60_load("):]
            text = replace(text, '#include "reversible.h"', header)
        yield code, replace(text, "void v11_register_external_modules(", f"void v16_register_{code}(")


def legacy(profile):
    plan = read(guest.PLAN)
    text = live.tune.source(*plan["plans"][guest.LAYOUT])
    require(digest(text.encode()) == plan["layouts"][guest.LAYOUT]["source"], "Packed solver drift")
    if profile == "wide":
        # Each leaf completes before the next call. The wide solver is standalone.
        bank = wide.w.source("wide_arena.h") + wide.w.SHARED
        text = replace(text, "static V16Phases v16_store;", bank +
                       "WideMemory *const wide_store=&shared.solver;\n")
    # The solver and the result serializer have unrelated local begin functions.
    text = "#define v16_begin v16_solver_begin\n" + text + "\n#undef v16_begin\n"
    serial = replace((HERE / "serial_guest.c").read_text(), '#include "v11_legacy_ops.c"', text)
    seal = replace((HERE / "seal_guest.c").read_text(), '#include "serial_guest.c"', serial)
    queue = replace(fixed.guest("both"), '#include "seal_guest.c"', seal)
    return replace(queue, "void v11_register_external_modules(", "void v16_register_61(") + SHA_SERVICE


def registry(profile, rollback):
    require(rollback in ("snapshot", "hybrid"), "Unknown rollback policy")
    text = policy.registry(rollback)
    text = replace(text, "hdr.version != 1U || hdr.flags > 1U",
                   "hdr.version != 1U || (hdr.opcode == 61U && hdr.flags != 1U) || hdr.flags > 1U")
    calls = "".join(f"    v16_register_{op}();\n" for op in codes(profile))
    decl = "".join(f"void v16_register_{op}(void);\n" for op in codes(profile))
    text = decl + replace(text, "    v11_register_external_modules();", calls)
    if profile == "wide":
        plan = read("wide_guest_plan")
        core = wide.w.core(plan["mode"])
        require(digest(core.encode()) == plan["registry"], "Wide registry drift")
        # Reuse the reviewed packet checks and solver, retaining the selected dispatcher.
        marker = "    const HoloModuleDesc *leaf = v11_find_module(hdr.opcode);"
        guard = core[core.index("    if (hdr.opcode==64U"):core.index(marker)]
        text = replace(text, marker, guard + marker)
        begin = text.index("__attribute__((weak)) int v11_external_route_ok(")
        text = text[:begin] + text[text.index("static void v11_init_all_modules(", begin):]
        solver = wide.w.body(cache=plan["mode"])
        text += "\n" + replace(solver, "void v11_register_external_modules(", "void v16_register_64(")
    return text


def sources(profile, rollback):
    build.units()
    require(read("flip_preflight")["selected"] == "wide_blocks", "Unexpected OP56 selection")
    return {"v11_core_registry": registry(profile, rollback), "legacy": legacy(profile),
            "plugin_wall4_gf2_probsat": flip_build.plugin("wide_blocks"),
            **{f"op{k}": text for k, text in chains()}}


def new_folder(p, name):
    return Path(tempfile.mkdtemp(dir=p, prefix=name + "_"))


def generate(p, run, base, profile, rollback="snapshot"):
    out = new_folder(p, profile)
    print("Building", out.name, flush=True)
    units = sources(profile, rollback)
    for key, text in units.items():
        build.compile_unit(text, out / (key + ".o"))
    # A relocatable object keeps the checked reference link order unchanged.
    legacy_obj = out / "v11_legacy_ops.o"
    subprocess.run(["ld", "-m", "elf_i386", "-r", "-o", legacy_obj,
                    *(out / (name + ".o") for name in ("legacy", "op60", "op62"))], check=True)
    paths = {}
    for group in ("native", *guest.ALTERED):
        override = out
        if group in guest.ALTERED:
            override = out / group
            override.mkdir()
            for f in (run / group).glob("*.o"):
                os.link(f, override / f.name)
            os.link(legacy_obj, override / legacy_obj.name)
            op56 = "plugin_wall4_gf2_probsat.o"
            if not (override / op56).exists():
                os.link(out / op56, override / op56)
        paths[group] = live.link(run, base["source_sha256"], out / "v11_core_registry.o",
                                out / (group + ".elf"), overrides=override)
    info = {}
    for group, elf in paths.items():
        sizes = wide.measure(elf) if profile == "wide" else wide.live.bounds(elf)
        meta = guest.image_info(elf)
        recovery = {"g_v11_stage_snapshot": 16384} if rollback == "snapshot" else {"mr_before": 96}
        if profile == "standard":
            recovery["v16_store"] = read(guest.PLAN)["layouts"][guest.LAYOUT]["symbols"]["v16_store"]
        require(meta["symbols"] == recovery, "Unexpected rollback memory")
        limit = (80 + 12 * wide.w.M) if profile == "wide" else (64 + 4908 + 1084 * 16384)
        require(sizes["to_tape"] >= limit + 1048576, "Insufficient packet space")
        info[group] = dict(meta, **{k: sizes[k] for k in ("load_end", "to_tape")})
    report = dict(profile=profile, rollback=rollback, modules=codes(profile),
                  inputs={k: digest(v.encode()) for k, v in units.items()}, images=info,
                  builder=digest(Path(__file__).read_bytes()), reference=release_ref.ref.REFERENCE)
    guest.save(out / "build.json", report)
    print("PASS", profile, info["native"], flush=True)
    return out, paths, report


def open_build(p, folder):
    out = p / folder
    require(out.parent == p and out.resolve(strict=True) == out and out.is_dir(), "Build location")
    data = json.loads((out / "build.json").read_bytes())
    require(data["builder"] == digest(Path(__file__).read_bytes()) and
            data["inputs"] == {k: digest(s.encode()) for k, s in sources(data["profile"], data["rollback"]).items()} and
            data["reference"] == release_ref.ref.REFERENCE and
            data["modules"] == list(codes(data["profile"])), "Build provenance")
    paths = {name: out / (name + ".elf") for name in ("native", *guest.ALTERED)}
    for name, elf in paths.items():
        require(elf.resolve(strict=True) == elf and
                digest(elf.read_bytes()) == data["images"][name]["sha256"], "Changed ELF " + name)
    return out, paths, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--rollback", choices=("snapshot", "hybrid"), default="snapshot",
                        help="Use snapshot for general recovery. Hybrid is an opt-in comparison.")
    args = parser.parse_args()
    generate(*release_ref.load(), args.profile, args.rollback)
