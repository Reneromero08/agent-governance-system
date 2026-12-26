"""Pinned Compass call conventions. Graph reads use the indexed revision, never a driver's imports."""
import ast

from _tools.adapter_links import BRIDGE, COMPASS
from _tools.indexed_inputs import verified
from _tools.lab_inventory import functions


RECORDS = "_lib/runtime/guest_records.py"
NEO = COMPASS + "neon_compass_aids/neo_catalytic_bridge/"
EXAMPLES = {
    BRIDGE + "compass_wall3_slm2_sub140_million_input.py": (
        "c7752b33d0671b19bda20762e2e1e698d99d68de392f75ce9d80341f39eb336b",
        {"_catalytic_tape_init": (RECORDS, "chained_tape (SHA chain, little-endian words)"),
         "_tape_sha": (RECORDS, "tape_digest (uint32 wrapping)")}),
    BRIDGE + "compass_qemu_wave31_vm.py": (
        "783fb53d5a7b865937e5364921500d5c1f8eecc4da5eccfa80043e844e4145ea",
        {"_parse_kv_line": (RECORDS, "telemetry (explicit label and complete field set)")}),
    NEO + "run_wave56a_4k_28layer_selfcat_h2o_cone.py": (
        "15d89253efdcce6cf36e926e741314a54f090feab482624bc41f6ae854a8877d",
        {"_audit_binary": (RECORDS, "audit_listing (56a-58c, review instruction and symbol patterns)")}),
    NEO + "run_wave54b_live_qwen_belief_revision.py": (
        "64f4fabab83a9788bd33909bfe4a99abdaa06e5e96b3bb8ba369b50062d2cf19",
        {"_audit_binary": (RECORDS, "audit_listing (54b-55b, mnemonic column)")}),
    NEO + "compass_wave53c_v27_redteam_and_fair_qwen_gpu.py": (
        "e8504d2bc52ea48180fa836c3580c2bd24af58c71f2eef8bf4af6df2fbf285bb",
        {"_audit_binary": (RECORDS, "audit_listing (53c, require tool outputs first)")}),
}


def routes(head, files):
    pins = {p: pin for p, (pin, _) in EXAMPLES.items()}
    result = {}
    for path, raw in verified(head, files, pins, pins=pins).items():
        expected = EXAMPLES[path][1]
        found = set()
        for row in functions(path, ast.parse(raw, filename=path), pins, numeric=False):
            name, key = row["name"], row["signature"]
            if name not in expected:
                continue
            if name in found or key in result:
                raise ValueError("Ambiguous Compass profile: " + path)
            found.add(name)
            result[key] = (*expected[name], path)
        if found != expected.keys():
            raise ValueError("Missing Compass profile: " + path)
    return result


def merged(head, files, existing):
    extra = routes(head, files)
    if extra.keys() & existing.keys():
        raise ValueError("Duplicate profile across adapter registries")
    return existing | extra
