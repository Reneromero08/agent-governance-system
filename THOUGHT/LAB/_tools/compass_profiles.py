"""Pinned Compass call conventions. Graph reads use the indexed revision, never a driver's imports."""
from _tools.adapter_links import BRIDGE, COMPASS, signatures


RECORDS = "_lib/runtime/guest_records.py"
FIGURES = "_lib/figures.py"
PANELS = "_lib/compass_figures.py"
INSTRUMENTS = COMPASS + "automorphic_instruments/"
NEO = COMPASS + "neon_compass_aids/neo_catalytic_bridge/"
EXAMPLES = {
    INSTRUMENTS + "anonymous_angles/plot.py": (
        "3673b7d275d04ede8db0ec8331e23c19882d13def78aaa6fa7cfb0d9f273b11f",
        {"txt": (PANELS, "AngleFigure.txt (color then bold)"),
         "rect_": (FIGURES, "Figure.rect"), "axis": (PANELS, "AngleFigure.axis"),
         "line": (PANELS, "AngleFigure.line"), "dot": (PANELS, "AngleFigure.dot")}),
    INSTRUMENTS + "anonymous_modes/plot.py": (
        "60c96b5b9d64b6eee64432fdcfe97dbec7bff28ba9ec4cdaaf25645030967bf4",
        {"txt": (FIGURES, "Figure.txt (color then bold)"),
         "dot": (FIGURES, "Figure.dot"), "font": (FIGURES, "font")}),
    INSTRUMENTS + "one_digit/plot290.py": (
        "72d8388e58c2b939513f54e83bf1e74c4695661455297e36cf092104ebc641a1",
        {"txt": (PANELS, "InstrumentFigure.txt (bold then color)"),
         "line": (PANELS, "InstrumentFigure.line")}),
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
    return signatures(head, files, examples=EXAMPLES)


def merged(head, files, existing):
    extra = routes(head, files)
    if extra.keys() & existing.keys():
        raise ValueError("Duplicate profile across adapter registries")
    return existing | extra
