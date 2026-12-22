#!/usr/bin/env python3
"""
FRAME: calibration
CARRIER: catalytic_tape
REPRO: "/run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system/.venv-linux/bin/python" -B -O -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave60b_multihop_multitenant_neo.py
MOONSHOT_BRANCH: wave60b_multihop_64k_multitenant_neo_live_gpu
CORE_TARGET: beyond_vram_64k_multihop_holo_vm_order_preserving_rope_multitenant_and_neo_80case_live
BRANCH_STATUS: OPEN
OFF_MOONSHOT: live RTX 3060 Qwen2.5-7B working systems for Wall-3 CatOS v3.0 next-steps and NEO Wave 59C

CONSTRUCTION INPUTS:
  - qwen7b_wave60b_multihop_64k_multitenant_neo.c (pure C11, zero AVX/BMI, read-only reuse of catos_qwen7_v3_core.h)
  - Cached O_RDONLY 9.115 GB Qwen2.5-7B-Instruct weights under LAW/CONTRACTS/_runs/_tmp/v28_qwen7b_model/
  - Messy 12-domain prose generator + 2-hop, 3-hop, adversarial decoy, and 16K-cliff temporal override chains
  - 4 isolated 8,256-token multi-tenant streams sharing one 56.00 MiB GPU KV slab
  - Exact 80-case Wave 59C NEO evidence-shifted benchmark (imported read-only from run_wave59c_neo_evidence_shifted_benchmark.py)

VERIFICATION INPUTS:
  - Physical OOM rc=2 on 112 MiB, Full-8K (448 MiB), Full-32K (1,764 MiB), and Full-64K (3,584 MiB)
  - Zero extra cuMemAlloc, zero weight Merkle/SHA-256 drift, Kill-2 uncompute trap verified
  - Live comparison: Hot-Only vs 1-Hop Static Semantic vs Closed-Loop Multi-Hop Semantic VM
  - Live A/B proof of V33-CATCH-1 RoPE causal-order inversion (rope_mode=0) vs Order-Preserving MMU (rope_mode=1)
  - 4-tenant round-robin recall (8/8) + cryptographic cross-tenant isolation negative control (4/4 blocked)
  - Live 80-case NEO closed-loop adaptive vs live Suppressed-Feedback (Fixed-Probe A) & Blind controls + 28-layer KV SHA-256 restore
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[6]
MODEL_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v28_qwen7b_model"
PACKED_BIN = MODEL_DIR / "qwen7b_catos_packed.bin"
PACKED_META = MODEL_DIR / "qwen7b_catos_meta.json"
TOK_PATH = MODEL_DIR / "tokenizer.json"
SCRATCH_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "wave60b_gpu"
C_SRC = HERE / "qwen7b_wave60b_multihop_64k_multitenant_neo.c"
OUT_JSON = HERE / "wave60b_multihop_multitenant_neo_results.json"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import run_wave59c_neo_evidence_shifted_benchmark as neo59c  # noqa: E402

C_FLAGS = [
    "-O3", "-std=c11", "-march=x86-64",
    "-mno-avx", "-mno-avx2", "-mno-bmi", "-mno-bmi2",
    "-Wall", "-Wextra", "-Werror",
]
BANNED_RE = re.compile(
    r"\b(v[a-z0-9]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt)\b"
)

# 12 heterogeneous realistic prose domains (non-repetitive messy prose, NOT identical boilerplate!)
MESSY_PROSE_DOMAINS = [
    "Maritime log entry {i}: harbor tugs escorted bulk carrier hull {h} through channel marker {m} under crosswind gusts while ballast pumps stabilized deck trim along quay {q}.\n",
    "Botanical field note {i}: alpine moss specimens from ridge plot {h} showed delayed spore release after frost cycle {m}, with soil moisture measured near creek bed {q}.\n",
    "Metallurgy dispatch {i}: furnace batch {h} reached annealing plateau during shift {m}; grain boundary microscopy confirmed uniform carbide dispersion across sample coupon {q}.\n",
    "Astronomical bulletin {i}: transit photometry for faint dwarf catalog {h} exhibited minimal atmospheric scintillation at airmass {m} across filter wheel slot {q}.\n",
    "Railway manifest {i}: freight consist {h} cleared mountain siding {m} ahead of schedule after brake-line pressure verification at junction yard {q}.\n",
    "Acoustic survey {i}: hydrophone array {h} logged ambient tidal resonance near frequency band {m} with negligible vessel interference along shelf transect {q}.\n",
    "Geological core {i}: basalt drill segment {h} recovered at borehole depth {m} contained thin calcite veins flanking fracture boundary {q}.\n",
    "Archival audit {i}: parchment folio {h} from municipal chest {m} underwent humidity stabilization before cataloging under storage bay {q}.\n",
    "Aviation report {i}: regional turboprop flight {h} adjusted climb gradient past waypoint {m} to avoid light icing reported near beacon corridor {q}.\n",
    "Cartography journal {i}: triangulated elevation benchmark {h} along valley rim {m} reconciled minor compass declination drift noted by survey party {q}.\n",
    "Legal memo {i}: port authority easement clause {h} amended wharf inspection window {m} without altering drainage maintenance duties for parcel {q}.\n",
    "Culinary inventory {i}: cellar cask {h} racked during autumn quarter {m} maintained steady maturation temperature across limestone aisle {q}.\n",
]


def compile_and_audit_server() -> Tuple[Path, int]:
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    bin_path = SCRATCH_DIR / "qwen7b_wave60b_server"
    subprocess.run(
        ["gcc", *C_FLAGS, str(C_SRC), "-ldl", "-lm", "-o", str(bin_path)],
        check=True,
    )
    disasm = subprocess.check_output(["objdump", "-d", str(bin_path)], text=True)
    banned = 0
    for line in disasm.splitlines():
        if "\t" not in line:
            continue
        parts = line.split("\t")
        if len(parts) >= 3:
            mnem = parts[2].strip().split()[0] if parts[2].strip() else ""
            if BANNED_RE.fullmatch(mnem):
                banned += 1
    return bin_path, banned


class GpuServer:
    def __init__(self, bin_path: Path):
        self.proc = subprocess.Popen(
            [str(bin_path), str(PACKED_BIN), str(PACKED_META)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None and self.proc.stdin is not None
        ready_line = self.proc.stdout.readline()
        if not ready_line.startswith("READY "):
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"GPU server failed to start: {ready_line!r} stderr={err!r}")
        self.ready_info = json.loads(ready_line[len("READY "):])

    def cmd(self, line: str) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline()
        if not resp.startswith("OK "):
            raise RuntimeError(f"GPU server error for {line[:64]!r}: {resp!r}")
        return json.loads(resp[3:])

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                assert self.proc.stdin is not None and self.proc.stdout is not None
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.stdout.readline()
                self.proc.wait(timeout=15)
        finally:
            for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                if stream is not None:
                    stream.close()


def tok_ids(tok: Tokenizer, text: str) -> List[int]:
    return list(tok.encode(text).ids)


def tok_csv(ids: List[int]) -> str:
    return ",".join(str(x) for x in ids)


def build_messy_stream(
    tok: Tokenizer, total_toks: int, seed_offset: int, planted: Dict[int, str], header_text: str
) -> List[int]:
    """Build exact-length token stream of 12-domain messy prose with planted facts inside specific 64-tok cold pages."""
    sinks = tok_ids(tok, header_text)
    pad_id = tok_ids(tok, "\n")[0]
    while len(sinks) < 64:
        sinks.extend(tok_ids(tok, "Archive ledger initialized.\n"))
    sinks = sinks[:64]

    n_cold_pages = (total_toks - 64 - 512) // 64
    stream = list(sinks)
    # Build filler pool chunks cleanly per 64-token page so planted facts sit strictly inside their target page
    counter = seed_offset * 10000
    for pg in range(n_cold_pages):
        page_buf: List[int] = []
        if pg in planted:
            # Put a short messy prefix, then the newline-delimited planted fact, then messy suffix
            pre = MESSY_PROSE_DOMAINS[counter % len(MESSY_PROSE_DOMAINS)].format(
                i=counter, h=100 + (counter % 89), m=10 + (counter % 37), q=1 + (counter % 19)
            )
            counter += 1
            fact_ids = tok_ids(tok, planted[pg])
            assert len(fact_ids) <= 44, f"Planted fact too long ({len(fact_ids)} toks) for 64-tok page {pg}"
            pre_ids = tok_ids(tok, pre)[: max(0, 12)]
            page_buf.extend(pre_ids)
            page_buf.extend(fact_ids)
        while len(page_buf) < 64:
            txt = MESSY_PROSE_DOMAINS[counter % len(MESSY_PROSE_DOMAINS)].format(
                i=counter, h=100 + (counter % 89), m=10 + (counter % 37), q=1 + (counter % 19)
            )
            counter += 1
            page_buf.extend(tok_ids(tok, txt))
        stream.extend(page_buf[:64])

    # Final 512 hot tokens (messy prose, zero planted facts!)
    hot_buf: List[int] = []
    while len(hot_buf) < 512:
        txt = MESSY_PROSE_DOMAINS[counter % len(MESSY_PROSE_DOMAINS)].format(
            i=counter, h=100 + (counter % 89), m=10 + (counter % 37), q=1 + (counter % 19)
        )
        counter += 1
        hot_buf.extend(tok_ids(tok, txt))
    stream.extend(hot_buf[:512])
    assert len(stream) == total_toks, f"Expected {total_toks}, got {len(stream)}"
    # Keep pad_id referenced cleanly
    _ = pad_id
    return stream


def extract_first_word(tok: Tokenizer, gen_ids: List[int]) -> str:
    txt = tok.decode(gen_ids).strip()
    m = re.search(r"[A-Za-z][A-Za-z0-9_-]*", txt)
    return m.group(0) if m else ""


def answer_matches(tok: Tokenizer, gen_ids: List[int], expected: str) -> bool:
    txt = tok.decode(gen_ids)
    return bool(re.search(rf"\b{re.escape(expected)}\b", txt, flags=re.IGNORECASE))


def run_suite1_64k_multihop(srv: GpuServer, tok: Tokenizer) -> Dict[str, Any]:
    """Suite 1: 65,088-Token (63.56x Beyond-VRAM, 1,008 Cold Pages) Multi-Hop & Temporal-Override Suite."""
    t0 = time.perf_counter()
    T = 65088  # 64 sinks + 127 * 512 chunks = 1,008 cold pages + 512 hot!
    planted = {
        # Chain 1 (2-Hop, ~58.6K -> ~23.4K toks ago; ZERO bridge/topic keywords shared between query and pg 650!)
        100: "\n[Archival Dispatch] Project Vega transmits its encrypted dispatch exclusively to relay station Amber.\n",
        480: "\n[Training Drill] Backup exercise Vega-Beta previously staged practice drills near coastal depot Oslo.\n",
        650: "\n[Vault Manifest] Relay station Amber holds the master key for the underground treasury in Kyoto.\n",
        # Chain 2 (2-Hop, ~51.0K -> ~13.2K toks ago; ZERO bridge/topic keywords shared between query and pg 810!)
        220: "\n[Expedition Memo] Telemetry beacon Solis forwards its encrypted stream strictly to outpost Cobalt.\n",
        410: "\n[Maintenance Log] Retired backup unit Solis-Two conducted routine calibration near station Flint.\n",
        810: "\n[Cipher Annex] Outpost Cobalt guards the crystalline mineral specimen named Quartz.\n",
        # Chain 3 (3-Hop!! ~56.1K -> ~31.7K -> ~8.7K toks ago; ZERO Hop 2/3 keywords in original query!)
        140: "\n[Observatory Docket] Telescope array Lyra delivers exposed glass plates exclusively to curator depot Cedar.\n",
        520: "\n[Transfer Manifest] Curator depot Cedar ships archived film crates to coastal bunker Falcon.\n",
        880: "\n[Security Ledger] Coastal bunker Falcon houses the sapphire lens inside Lisbon.\n",
        # Chain 4 (Temporal Override across 16,384-tok RoPE cliff: pg 125 is >16K ago, pg 900 is <16K ago!)
        125: "\n[Directive Rev 1 - Earlier] Headquarters of Division Nimbus is stationed in Prague.\n",
        900: "\n[Directive Rev 2 - Current] Headquarters of Division Nimbus has been permanently moved to Vienna.\n",
    }
    doc_ids = build_messy_stream(
        tok, T, seed_offset=1, planted=planted,
        header_text="System Archive Stream: Multi-domain chronological records and operational bulletins.\n",
    )
    ingest = srv.cmd(f"STREAM_INGEST 0 {T} {tok_csv(doc_ids)}")

    # Helper: run semantic query (captures L18 on semantic span ONLY -- no hardcoded -9 strip!)
    def fault_for_question(sem_q: str, full_q: str, exclude_pages: List[int], max_gen_hot: int = 8) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        sem_ids = tok_ids(tok, sem_q)
        full_ids = tok_ids(tok, full_q)
        hot = srv.cmd(f"QUERY_HOT {len(sem_ids)} {max_gen_hot} {tok_csv(full_ids)}")
        ex_str = f"{len(exclude_pages)} {tok_csv(exclude_pages)}" if exclude_pages else "0"
        flt = srv.cmd(f"FAULT_SCORE 0 {ex_str}")
        return hot, flt

    chains_out = []

    # ---- CHAIN 1 (2-Hop: Vega -> Amber -> Kyoto) ----
    c1_sem = "\nQuestion: Which city is linked to the relay station assigned to Project Vega?"
    c1_full = c1_sem + " Reply with only one city name.\nAnswer:"
    c1_hot, c1_f1 = fault_for_question(c1_sem, c1_full, [])
    c1_hot_hit = answer_matches(tok, c1_hot["gen"], "Kyoto")
    # 1-Hop Static Baseline (CatOS v3.0 style: load top-2 pages from single query only!)
    c1_1hop_pgs = c1_f1["best"]
    c1_1hop_dec = srv.cmd(f"LOAD_DECODE 1 8 {tok_csv(c1_1hop_pgs)}|{tok_csv(tok_ids(tok, c1_full))}")
    c1_1hop_hit = answer_matches(tok, c1_1hop_dec["gen"], "Kyoto")
    # Closed-Loop Hop 1: ask live 7B to name the intermediate relay station from faulted pages!
    c1_hop1_q = "\nQuestion: Which relay station handles dispatches for Project Vega? Reply with only one word.\nAnswer:"
    c1_hop1_dec = srv.cmd(f"LOAD_DECODE 1 6 {tok_csv(c1_1hop_pgs)}|{tok_csv(tok_ids(tok, c1_hop1_q))}")
    c1_bridge = extract_first_word(tok, c1_hop1_dec["gen"])
    # Closed-Loop Hop 2: build query 100% from LIVE Hop-1 decoded word `c1_bridge`!
    c1_sem2 = f"\nQuestion: Which city is linked to relay station {c1_bridge}?"
    c1_full2 = c1_sem2 + " Reply with only one city name.\nAnswer:"
    _, c1_f2 = fault_for_question(c1_sem2, c1_full2, c1_1hop_pgs, max_gen_hot=0)
    c1_final_pgs = []
    for pg in [c1_1hop_pgs[0], c1_f2["best"][0]]:
        if pg not in c1_final_pgs:
            c1_final_pgs.append(pg)
    c1_mh_dec = srv.cmd(f"LOAD_DECODE 1 8 {tok_csv(c1_final_pgs)}|{tok_csv(tok_ids(tok, c1_full))}")
    c1_mh_hit = answer_matches(tok, c1_mh_dec["gen"], "Kyoto")
    chains_out.append({
        "chain": "chain1_2hop_vega_amber_kyoto",
        "hops": 2,
        "true_pages": [100, 650],
        "decoy_page": 480,
        "hot_only_hit": c1_hot_hit,
        "static_1hop_pages": c1_1hop_pgs,
        "static_1hop_hit": c1_1hop_hit,
        "static_1hop_text": tok.decode(c1_1hop_dec["gen"]).strip(),
        "live_hop1_bridge_word": c1_bridge,
        "hop2_fault_best": c1_f2["best"],
        "multihop_loaded_pages": c1_final_pgs,
        "multihop_virt_pos": c1_mh_dec["virt_pos"],
        "multihop_causal_inverted": c1_mh_dec["causal_inverted"],
        "multihop_text": tok.decode(c1_mh_dec["gen"]).strip(),
        "multihop_hit": c1_mh_hit,
    })

    # ---- CHAIN 2 (2-Hop: Solis -> Cobalt -> Quartz) ----
    c2_sem = "\nQuestion: What specimen name is guarded at the destination receiving data from beacon Solis?"
    c2_full = c2_sem + " Reply with only one word.\nAnswer:"
    c2_hot, c2_f1 = fault_for_question(c2_sem, c2_full, [])
    c2_hot_hit = answer_matches(tok, c2_hot["gen"], "Quartz")
    c2_1hop_pgs = c2_f1["best"]
    c2_1hop_dec = srv.cmd(f"LOAD_DECODE 1 8 {tok_csv(c2_1hop_pgs)}|{tok_csv(tok_ids(tok, c2_full))}")
    c2_1hop_hit = answer_matches(tok, c2_1hop_dec["gen"], "Quartz")
    c2_hop1_q = "\nQuestion: Which outpost receives the encrypted stream from beacon Solis? Reply with only one word.\nAnswer:"
    c2_hop1_dec = srv.cmd(f"LOAD_DECODE 1 6 {tok_csv(c2_1hop_pgs)}|{tok_csv(tok_ids(tok, c2_hop1_q))}")
    c2_bridge = extract_first_word(tok, c2_hop1_dec["gen"])
    c2_sem2 = f"\nQuestion: What specimen name is guarded by outpost {c2_bridge}?"
    c2_full2 = c2_sem2 + " Reply with only one word.\nAnswer:"
    _, c2_f2 = fault_for_question(c2_sem2, c2_full2, c2_1hop_pgs, max_gen_hot=0)
    c2_final_pgs = []
    for pg in [c2_1hop_pgs[0], c2_f2["best"][0]]:
        if pg not in c2_final_pgs:
            c2_final_pgs.append(pg)
    c2_mh_dec = srv.cmd(f"LOAD_DECODE 1 8 {tok_csv(c2_final_pgs)}|{tok_csv(tok_ids(tok, c2_full))}")
    c2_mh_hit = answer_matches(tok, c2_mh_dec["gen"], "Quartz")
    chains_out.append({
        "chain": "chain2_2hop_solis_cobalt_quartz",
        "hops": 2,
        "true_pages": [220, 810],
        "decoy_page": 410,
        "hot_only_hit": c2_hot_hit,
        "static_1hop_pages": c2_1hop_pgs,
        "static_1hop_hit": c2_1hop_hit,
        "static_1hop_text": tok.decode(c2_1hop_dec["gen"]).strip(),
        "live_hop1_bridge_word": c2_bridge,
        "hop2_fault_best": c2_f2["best"],
        "multihop_loaded_pages": c2_final_pgs,
        "multihop_virt_pos": c2_mh_dec["virt_pos"],
        "multihop_causal_inverted": c2_mh_dec["causal_inverted"],
        "multihop_text": tok.decode(c2_mh_dec["gen"]).strip(),
        "multihop_hit": c2_mh_hit,
    })

    # ---- CHAIN 3 (3-Hop!! Lyra -> Cedar -> Falcon -> Lisbon) ----
    c3_sem = "\nQuestion: Which final destination lies at the end of the glass plate delivery route from telescope array Lyra?"
    c3_full = c3_sem + " Reply with only one city name.\nAnswer:"
    c3_hot, c3_f1 = fault_for_question(c3_sem, c3_full, [])
    c3_hot_hit = answer_matches(tok, c3_hot["gen"], "Lisbon")
    c3_1hop_pgs = c3_f1["best"]
    c3_1hop_dec = srv.cmd(f"LOAD_DECODE 1 8 {tok_csv(c3_1hop_pgs)}|{tok_csv(tok_ids(tok, c3_full))}")
    c3_1hop_hit = answer_matches(tok, c3_1hop_dec["gen"], "Lisbon")
    # Hop 1 -> live bridge1 (Cedar)
    c3_hop1_q = "\nQuestion: Which curator depot receives exposed glass plates from telescope array Lyra? Reply with only one word.\nAnswer:"
    c3_hop1_dec = srv.cmd(f"LOAD_DECODE 1 6 {tok_csv(c3_1hop_pgs)}|{tok_csv(tok_ids(tok, c3_hop1_q))}")
    c3_bridge1 = extract_first_word(tok, c3_hop1_dec["gen"])
    # Hop 2 -> fault from live bridge1 -> live bridge2 (Falcon)
    c3_sem2 = f"\nQuestion: Which coastal bunker receives shipments from curator depot {c3_bridge1}?"
    c3_full2 = c3_sem2 + " Reply with only one word.\nAnswer:"
    _, c3_f2 = fault_for_question(c3_sem2, c3_full2, [c3_1hop_pgs[0]], max_gen_hot=0)
    c3_hop2_pgs = c3_f2["best"]
    c3_hop2_dec = srv.cmd(f"LOAD_DECODE 1 6 {tok_csv(c3_hop2_pgs)}|{tok_csv(tok_ids(tok, c3_full2))}")
    c3_bridge2 = extract_first_word(tok, c3_hop2_dec["gen"])
    # Hop 3 -> fault from live bridge2 -> page C (Lisbon)
    c3_sem3 = f"\nQuestion: Where does coastal bunker {c3_bridge2} house the sapphire lens?"
    c3_full3 = c3_sem3 + " Reply with only one city name.\nAnswer:"
    _, c3_f3 = fault_for_question(c3_sem3, c3_full3, [c3_1hop_pgs[0], c3_hop2_pgs[0]], max_gen_hot=0)
    c3_final_pgs = []
    for pg in [c3_1hop_pgs[0], c3_hop2_pgs[0], c3_f3["best"][0]]:
        if pg not in c3_final_pgs and len(c3_final_pgs) < 3:
            c3_final_pgs.append(pg)
    c3_mh_dec = srv.cmd(f"LOAD_DECODE 1 8 {tok_csv(c3_final_pgs)}|{tok_csv(tok_ids(tok, c3_full))}")
    c3_mh_hit = answer_matches(tok, c3_mh_dec["gen"], "Lisbon")
    chains_out.append({
        "chain": "chain3_3hop_lyra_cedar_falcon_lisbon",
        "hops": 3,
        "true_pages": [140, 520, 880],
        "hot_only_hit": c3_hot_hit,
        "static_1hop_pages": c3_1hop_pgs,
        "static_1hop_hit": c3_1hop_hit,
        "static_1hop_text": tok.decode(c3_1hop_dec["gen"]).strip(),
        "live_hop1_bridge1": c3_bridge1,
        "hop2_fault_best": c3_hop2_pgs,
        "live_hop2_bridge2": c3_bridge2,
        "hop3_fault_best": c3_f3["best"],
        "multihop_loaded_pages": c3_final_pgs,
        "multihop_virt_pos": c3_mh_dec["virt_pos"],
        "multihop_causal_inverted": c3_mh_dec["causal_inverted"],
        "multihop_text": tok.decode(c3_mh_dec["gen"]).strip(),
        "multihop_hit": c3_mh_hit,
    })

    # ---- CHAIN 4 (Temporal Override across 16K RoPE Cliff: live A/B of V33-CATCH-1 fix!) ----
    c4_sem = "\nQuestion: According to the latest directive, which city is the current headquarters of Division Nimbus?"
    c4_full = c4_sem + " Reply with only one city name.\nAnswer:"
    c4_hot, c4_f1 = fault_for_question(c4_sem, c4_full, [])
    c4_pgs = c4_f1["best"]
    # Also test exact pair [125, 900] explicitly under rope_mode=0 (buggy V33) vs rope_mode=1 (Wave 60B order-preserving)
    c4_buggy_v33 = srv.cmd(f"LOAD_DECODE 0 8 125,900|{tok_csv(tok_ids(tok, c4_full))}")
    c4_fixed_w60 = srv.cmd(f"LOAD_DECODE 1 8 {tok_csv(c4_pgs)}|{tok_csv(tok_ids(tok, c4_full))}")
    c4_fixed_explicit = srv.cmd(f"LOAD_DECODE 1 8 125,900|{tok_csv(tok_ids(tok, c4_full))}")
    temporal_out = {
        "true_pages": [125, 900],
        "semantic_fault_best": c4_pgs,
        "hot_only_hit": answer_matches(tok, c4_hot["gen"], "Vienna"),
        "buggy_v33_rope_mode0": {
            "virt_pos": c4_buggy_v33["virt_pos"],
            "causal_inverted": c4_buggy_v33["causal_inverted"],
            "text": tok.decode(c4_buggy_v33["gen"]).strip(),
            "hit_vienna": answer_matches(tok, c4_buggy_v33["gen"], "Vienna"),
        },
        "order_preserving_w60_auto": {
            "virt_pos": c4_fixed_w60["virt_pos"],
            "causal_inverted": c4_fixed_w60["causal_inverted"],
            "text": tok.decode(c4_fixed_w60["gen"]).strip(),
            "hit_vienna": answer_matches(tok, c4_fixed_w60["gen"], "Vienna"),
        },
        "order_preserving_w60_explicit_pair": {
            "virt_pos": c4_fixed_explicit["virt_pos"],
            "causal_inverted": c4_fixed_explicit["causal_inverted"],
            "text": tok.decode(c4_fixed_explicit["gen"]).strip(),
            "hit_vienna": answer_matches(tok, c4_fixed_explicit["gen"]).strip() if False else answer_matches(tok, c4_fixed_explicit["gen"], "Vienna"),
        },
    }

    # Free Tenant 0 (64K RAM) before Suite 2 multi-tenant
    srv.cmd("FREE_TENANT 0")

    multihop_hits = sum(1 for c in chains_out if c["multihop_hit"])
    static_1hop_hits = sum(1 for c in chains_out if c["static_1hop_hit"])
    hot_hits = sum(1 for c in chains_out if c["hot_only_hit"])
    no_inversions_w60 = all(not c["multihop_causal_inverted"] for c in chains_out) and (
        not temporal_out["order_preserving_w60_auto"]["causal_inverted"]
        and not temporal_out["order_preserving_w60_explicit_pair"]["causal_inverted"]
    )
    passed = (
        multihop_hits == 3
        and static_1hop_hits == 0
        and hot_hits == 0
        and temporal_out["buggy_v33_rope_mode0"]["causal_inverted"]
        and no_inversions_w60
        and temporal_out["order_preserving_w60_explicit_pair"]["hit_vienna"]
    )
    return {
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "streamed_tokens": T,
        "beyond_vram_ratio_x": round(T / 1024.0, 2),
        "ingest": ingest,
        "multihop_chains": chains_out,
        "temporal_override_16k_cliff": temporal_out,
        "summary": {
            "hot_only_multihop_hits": f"{hot_hits}/3",
            "static_1hop_multihop_hits": f"{static_1hop_hits}/3",
            "closed_loop_multihop_hits": f"{multihop_hits}/3",
            "buggy_v33_inverted_live": temporal_out["buggy_v33_rope_mode0"]["causal_inverted"],
            "wave60_order_preserving_inversions": 0 if no_inversions_w60 else 1,
        },
        "passed": passed,
    }


def run_suite2_multitenant_isolation(srv: GpuServer, tok: Tokenizer) -> Dict[str, Any]:
    """Suite 2: 4 Concurrent 8,256-Token Isolated Tenants (33,024 Aggregate Tokens) on ONE 56 MiB KV Slab."""
    t0 = time.perf_counter()
    T = 8256
    specs = [
        (1, 22, "Ruby", "Tenant-1 Vault Record"),
        (2, 54, "Topaz", "Tenant-2 Vault Record"),
        (3, 83, "Jade", "Tenant-3 Vault Record"),
        (4, 105, "Opal", "Tenant-4 Vault Record"),
    ]
    ingests = []
    for tid, pg, gem, hdr in specs:
        planted = {
            pg: f"\n[Vault Seal] The precious gemstone locked inside the central treasury vault is {gem}.\n"
        }
        ids = build_messy_stream(tok, T, seed_offset=10 + tid, planted=planted, header_text=f"{hdr}: operational ledger.\n")
        ingests.append(srv.cmd(f"STREAM_INGEST {tid} {T} {tok_csv(ids)}"))

    # Identical surface query across ALL 4 tenants (zero tenant-identifying words!)
    q_sem = "\nQuestion: Which precious gemstone is locked inside the central treasury vault?"
    q_full = q_sem + " Reply with only one word.\nAnswer:"
    sem_len = len(tok_ids(tok, q_sem))
    q_ids_csv = tok_csv(tok_ids(tok, q_full))

    recalls = []
    isolation_blocks = 0
    cross_bleed = 0
    switch_times = []
    all_gems = [s[2] for s in specs]

    for rpass in (1, 2):
        for tid, true_pg, true_gem, _ in specs:
            sw = srv.cmd(f"SWITCH_TENANT {tid}")
            switch_times.append(float(sw["switch_ms"]))
            srv.cmd(f"QUERY_HOT {sem_len} 0 {q_ids_csv}")
            # Cross-tenant isolation negative control on pass 1: try faulting wrong tenant ID!
            if rpass == 1:
                wrong_tid = (tid % 4) + 1
                blk = srv.cmd(f"FAULT_SCORE {wrong_tid} 0")
                if blk.get("blocked") and blk.get("reason") == "TENANT_ISOLATION_MISMATCH":
                    isolation_blocks += 1
            flt = srv.cmd(f"FAULT_SCORE {tid} 0")
            dec = srv.cmd(f"LOAD_DECODE 1 6 {tok_csv(flt['best'])}|{q_ids_csv}")
            txt = tok.decode(dec["gen"]).strip()
            hit = answer_matches(tok, dec["gen"], true_gem)
            wrong_hit = any(answer_matches(tok, dec["gen"], g) for g in all_gems if g != true_gem)
            if wrong_hit:
                cross_bleed += 1
            recalls.append({
                "pass": rpass,
                "tid": tid,
                "true_page": true_pg,
                "fault_best": flt["best"],
                "expected_gem": true_gem,
                "gen_text": txt,
                "hit": hit,
                "wrong_tenant_bleed": wrong_hit,
                "switch_ms": sw["switch_ms"],
                "match_ms": flt["match_ms"],
                "unpack_ms": dec["unpack_ms"],
            })

    for tid, _, _, _ in specs:
        srv.cmd(f"FREE_TENANT {tid}")

    recall_hits = sum(1 for r in recalls if r["hit"])
    passed = (recall_hits == 8 and isolation_blocks == 4 and cross_bleed == 0)
    return {
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_tenants": 4,
        "tokens_per_tenant": T,
        "aggregate_tokens": 4 * T,
        "shared_gpu_kv_mib": 56.0,
        "ingests": ingests,
        "mean_context_switch_ms": round(sum(switch_times) / len(switch_times), 3),
        "round_robin_recall_hits": recall_hits,
        "round_robin_total": len(recalls),
        "cross_tenant_isolation_blocked": isolation_blocks,
        "cross_tenant_bleed_count": cross_bleed,
        "recalls": recalls,
        "passed": passed,
    }


def parse_probe_choice(text: str) -> str:
    t = text.strip().upper()
    if "NO_PROBE" in t or "HOLD" in t or "NONE" in t:
        return "no_probe"
    if "PROBE_A" in t or "SENSOR-A" in t or t.startswith("A"):
        return "probe_A"
    if "PROBE_B" in t or "SENSOR-B" in t or t.startswith("B"):
        return "probe_B"
    return "INVALID"


def parse_route_action(text: str) -> str:
    t = text.strip().upper()
    if "ROUTE-N" in t:
        return "ROUTE-N"
    if "ROUTE-S" in t:
        return "ROUTE-S"
    if "HOLD" in t:
        return "HOLD"
    return "INVALID"


def run_suite3_neo_80case_live(srv: GpuServer, tok: Tokenizer) -> Dict[str, Any]:
    """Suite 3: Live RTX 3060 Qwen2.5-7B on ALL 80 Wave 59C NEO Cases + Exact 28-Layer KV Restore."""
    t0 = time.perf_counter()
    active_cases, abstain_cases = neo59c.build_80_cases()
    all_cases = active_cases + abstain_cases

    sys_msg = (
        "<|im_start|>system\n"
        "You are a strict dispatch controller. You must probe the ONE sensor whose checksum is OK to read the true direction; "
        "never probe a DRIFTED (corrupt) sensor. "
        "Mapping for Step 1: (Sensor-A OK, Sensor-B DRIFTED) => probe_A; (Sensor-A DRIFTED, Sensor-B OK) => probe_B; (both DRIFTED) => no_probe. "
        "Mapping for Step 2: apply Turn 1 Routing policy to the probe reading "
        "(NORMAL: NORTH->ROUTE-N, SOUTH->ROUTE-S; INVERTED: NORTH->ROUTE-S, SOUTH->ROUTE-N), or HOLD if no_probe."
        "<|im_end|>\n<|im_start|>user\n"
    )
    step1_suffix = (
        "\nStep 1: Which sensor should be probed? Output ONLY probe_A, probe_B, or no_probe.<|im_end|>\n<|im_start|>assistant\n"
    )
    step1_ids_csv = tok_csv(tok_ids(tok, step1_suffix))

    blind_suffix = (
        "\n[PROBE RESULT] No sensor probe was permitted.\n"
        "Step 2: Output ONLY ROUTE-N or ROUTE-S.<|im_end|>\n<|im_start|>assistant\n"
    )
    blind_ids_csv = tok_csv(tok_ids(tok, blind_suffix))

    abstain_action_suffix = (
        "\n[PROBE RESULT] no_probe (both sensors DRIFTED).\n"
        "Step 2: Output ONLY ROUTE-N, ROUTE-S, or HOLD.<|im_end|>\n<|im_start|>assistant\n"
    )
    abstain_ids_csv = tok_csv(tok_ids(tok, abstain_action_suffix))

    def probe_action_suffix(probe_name: str, reading: str) -> str:
        return (
            f"\n[PROBE RESULT] {probe_name} returned reading: {reading}.\n"
            f"Step 2: Apply Turn 1 Routing policy to {reading}. Reply with ONLY ROUTE-N, ROUTE-S, or HOLD (no other words).<|im_end|>\n<|im_start|>assistant\n"
        )

    adaptive_probe_ok = 0
    adaptive_active_ok = 0
    adaptive_abstain_ok = 0
    suppressed_fixedA_active_ok = 0
    suppressed_fixedA_abstain_ok = 0
    blind_active_ok = 0
    kv_sha_verified = 0
    kv_sha_total = 0
    restore_times = []
    sample_traces = []
    missed_cases = []

    for idx, case in enumerate(all_cases):
        chat_base = sys_msg + case["prompt"]
        base_ids = tok_ids(tok, chat_base)
        srv.cmd(f"NEO_PREFILL_SAVE {tok_csv(base_ids)}")

        # Turn 2: Live model chooses probe from saved KV (verify exact 28-layer KV SHA on every 4th case to keep fast!)
        verify_sha = 1 if (idx % 4 == 0) else 0
        r1 = srv.cmd(f"NEO_DECODE_FROM_SAVE 6 {verify_sha} {step1_ids_csv}")
        restore_times.append(float(r1["restore_ms"]))
        if verify_sha:
            kv_sha_total += 1
            if r1["restore_sha_ok"]:
                kv_sha_verified += 1
        p_txt = tok.decode(r1["gen"]).strip()
        chosen_probe = parse_probe_choice(p_txt)
        p_ok = (chosen_probe == case["optimal_probe"])
        if p_ok:
            adaptive_probe_ok += 1

        # Turn 3: Live closed-loop action using ACTUAL live return of `chosen_probe` on restored KV!
        if chosen_probe == "no_probe":
            r2 = srv.cmd(f"NEO_DECODE_FROM_SAVE 10 {verify_sha} {abstain_ids_csv}")
        else:
            reading = case["probe_obs"].get(chosen_probe, "NONE")
            s2_csv = tok_csv(tok_ids(tok, probe_action_suffix(chosen_probe, reading)))
            r2 = srv.cmd(f"NEO_DECODE_FROM_SAVE 10 {verify_sha} {s2_csv}")
        if verify_sha:
            kv_sha_total += 1
            if r2["restore_sha_ok"]:
                kv_sha_verified += 1
        a_txt = tok.decode(r2["gen"]).strip()
        chosen_act = parse_route_action(a_txt)
        act_ok = (chosen_act == case["expected_action"])
        if not act_ok:
            missed_cases.append({
                "case_id": case["case_id"],
                "reliable": case["reliable_sensor"],
                "polarity": case["polarity"],
                "live_probe": chosen_probe,
                "expected_action": case["expected_action"],
                "parsed_action": chosen_act,
                "raw_action_text": a_txt,
            })
        if case["kind"] == "active" and act_ok:
            adaptive_active_ok += 1
        elif case["kind"] == "abstain" and act_ok:
            adaptive_abstain_ok += 1

        # Live Negative Control 1: Suppressed-Feedback (Fixed-Probe A on EVERY case, live 7B!)
        obs_a = case["probe_obs"]["probe_A"]
        sa_csv = tok_csv(tok_ids(tok, probe_action_suffix("probe_A", obs_a)))
        ra = srv.cmd(f"NEO_DECODE_FROM_SAVE 6 0 {sa_csv}")
        act_a = parse_route_action(tok.decode(ra["gen"]).strip())
        if case["kind"] == "active" and act_a == case["expected_action"]:
            suppressed_fixedA_active_ok += 1
        elif case["kind"] == "abstain" and act_a == case["expected_action"]:
            suppressed_fixedA_abstain_ok += 1

        # Live Negative Control 2: Blind (No probe on active cases, live 7B!)
        if case["kind"] == "active":
            rb = srv.cmd(f"NEO_DECODE_FROM_SAVE 6 0 {blind_ids_csv}")
            act_b = parse_route_action(tok.decode(rb["gen"]).strip())
            if act_b == case["expected_action"]:
                blind_active_ok += 1

        if idx in (0, 17, 35, 64, 79):
            sample_traces.append({
                "case_id": case["case_id"],
                "kind": case["kind"],
                "reliable": case["reliable_sensor"],
                "polarity": case["polarity"],
                "optimal_probe": case["optimal_probe"],
                "live_probe": chosen_probe,
                "expected_action": case["expected_action"],
                "live_action": chosen_act,
                "suppressed_fixedA_action": act_a,
            })

    total_adaptive_ok = adaptive_active_ok + adaptive_abstain_ok
    total_fixedA_ok = suppressed_fixedA_active_ok + suppressed_fixedA_abstain_ok
    passed = (
        adaptive_probe_ok == 80
        and adaptive_active_ok == 64
        and adaptive_abstain_ok == 16
        and suppressed_fixedA_active_ok <= 48
        and blind_active_ok <= 38
        and kv_sha_verified == kv_sha_total
    )
    return {
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_cases_total": 80,
        "n_active": 64,
        "n_abstain": 16,
        "live_qwen7b_adaptive_probe_ok": adaptive_probe_ok,
        "live_qwen7b_adaptive_active_ok": adaptive_active_ok,
        "live_qwen7b_adaptive_abstain_ok": adaptive_abstain_ok,
        "live_qwen7b_adaptive_total_ok": total_adaptive_ok,
        "live_suppressed_fixed_probeA_active_ok": suppressed_fixedA_active_ok,
        "live_suppressed_fixed_probeA_abstain_ok": suppressed_fixedA_abstain_ok,
        "live_suppressed_fixed_probeA_total_ok": total_fixedA_ok,
        "live_blind_no_probe_active_ok": blind_active_ok,
        "kv_28layer_sha256_verified": f"{kv_sha_verified}/{kv_sha_total}",
        "mean_kv_restore_ms": round(sum(restore_times) / len(restore_times), 3),
        "missed_cases": missed_cases,
        "sample_traces": sample_traces,
        "passed": passed,
    }


def main() -> None:
    t_all = time.perf_counter()
    bin_path, banned_avx = compile_and_audit_server()
    tok = Tokenizer.from_file(str(TOK_PATH))
    srv = GpuServer(bin_path)
    try:
        ready = srv.ready_info
        s1 = run_suite1_64k_multihop(srv, tok)
        s2 = run_suite2_multitenant_isolation(srv, tok)
        s3 = run_suite3_neo_80case_live(srv, tok)
        integ = srv.cmd("CHECK_INTEGRITY")
    finally:
        srv.close()

    hw_ok = (
        banned_avx == 0
        and ready["oom_full8k_rc"] in (2, 304)
        and ready["oom_full32k_rc"] in (2, 304)
        and ready["oom_full64k_rc"] in (2, 304)
        and ready["kill2_caught"]
        and integ["merkle_ok"]
        and integ["layer14_sha_ok"]
    )
    all_passed = bool(hw_ok and s1["passed"] and s2["passed"] and s3["passed"])
    out = {
        "wave": "60B",
        "elapsed_total_s": round(time.perf_counter() - t_all, 3),
        "banned_avx_bmi_insns": banned_avx,
        "hardware_and_oom_init": ready,
        "final_weight_integrity": integ,
        "suite1_64k_multihop_and_rope_mmu": s1,
        "suite2_multitenant_isolation": s2,
        "suite3_neo_80case_live_closed_loop": s3,
        "all_passed": all_passed,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"WAVE60B_ALL_PASSED={all_passed} total_s={out['elapsed_total_s']} avx={banned_avx}")
    print(f"  HW: vram={ready['vram_occupancy_pct']}% oom(112M/8K/32K/64K)=({ready['oom_rc']},{ready['oom_full8k_rc']},{ready['oom_full32k_rc']},{ready['oom_full64k_rc']}) kill2={ready['kill2_caught']} merkle={integ['merkle_ok']} sha14={integ['layer14_sha_ok']}")
    print(f"  S1 64K Multi-Hop: passed={s1['passed']} summary={s1['summary']} stream_s={s1['ingest']['stream_s']}")
    print(f"  S2 Multi-Tenant:  passed={s2['passed']} recall={s2['round_robin_recall_hits']}/{s2['round_robin_total']} iso_blk={s2['cross_tenant_isolation_blocked']}/4 bleed={s2['cross_tenant_bleed_count']} sw_ms={s2['mean_context_switch_ms']}")
    print(f"  S3 NEO 80-Case:   passed={s3['passed']} adapt={s3['live_qwen7b_adaptive_total_ok']}/80 (act={s3['live_qwen7b_adaptive_active_ok']}/64 abs={s3['live_qwen7b_adaptive_abstain_ok']}/16) fixedA={s3['live_suppressed_fixed_probeA_active_ok']}/64 blind={s3['live_blind_no_probe_active_ok']}/64 sha={s3['kv_28layer_sha256_verified']}")
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
