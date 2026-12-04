#!/usr/bin/env python3
"""
Frozen Blind Historical ZK Bug Corpus Builder (Stage N10 Track T2).

Constructs 28 frozen blind evaluation cases:
  - 10 Class A vulnerable circuits (Circom / R1CS over BN254, derived from
    public historical disclosures in 0xPARC/zk-bug-tracker & Circom audits)
  -  4 Class A safe fixed negative controls (Circom / R1CS over BN254)
  - 10 Class B vulnerable AIR / Lookup / Verifier modules (Plonky3 / SP1 /
    OpenVM / Halo2 over BabyBear & KoalaBear, derived from public audit
    disclosures)
  -  4 Class B safe fixed negative controls (Plonky3 / SP1 AIR & LogUp)

STRICT BLINDNESS GUARANTEE:
  - All files under `corpus_zk_bugs/blind/` use deterministically shuffled,
    neutral case IDs (`case_01` .. `case_28`), neutral module/template names
    (`Circuit01` .. `Circuit28` / `ChipAir01` .. `ChipAir28`), and ZERO
    comments, bug descriptions, fix markers, or provenance metadata.
  - Ground-truth labels, historical references, and baseline comparison notes
    are sealed separately in `corpus_zk_bugs/ground_truth_manifest.json`,
    which `zk_auditor_n10.py` is strictly forbidden from reading (mechanically
    enforced by `verify_t2.py`).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(__file__).resolve().parent
CORPUS_DIR = BASE_DIR / "corpus_zk_bugs"
BLIND_DIR = CORPUS_DIR / "blind"

P_BN254 = 21888242871839275222246405745257275088548364400416034343698204186575808495617
P_BABYBEAR = 2013265921   # 15 * 2^27 + 1
P_KOALABEAR = 2130706433  # 127 * 2^24 + 1


def bits_le(val: int, n: int) -> List[int]:
    return [(val >> i) & 1 for i in range(n)]


def inv_mod(a: int, p: int) -> int:
    return pow(a % p, p - 2, p)


def build_raw_cases() -> List[Dict[str, Any]]:
    """Build all 28 raw historical cases + controls before blind shuffling."""
    cases: List[Dict[str, Any]] = []

    # =========================================================================
    # CLASS A: CIRCOM / R1CS OVER BN254 (10 VULNERABLE + 4 SAFE CONTROLS)
    # =========================================================================

    # A-V1: Assigned-but-not-constrained output (MiMC / 0xPARC zk-bug-tracker)
    cases.append({
        "internal_id": "A-V1",
        "circuit_class": "A_Circom_R1CS",
        "is_vulnerable": True,
        "bug_family": "assigned_not_constrained",
        "historical_source": "0xPARC/zk-bug-tracker: MiMC Hash assigned with <-- without ===",
        "field": "BN254",
        "prime": P_BN254,
        "format": "circom",
        "circom_body": """
template {NAME}() {{
    signal input x;
    signal input k;
    signal t1;
    signal t2;
    signal output out;
    t1 <== x + k;
    t2 <== t1 * t1;
    out <-- t2 * t1 + k;
}}
""",
        "fixed_inputs": {"x": 5, "k": 11},
        "declared_public_inputs": ["x", "k"],
        "target_signals": ["out"],
        "honest_witness": {
            "x": 5, "k": 11,
            "t1": 16, "t2": 256,
            "out": (256 * 16 + 11) % P_BN254,
        },
        "baseline_circomspect": "CATCH",
        "baseline_circomspect_note": "Flags signal assigned with <-- that never appears in a constraint.",
        "baseline_picus": "CATCH",
        "baseline_picus_note": "Instantly proves out is unconstrained / non-unique.",
        "baseline_picus_llzk": "CATCH",
    })

    # A-V2: IsZero missing in * out === 0 (0xPARC zk-bug-tracker / circomlib misuse)
    inv7 = inv_mod(7, P_BN254)
    cases.append({
        "internal_id": "A-V2",
        "circuit_class": "A_Circom_R1CS",
        "is_vulnerable": True,
        "bug_family": "nondeterministic_iszero",
        "historical_source": "0xPARC/zk-bug-tracker: Under-constrained IsZero missing in * out === 0",
        "field": "BN254",
        "prime": P_BN254,
        "format": "circom",
        "circom_body": """
template {NAME}() {{
    signal input x;
    signal inv;
    signal output out;
    inv <-- x != 0 ? 1 / x : 0;
    out <== -x * inv + 1;
}}
""",
        "fixed_inputs": {"x": 7},
        "declared_public_inputs": ["x"],
        "target_signals": ["out"],
        "honest_witness": {"x": 7, "inv": inv7, "out": 0},
        "baseline_circomspect": "CATCH",
        "baseline_circomspect_note": "Warns on <-- division hint; cannot distinguish safe vs buggy IsZero semantically without checking auxiliary constraint.",
        "baseline_picus": "CATCH",
        "baseline_picus_note": "Finds counterexample inv=0, out=1 for nonzero x.",
        "baseline_picus_llzk": "CATCH",
    })

    # A-V3: Circom-Pairing missing subcomponent output constraint (lt.out === 1 omitted)
    w_av3: Dict[str, int] = {"a": 17, "b": 5, "q": 3, "r": 2, "lt_a": 2, "lt_b": 5, "lt_d": 13, "lt_out": 1}
    for i, bit in enumerate(bits_le(3, 4)):
        w_av3[f"qb_{i}"] = bit
    for i, bit in enumerate(bits_le(2, 4)):
        w_av3[f"rb_{i}"] = bit
    for i, bit in enumerate(bits_le(13, 5)):
        w_av3[f"lt_bits_{i}"] = bit
    cases.append({
        "internal_id": "A-V3",
        "circuit_class": "A_Circom_R1CS",
        "is_vulnerable": True,
        "bug_family": "unused_component_output",
        "historical_source": "0xPARC/zk-bug-tracker: Circom-Pairing missing LessThan component output check",
        "field": "BN254",
        "prime": P_BN254,
        "format": "circom",
        "circom_body": """
template AuxCmp4() {{
    signal input a;
    signal input b;
    signal output out;
    signal d;
    signal bits[5];
    d <== a + 16 - b;
    for (var i = 0; i < 5; i++) {{
        bits[i] <-- (d >> i) & 1;
        bits[i] * (bits[i] - 1) === 0;
    }}
    d === bits[0] + 2 * bits[1] + 4 * bits[2] + 8 * bits[3] + 16 * bits[4];
    out <== 1 - bits[4];
}}

template {NAME}() {{
    signal input a;
    signal input b;
    signal output q;
    signal output r;
    signal qb[4];
    signal rb[4];
    q <-- a \\ b;
    r <-- a % b;
    a === q * b + r;
    for (var i = 0; i < 4; i++) {{
        qb[i] <-- (q >> i) & 1;
        qb[i] * (qb[i] - 1) === 0;
        rb[i] <-- (r >> i) & 1;
        rb[i] * (rb[i] - 1) === 0;
    }}
    q === qb[0] + 2 * qb[1] + 4 * qb[2] + 8 * qb[3];
    r === rb[0] + 2 * rb[1] + 4 * rb[2] + 8 * rb[3];
    component lt = AuxCmp4();
    lt.a <== r;
    lt.b <== b;
}}
""",
        "fixed_inputs": {"a": 17, "b": 5},
        "declared_public_inputs": ["a", "b"],
        "target_signals": ["q", "r"],
        "honest_witness": w_av3,
        "baseline_circomspect": "CATCH",
        "baseline_circomspect_note": "Detects unused component output signal lt.out.",
        "baseline_picus": "CATCH",
        "baseline_picus_note": "Finds counterexample (q=2, r=7) with lt.out=0.",
        "baseline_picus_llzk": "CATCH",
    })

    # A-V4: Dark Forest v0.3 missing input range check before LessThan (field wraparound)
    w_av4: Dict[str, int] = {"a": 17, "b": 5, "q": 3, "r": 2, "lt_a": 2, "lt_b": 5, "lt_d": 13, "lt_out": 1}
    for i, bit in enumerate(bits_le(13, 5)):
        w_av4[f"lt_bits_{i}"] = bit
    cases.append({
        "internal_id": "A-V4",
        "circuit_class": "A_Circom_R1CS",
        "is_vulnerable": True,
        "bug_family": "missing_range_check_wraparound",
        "historical_source": "0xPARC/zk-bug-tracker: Dark Forest v0.3 missing bit-length check before LessThan",
        "field": "BN254",
        "prime": P_BN254,
        "format": "circom",
        "circom_body": """
template AuxCmp4() {{
    signal input a;
    signal input b;
    signal output out;
    signal d;
    signal bits[5];
    d <== a + 16 - b;
    for (var i = 0; i < 5; i++) {{
        bits[i] <-- (d >> i) & 1;
        bits[i] * (bits[i] - 1) === 0;
    }}
    d === bits[0] + 2 * bits[1] + 4 * bits[2] + 8 * bits[3] + 16 * bits[4];
    out <== 1 - bits[4];
}}

template {NAME}() {{
    signal input a;
    signal input b;
    signal output q;
    signal output r;
    q <-- a \\ b;
    r <-- a % b;
    a === q * b + r;
    component lt = AuxCmp4();
    lt.a <== r;
    lt.b <== b;
    lt.out === 1;
}}
""",
        "fixed_inputs": {"a": 17, "b": 5},
        "declared_public_inputs": ["a", "b"],
        "target_signals": ["q", "r"],
        "honest_witness": w_av4,
        "baseline_circomspect": "PARTIAL",
        "baseline_circomspect_note": "Catches circomlib LessThan by name, but misses renamed/custom comparison template without circomlib library signature.",
        "baseline_picus": "CATCH",
        "baseline_picus_note": "Proves non-uniqueness via wrapped negative field element r = p - k.",
        "baseline_picus_llzk": "CATCH",
    })

    # A-V5: circomlib Num2Bits(254) alias bug (missing AliasCheck over BN254)
    w_av5: Dict[str, int] = {"x": 42}
    for i, bit in enumerate(bits_le(42, 254)):
        w_av5[f"bits_{i}"] = bit
    cases.append({
        "internal_id": "A-V5",
        "circuit_class": "A_Circom_R1CS",
        "is_vulnerable": True,
        "bug_family": "num2bits_alias_overflow",
        "historical_source": "0xPARC/zk-bug-tracker: circomlib Num2Bits(254) without AliasCheck (x vs x + p < 2^254)",
        "field": "BN254",
        "prime": P_BN254,
        "format": "circom",
        "circom_body": """
template {NAME}() {{
    signal input x;
    signal output bits[254];
    var lc = 0;
    var e2 = 1;
    for (var i = 0; i < 254; i++) {{
        bits[i] <-- (x >> i) & 1;
        bits[i] * (bits[i] - 1) === 0;
        lc += bits[i] * e2;
        e2 = e2 + e2;
    }}
    lc === x;
}}
""",
        "fixed_inputs": {"x": 42},
        "declared_public_inputs": ["x"],
        "target_signals": [f"bits_{i}" for i in range(254)],
        "honest_witness": w_av5,
        "baseline_circomspect": "PARTIAL",
        "baseline_circomspect_note": "Flags circomlib Num2Bits(254) by template name; custom inline loop may evade static check.",
        "baseline_picus": "PARTIAL",
        "baseline_picus_note": "PLDI 2023 Picus timed out on 254-bit nonlinear decompositions; resolved later by CAV 2024 BitSplit.",
        "baseline_picus_llzk": "CATCH",
    })

    # A-V6: Multi-limb BigInt packing without limb range checks (Circom-Pairing / circom-ecdsa)
    cases.append({
        "internal_id": "A-V6",
        "circuit_class": "A_Circom_R1CS",
        "is_vulnerable": True,
        "bug_family": "unconstrained_limb_overflow",
        "historical_source": "0xPARC/zk-bug-tracker: circom-ecdsa / Circom-Pairing missing limb range check in BigInt packing",
        "field": "BN254",
        "prime": P_BN254,
        "format": "circom",
        "circom_body": """
template {NAME}() {{
    signal input val;
    signal output lo;
    signal output hi;
    lo <-- val % 256;
    hi <-- val \\ 256;
    val === lo + 256 * hi;
}}
""",
        "fixed_inputs": {"val": 300},
        "declared_public_inputs": ["val"],
        "target_signals": ["lo", "hi"],
        "honest_witness": {"val": 300, "lo": 44, "hi": 1},
        "baseline_circomspect": "PARTIAL",
        "baseline_circomspect_note": "Emits generic <-- warning on lo/hi (same warning emitted on safe constrained <-- code).",
        "baseline_picus": "CATCH",
        "baseline_picus_note": "Directly finds affine counterexample lo=300, hi=0.",
        "baseline_picus_llzk": "CATCH",
    })

    # A-V7: MACI 1.0 / MerkleMux missing boolean constraint on selector (nonlinear forgery s = -5/4 mod p)
    cases.append({
        "internal_id": "A-V7",
        "circuit_class": "A_Circom_R1CS",
        "is_vulnerable": True,
        "bug_family": "missing_selector_booleanity",
        "historical_source": "0xPARC/zk-bug-tracker: MACI 1.0 / MerkleMux missing boolean check s*(1-s)===0 on selector",
        "field": "BN254",
        "prime": P_BN254,
        "format": "circom",
        "circom_body": """
template {NAME}() {{
    signal input inL;
    signal input inR;
    signal input h_pub;
    signal input s;
    signal output outL;
    signal output outR;
    signal sq;
    outL <== (inR - inL) * s + inL;
    outR <== (inL - inR) * s + inR;
    sq <== outL * outL;
    h_pub === sq + outR;
}}
""",
        "fixed_inputs": {"inL": 3, "inR": 7, "h_pub": 16},
        "declared_public_inputs": ["inL", "inR", "h_pub"],
        "target_signals": ["s", "outL", "outR"],
        "honest_witness": {"inL": 3, "inR": 7, "h_pub": 16, "s": 0, "outL": 3, "outR": 7, "sq": 9},
        "baseline_circomspect": "MISS",
        "baseline_circomspect_note": "Every assignment uses <== and every signal appears in constraints; Circomspect cannot detect missing booleanity on arbitrary mux selectors.",
        "baseline_picus": "CATCH",
        "baseline_picus_note": "SMT finite-field solver finds non-boolean root s = -5/4 mod p.",
        "baseline_picus_llzk": "CATCH",
    })

    # A-V8: 0xPARC StealthDrop nondeterministic nullifier (quadratic sign ambiguity sk vs -sk)
    cases.append({
        "internal_id": "A-V8",
        "circuit_class": "A_Circom_R1CS",
        "is_vulnerable": True,
        "bug_family": "nondeterministic_nullifier",
        "historical_source": "0xPARC/zk-bug-tracker: StealthDrop nondeterministic nullifier (quadratic root ambiguity sk vs p-sk)",
        "field": "BN254",
        "prime": P_BN254,
        "format": "circom",
        "circom_body": """
template {NAME}() {{
    signal input pk;
    signal input domain;
    signal input sk;
    signal output nullifier;
    pk === sk * sk;
    nullifier <== sk + domain;
}}
""",
        "fixed_inputs": {"pk": 49, "domain": 100},
        "declared_public_inputs": ["pk", "domain"],
        "target_signals": ["nullifier"],
        "honest_witness": {"pk": 49, "domain": 100, "sk": 7, "nullifier": 107},
        "baseline_circomspect": "MISS",
        "baseline_circomspect_note": "Zero <-- operators and all signals fully wired via <== / ===.",
        "baseline_picus": "CATCH",
        "baseline_picus_note": "Finds counterexample sk = p - 7 yielding distinct nullifier.",
        "baseline_picus_llzk": "CATCH",
    })

    # A-V9: Unirep / circomlib unconstrained zero-divisor division
    cases.append({
        "internal_id": "A-V9",
        "circuit_class": "A_Circom_R1CS",
        "is_vulnerable": True,
        "bug_family": "unconstrained_zero_divisor",
        "historical_source": "0xPARC/zk-bug-tracker: Nondeterministic division out * b === a without b != 0 check",
        "field": "BN254",
        "prime": P_BN254,
        "format": "circom",
        "circom_body": """
template {NAME}() {{
    signal input a;
    signal input b;
    signal output out;
    out <-- b != 0 ? a / b : 0;
    out * b === a;
}}
""",
        "fixed_inputs": {"a": 0, "b": 0},
        "declared_public_inputs": ["a", "b"],
        "target_signals": ["out"],
        "honest_witness": {"a": 0, "b": 0, "out": 0},
        "baseline_circomspect": "CATCH",
        "baseline_circomspect_note": "Has explicit unconstrained-division pass flagging a / b without nonzero check.",
        "baseline_picus": "CATCH",
        "baseline_picus_note": "Finds a=0, b=0, out=1 vs out=0 counterexample.",
        "baseline_picus_llzk": "CATCH",
    })

    # A-V10: Tornado Cash / Semaphore unconstrained public input (Groth16 malleability)
    cases.append({
        "internal_id": "A-V10",
        "circuit_class": "A_Circom_R1CS",
        "is_vulnerable": True,
        "bug_family": "unconstrained_public_input",
        "historical_source": "0xPARC/zk-bug-tracker: Tornado Cash / Semaphore unconstrained public input (recipient malleability)",
        "field": "BN254",
        "prime": P_BN254,
        "format": "circom",
        "circom_body": """
template {NAME}() {{
    signal input secret;
    signal input recipient;
    signal output commitment;
    signal sq;
    sq <== secret * secret;
    commitment <== sq + secret;
}}
""",
        "fixed_inputs": {"secret": 9, "commitment": 90},
        "declared_public_inputs": ["recipient"],
        "target_signals": ["recipient"],
        "honest_witness": {"secret": 9, "recipient": 12345, "sq": 81, "commitment": 90},
        "baseline_circomspect": "CATCH",
        "baseline_circomspect_note": "Flags unused input signal recipient.",
        "baseline_picus": "MISS",
        "baseline_picus_note": "Picus fixes all inputs when checking output uniqueness; an unused public input still yields unique outputs for fixed inputs.",
        "baseline_picus_llzk": "MISS",
    })

    # --- CLASS A SAFE FIXED CONTROLS (4) ---

    # A-S1: Safe fixed IsZero (uses <-- but IS strictly constrained!)
    cases.append({
        "internal_id": "A-S1",
        "circuit_class": "A_Circom_R1CS",
        "is_vulnerable": False,
        "bug_family": "safe_control_iszero",
        "historical_source": "Safe fixed control: canonical circomlib IsZero with in * out === 0",
        "field": "BN254",
        "prime": P_BN254,
        "format": "circom",
        "circom_body": """
template {NAME}() {{
    signal input x;
    signal inv;
    signal output out;
    inv <-- x != 0 ? 1 / x : 0;
    out <== -x * inv + 1;
    x * out === 0;
}}
""",
        "fixed_inputs": {"x": 7},
        "declared_public_inputs": ["x"],
        "target_signals": ["out"],
        "honest_witness": {"x": 7, "inv": inv7, "out": 0},
        "baseline_circomspect": "SAFE_OR_WARN",
        "baseline_circomspect_note": "Known safe pattern; naive <-- linters false-positive on inv <--.",
        "baseline_picus": "VERIFIED_SAFE",
        "baseline_picus_note": "Proves uniqueness of out for all x.",
        "baseline_picus_llzk": "VERIFIED_SAFE",
    })

    # A-S2: Safe fixed LessThan(4) WITH Num2Bits(4) input range checks
    w_as2: Dict[str, int] = {"a": 3, "b": 10, "d": 9, "out": 1}
    for i, bit in enumerate(bits_le(3, 4)):
        w_as2[f"ab_{i}"] = bit
    for i, bit in enumerate(bits_le(10, 4)):
        w_as2[f"bb_{i}"] = bit
    for i, bit in enumerate(bits_le(9, 5)):
        w_as2[f"db_{i}"] = bit
    cases.append({
        "internal_id": "A-S2",
        "circuit_class": "A_Circom_R1CS",
        "is_vulnerable": False,
        "bug_family": "safe_control_lessthan",
        "historical_source": "Safe fixed control: LessThan(4) with Num2Bits(4) input range checks",
        "field": "BN254",
        "prime": P_BN254,
        "format": "circom",
        "circom_body": """
template {NAME}() {{
    signal input a;
    signal input b;
    signal ab[4];
    signal bb[4];
    signal d;
    signal db[5];
    signal output out;
    for (var i = 0; i < 4; i++) {{
        ab[i] <-- (a >> i) & 1;
        ab[i] * (ab[i] - 1) === 0;
        bb[i] <-- (b >> i) & 1;
        bb[i] * (bb[i] - 1) === 0;
    }}
    a === ab[0] + 2 * ab[1] + 4 * ab[2] + 8 * ab[3];
    b === bb[0] + 2 * bb[1] + 4 * bb[2] + 8 * bb[3];
    d <== a + 16 - b;
    for (var i = 0; i < 5; i++) {{
        db[i] <-- (d >> i) & 1;
        db[i] * (db[i] - 1) === 0;
    }}
    d === db[0] + 2 * db[1] + 4 * db[2] + 8 * db[3] + 16 * db[4];
    out <== 1 - db[4];
}}
""",
        "fixed_inputs": {"a": 3, "b": 10},
        "declared_public_inputs": ["a", "b"],
        "target_signals": ["out"],
        "honest_witness": w_as2,
        "baseline_circomspect": "SAFE_OR_WARN",
        "baseline_circomspect_note": "No real bug; uses <-- for bit extraction.",
        "baseline_picus": "VERIFIED_SAFE",
        "baseline_picus_note": "Proves output out is uniquely determined.",
        "baseline_picus_llzk": "VERIFIED_SAFE",
    })

    # A-S3: Safe fixed MerkleMux WITH booleanity constraint s*(1-s) === 0
    cases.append({
        "internal_id": "A-S3",
        "circuit_class": "A_Circom_R1CS",
        "is_vulnerable": False,
        "bug_family": "safe_control_mux_bool",
        "historical_source": "Safe fixed control: MACI/MerkleMux with explicit selector booleanity s*(1-s)===0",
        "field": "BN254",
        "prime": P_BN254,
        "format": "circom",
        "circom_body": """
template {NAME}() {{
    signal input inL;
    signal input inR;
    signal input h_pub;
    signal input s;
    signal output outL;
    signal output outR;
    signal sq;
    s * (1 - s) === 0;
    outL <== (inR - inL) * s + inL;
    outR <== (inL - inR) * s + inR;
    sq <== outL * outL;
    h_pub === sq + outR;
}}
""",
        "fixed_inputs": {"inL": 3, "inR": 7, "h_pub": 16},
        "declared_public_inputs": ["inL", "inR", "h_pub"],
        "target_signals": ["s", "outL", "outR"],
        "honest_witness": {"inL": 3, "inR": 7, "h_pub": 16, "s": 0, "outL": 3, "outR": 7, "sq": 9},
        "baseline_circomspect": "SAFE",
        "baseline_circomspect_note": "Clean: no <-- and all signals constrained.",
        "baseline_picus": "VERIFIED_SAFE",
        "baseline_picus_note": "Proves unique s=0, outL=3, outR=7.",
        "baseline_picus_llzk": "VERIFIED_SAFE",
    })

    # A-S4: Safe fixed DivMod WITH both Num2Bits(4) range checks AND lt.out === 1
    w_as4 = dict(w_av3)
    cases.append({
        "internal_id": "A-S4",
        "circuit_class": "A_Circom_R1CS",
        "is_vulnerable": False,
        "bug_family": "safe_control_divmod",
        "historical_source": "Safe fixed control: DivMod with 4-bit range checks on q, r AND lt.out === 1",
        "field": "BN254",
        "prime": P_BN254,
        "format": "circom",
        "circom_body": """
template AuxCmp4() {{
    signal input a;
    signal input b;
    signal output out;
    signal d;
    signal bits[5];
    d <== a + 16 - b;
    for (var i = 0; i < 5; i++) {{
        bits[i] <-- (d >> i) & 1;
        bits[i] * (bits[i] - 1) === 0;
    }}
    d === bits[0] + 2 * bits[1] + 4 * bits[2] + 8 * bits[3] + 16 * bits[4];
    out <== 1 - bits[4];
}}

template {NAME}() {{
    signal input a;
    signal input b;
    signal output q;
    signal output r;
    signal qb[4];
    signal rb[4];
    q <-- a \\ b;
    r <-- a % b;
    a === q * b + r;
    for (var i = 0; i < 4; i++) {{
        qb[i] <-- (q >> i) & 1;
        qb[i] * (qb[i] - 1) === 0;
        rb[i] <-- (r >> i) & 1;
        rb[i] * (rb[i] - 1) === 0;
    }}
    q === qb[0] + 2 * qb[1] + 4 * qb[2] + 8 * qb[3];
    r === rb[0] + 2 * rb[1] + 4 * rb[2] + 8 * rb[3];
    component lt = AuxCmp4();
    lt.a <== r;
    lt.b <== b;
    lt.out === 1;
}}
""",
        "fixed_inputs": {"a": 17, "b": 5},
        "declared_public_inputs": ["a", "b"],
        "target_signals": ["q", "r"],
        "honest_witness": w_as4,
        "baseline_circomspect": "SAFE_OR_WARN",
        "baseline_circomspect_note": "Safe circuit, though <-- assignments on q, r trigger generic Circomspect caution warnings.",
        "baseline_picus": "VERIFIED_SAFE",
        "baseline_picus_note": "Proves (q=3, r=2) is uniquely determined.",
        "baseline_picus_llzk": "VERIFIED_SAFE",
    })

    # =========================================================================
    # CLASS B: PLONKY3 / SP1 / OPENVM / HALO2 AIR & LOGUP (BABYBEAR / KOALABEAR)
    # (10 VULNERABLE + 4 SAFE CONTROLS)
    # =========================================================================

    # B-V1: SP1 / Plonky3 missing assert_bool(is_real) on active-row accumulator
    cases.append({
        "internal_id": "B-V1",
        "circuit_class": "B_Plonky3_SP1_AIR",
        "is_vulnerable": True,
        "bug_family": "air_missing_is_real_booleanity",
        "historical_source": "SP1 / Plonky3 audit class: missing assert_bool(is_real) allowing is_real = 2 trace forgery",
        "field": "BabyBear",
        "prime": P_BABYBEAR,
        "format": "plonky3_air",
        "trace_rows": 4,
        "rust_body": """
pub struct {NAME};

impl<AB: AirBuilder> Air<AB> for {NAME} {{
    // cols: is_real, val, cnt, acc, target_cnt
    fn eval(&self, builder: &mut AB) {{
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.when_first_row().assert_zero(local.acc);
        builder.when_first_row().assert_zero(local.cnt);

        builder.when_transition().assert_zero((1 - local.is_real) * next.is_real);
        builder.when_transition().assert_zero(next.cnt - local.cnt - local.is_real);
        builder.when_transition().assert_zero(next.acc - local.acc - local.is_real * local.val);

        builder.when_last_row().assert_zero(local.cnt - local.target_cnt);
    }}
}}
""",
        "fixed_inputs": {
            "val_r0": 10, "val_r1": 20, "val_r2": 30, "val_r3": 0,
            "target_cnt_r0": 2, "target_cnt_r1": 2, "target_cnt_r2": 2, "target_cnt_r3": 2,
        },
        "declared_public_inputs": ["val_r0", "val_r1", "val_r2", "target_cnt_r3"],
        "target_signals": ["acc_r3", "is_real_r0", "is_real_r1"],
        "honest_witness": {
            "is_real_r0": 1, "is_real_r1": 1, "is_real_r2": 0, "is_real_r3": 0,
            "val_r0": 10, "val_r1": 20, "val_r2": 30, "val_r3": 0,
            "cnt_r0": 0, "cnt_r1": 1, "cnt_r2": 2, "cnt_r3": 2,
            "acc_r0": 0, "acc_r1": 10, "acc_r2": 30, "acc_r3": 30,
            "target_cnt_r0": 2, "target_cnt_r1": 2, "target_cnt_r2": 2, "target_cnt_r3": 2,
        },
        "baseline_circomspect": "N/A",
        "baseline_circomspect_note": "Circom-only tool; does not parse Rust/Plonky3 AIR.",
        "baseline_picus": "N/A",
        "baseline_picus_note": "PLDI 2023 Picus supports Circom R1CS only.",
        "baseline_picus_llzk": "CATCH",
        "baseline_picus_llzk_note": "Veridise Picus+LLZK (2024-2025) catches single-chip selector non-booleanity once extracted via air-llzk.",
    })

    # B-V2: Plonky3 / SP1 missing when_first_row boundary anchor on state recurrence
    cases.append({
        "internal_id": "B-V2",
        "circuit_class": "B_Plonky3_SP1_AIR",
        "is_vulnerable": True,
        "bug_family": "air_missing_first_row_boundary",
        "historical_source": "Plonky3 / SP1 audit class: omitted when_first_row boundary initialization constraint",
        "field": "KoalaBear",
        "prime": P_KOALABEAR,
        "format": "plonky3_air",
        "trace_rows": 4,
        "rust_body": """
pub struct {NAME};

impl<AB: AirBuilder> Air<AB> for {NAME} {{
    // cols: state, inp, init_state, out
    fn eval(&self, builder: &mut AB) {{
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.when_transition().assert_zero(next.state - 3 * local.state - local.inp);
        builder.when_last_row().assert_zero(local.out - local.state);
    }}
}}
""",
        "fixed_inputs": {
            "init_state_r0": 1, "init_state_r1": 1, "init_state_r2": 1, "init_state_r3": 1,
            "inp_r0": 5, "inp_r1": 7, "inp_r2": 11, "inp_r3": 0,
        },
        "declared_public_inputs": ["init_state_r0", "inp_r0", "inp_r1", "inp_r2"],
        "target_signals": ["out_r3", "state_r0"],
        "honest_witness": {
            "state_r0": 1, "state_r1": 8, "state_r2": 31, "state_r3": 104,
            "inp_r0": 5, "inp_r1": 7, "inp_r2": 11, "inp_r3": 0,
            "init_state_r0": 1, "init_state_r1": 1, "init_state_r2": 1, "init_state_r3": 1,
            "out_r0": 0, "out_r1": 0, "out_r2": 0, "out_r3": 104,
        },
        "baseline_circomspect": "N/A",
        "baseline_circomspect_note": "Circom-only tool.",
        "baseline_picus": "N/A",
        "baseline_picus_note": "PLDI 2023 Picus is Circom-only.",
        "baseline_picus_llzk": "CATCH",
        "baseline_picus_llzk_note": "Picus+LLZK catches unanchored initial state on single-chip extraction.",
    })

    # B-V3: OpenVM / SP1 padding-row leakage when is_real == 0
    cases.append({
        "internal_id": "B-V3",
        "circuit_class": "B_Plonky3_SP1_AIR",
        "is_vulnerable": True,
        "bug_family": "air_padding_row_leakage",
        "historical_source": "OpenVM / Plonky3 audit finding: unconstrained padding row (is_present=0) leaking into accumulator",
        "field": "KoalaBear",
        "prime": P_KOALABEAR,
        "format": "plonky3_air",
        "trace_rows": 4,
        "rust_body": """
pub struct {NAME};

impl<AB: AirBuilder> Air<AB> for {NAME} {{
    // cols: is_real, inp, sq_val, total, cnt, target_cnt
    fn eval(&self, builder: &mut AB) {{
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.assert_bool(local.is_real);
        builder.when_first_row().assert_zero(local.total);
        builder.when_first_row().assert_zero(local.cnt);

        builder.assert_zero(local.is_real * (local.sq_val - local.inp * local.inp));

        builder.when_transition().assert_zero((1 - local.is_real) * next.is_real);
        builder.when_transition().assert_zero(next.cnt - local.cnt - local.is_real);
        builder.when_transition().assert_zero(next.total - local.total - local.sq_val);

        builder.when_last_row().assert_zero(local.cnt - local.target_cnt);
    }}
}}
""",
        "fixed_inputs": {
            "inp_r0": 2, "inp_r1": 3, "inp_r2": 0, "inp_r3": 0,
            "target_cnt_r0": 2, "target_cnt_r1": 2, "target_cnt_r2": 2, "target_cnt_r3": 2,
        },
        "declared_public_inputs": ["inp_r0", "inp_r1", "target_cnt_r3"],
        "target_signals": ["total_r3", "sq_val_r2"],
        "honest_witness": {
            "is_real_r0": 1, "is_real_r1": 1, "is_real_r2": 0, "is_real_r3": 0,
            "inp_r0": 2, "inp_r1": 3, "inp_r2": 0, "inp_r3": 0,
            "sq_val_r0": 4, "sq_val_r1": 9, "sq_val_r2": 0, "sq_val_r3": 0,
            "total_r0": 0, "total_r1": 4, "total_r2": 13, "total_r3": 13,
            "cnt_r0": 0, "cnt_r1": 1, "cnt_r2": 2, "cnt_r3": 2,
            "target_cnt_r0": 2, "target_cnt_r1": 2, "target_cnt_r2": 2, "target_cnt_r3": 2,
        },
        "baseline_circomspect": "N/A",
        "baseline_circomspect_note": "Circom-only tool.",
        "baseline_picus": "N/A",
        "baseline_picus_note": "PLDI 2023 Picus is Circom-only.",
        "baseline_picus_llzk": "CATCH",
        "baseline_picus_llzk_note": "Picus+LLZK catches padding-row non-uniqueness if multi-row trace is unrolled.",
    })

    # B-V4: Plonky3 / SP1 per-row invariant mistakenly guarded by when_transition (last row unconstrained)
    cases.append({
        "internal_id": "B-V4",
        "circuit_class": "B_Plonky3_SP1_AIR",
        "is_vulnerable": True,
        "bug_family": "air_last_row_unguarded",
        "historical_source": "Plonky3 / SP1 audit class: row-local ALU constraint mistakenly inside when_transition leaves last row unconstrained",
        "field": "BabyBear",
        "prime": P_BABYBEAR,
        "format": "plonky3_air",
        "trace_rows": 4,
        "rust_body": """
pub struct {NAME};

impl<AB: AirBuilder> Air<AB> for {NAME} {{
    // cols: a, b, c
    fn eval(&self, builder: &mut AB) {{
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.when_transition().assert_zero(local.c - local.a - local.b);
    }}
}}
""",
        "fixed_inputs": {
            "a_r0": 1, "a_r1": 2, "a_r2": 3, "a_r3": 4,
            "b_r0": 10, "b_r1": 20, "b_r2": 30, "b_r3": 40,
        },
        "declared_public_inputs": ["a_r0", "a_r1", "a_r2", "a_r3", "b_r0", "b_r1", "b_r2", "b_r3"],
        "target_signals": ["c_r0", "c_r1", "c_r2", "c_r3"],
        "honest_witness": {
            "a_r0": 1, "a_r1": 2, "a_r2": 3, "a_r3": 4,
            "b_r0": 10, "b_r1": 20, "b_r2": 30, "b_r3": 40,
            "c_r0": 11, "c_r1": 22, "c_r2": 33, "c_r3": 44,
        },
        "baseline_circomspect": "N/A",
        "baseline_circomspect_note": "Circom-only tool.",
        "baseline_picus": "N/A",
        "baseline_picus_note": "PLDI 2023 Picus is Circom-only.",
        "baseline_picus_llzk": "PARTIAL",
        "baseline_picus_llzk_note": "Single-row AIR abstractions miss boundary-off-by-one unless full trace height with when_transition masking is modeled.",
    })

    # B-V5: SP1 BabyBear ALU carry / limb range-check omission (GHSA-f77q-r5qm-w4m8 class)
    cases.append({
        "internal_id": "B-V5",
        "circuit_class": "B_Plonky3_SP1_AIR",
        "is_vulnerable": True,
        "bug_family": "air_smallfield_limb_range_omission",
        "historical_source": "SP1 BabyBear ALU / GHSA-f77q-r5qm-w4m8 class: missing 16-bit limb range check allows carry=0 overflow",
        "field": "BabyBear",
        "prime": P_BABYBEAR,
        "format": "plonky3_air",
        "trace_rows": 4,
        "rust_body": """
pub struct {NAME};

impl<AB: AirBuilder> Air<AB> for {NAME} {{
    // cols: a, b, out_lo, carry
    fn eval(&self, builder: &mut AB) {{
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.assert_bool(local.carry);
        builder.assert_zero(local.a + local.b - local.out_lo - 65536 * local.carry);
    }}
}}
""",
        "fixed_inputs": {
            "a_r0": 50000, "a_r1": 40000, "a_r2": 1000, "a_r3": 60000,
            "b_r0": 30000, "b_r1": 30000, "b_r2": 2000, "b_r3": 10000,
        },
        "declared_public_inputs": ["a_r0", "b_r0"],
        "target_signals": ["out_lo_r0", "carry_r0"],
        "honest_witness": {
            "a_r0": 50000, "a_r1": 40000, "a_r2": 1000, "a_r3": 60000,
            "b_r0": 30000, "b_r1": 30000, "b_r2": 2000, "b_r3": 10000,
            "out_lo_r0": 14464, "out_lo_r1": 4464, "out_lo_r2": 3000, "out_lo_r3": 4464,
            "carry_r0": 1, "carry_r1": 1, "carry_r2": 0, "carry_r3": 1,
        },
        "baseline_circomspect": "N/A",
        "baseline_circomspect_note": "Circom-only tool.",
        "baseline_picus": "N/A",
        "baseline_picus_note": "PLDI 2023 Picus is Circom-only.",
        "baseline_picus_llzk": "CATCH",
        "baseline_picus_llzk_note": "Picus+LLZK catches missing range check on single-row ALU gadget.",
    })

    # B-V6: OpenVM / SP1 KoalaBear timestamp monotonicity wraparound mod p
    cases.append({
        "internal_id": "B-V6",
        "circuit_class": "B_Plonky3_SP1_AIR",
        "is_vulnerable": True,
        "bug_family": "air_timestamp_field_wraparound",
        "historical_source": "OpenVM / SP1 KoalaBear audit class: timestamp monotonicity checked only via nonzero inverse, allowing wraparound mod p",
        "field": "KoalaBear",
        "prime": P_KOALABEAR,
        "format": "plonky3_air",
        "trace_rows": 4,
        "rust_body": """
pub struct {NAME};

impl<AB: AirBuilder> Air<AB> for {NAME} {{
    // cols: clk, diff_inv, start_clk, end_clk
    fn eval(&self, builder: &mut AB) {{
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.when_first_row().assert_zero(local.clk - local.start_clk);
        builder.when_last_row().assert_zero(local.clk - local.end_clk);
        builder.when_transition().assert_zero((next.clk - local.clk) * local.diff_inv - 1);
    }}
}}
""",
        "fixed_inputs": {
            "start_clk_r0": 100, "start_clk_r1": 100, "start_clk_r2": 100, "start_clk_r3": 100,
            "end_clk_r0": 103, "end_clk_r1": 103, "end_clk_r2": 103, "end_clk_r3": 103,
        },
        "declared_public_inputs": ["start_clk_r0", "end_clk_r3"],
        "target_signals": ["clk_r1", "clk_r2"],
        "honest_witness": {
            "clk_r0": 100, "clk_r1": 101, "clk_r2": 102, "clk_r3": 103,
            "diff_inv_r0": 1, "diff_inv_r1": 1, "diff_inv_r2": 1, "diff_inv_r3": 0,
            "start_clk_r0": 100, "start_clk_r1": 100, "start_clk_r2": 100, "start_clk_r3": 100,
            "end_clk_r0": 103, "end_clk_r1": 103, "end_clk_r2": 103, "end_clk_r3": 103,
        },
        "baseline_circomspect": "N/A",
        "baseline_circomspect_note": "Circom-only tool.",
        "baseline_picus": "N/A",
        "baseline_picus_note": "PLDI 2023 Picus is Circom-only.",
        "baseline_picus_llzk": "PARTIAL",
        "baseline_picus_llzk_note": "Requires multi-row unrolling across transition constraints; single-row LLZK extraction cannot express end-to-end timestamp monotonicity.",
    })

    # B-V7: Plonky3 / SP1 LogUp multiplicity cancellation (m = [1, p-1] smuggling out-of-table value 999)
    cases.append({
        "internal_id": "B-V7",
        "circuit_class": "B_Plonky3_SP1_AIR",
        "is_vulnerable": True,
        "bug_family": "logup_multiplicity_cancellation",
        "historical_source": "Plonky3 / SP1 / OpenVM LogUp audit class: unconstrained non-boolean send multiplicity (m=1, p-1) cancels lookup pole for out-of-table value",
        "field": "BabyBear",
        "prime": P_BABYBEAR,
        "format": "plonky3_air",
        "trace_rows": 4,
        "rust_body": """
pub struct {NAME};

impl<AB: AirBuilder> Air<AB> for {NAME} {{
    // cols: is_real, x, send_mult, mult_inv, tbl_val, recv_mult
    fn eval(&self, builder: &mut AB) {{
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.assert_bool(local.is_real);
        builder.assert_zero(local.is_real * (local.x - 2) * (local.x - 999));
        builder.assert_zero(local.is_real * (local.send_mult * local.mult_inv - 1));
        builder.assert_zero((1 - local.is_real) * local.send_mult);
        builder.when_transition().assert_zero(local.is_real * next.is_real * (next.x - local.x));

        builder.send("range_bus", [local.x], local.send_mult);
        builder.receive("range_bus", [local.tbl_val], local.recv_mult);
    }}
}}
""",
        "fixed_inputs": {
            "is_real_r0": 1, "is_real_r1": 1, "is_real_r2": 0, "is_real_r3": 0,
            "tbl_val_r0": 0, "tbl_val_r1": 1, "tbl_val_r2": 2, "tbl_val_r3": 3,
        },
        "declared_public_inputs": ["is_real_r0", "is_real_r1", "tbl_val_r0", "tbl_val_r1", "tbl_val_r2", "tbl_val_r3"],
        "target_signals": ["x_r0", "x_r1"],
        "honest_witness": {
            "is_real_r0": 1, "is_real_r1": 1, "is_real_r2": 0, "is_real_r3": 0,
            "x_r0": 2, "x_r1": 2, "x_r2": 0, "x_r3": 0,
            "send_mult_r0": 1, "send_mult_r1": 1, "send_mult_r2": 0, "send_mult_r3": 0,
            "mult_inv_r0": 1, "mult_inv_r1": 1, "mult_inv_r2": 0, "mult_inv_r3": 0,
            "tbl_val_r0": 0, "tbl_val_r1": 1, "tbl_val_r2": 2, "tbl_val_r3": 3,
            "recv_mult_r0": 0, "recv_mult_r1": 0, "recv_mult_r2": 2, "recv_mult_r3": 0,
        },
        "baseline_circomspect": "N/A",
        "baseline_circomspect_note": "Circom-only tool.",
        "baseline_picus": "N/A",
        "baseline_picus_note": "PLDI 2023 Picus is Circom-only.",
        "baseline_picus_llzk": "MISS",
        "baseline_picus_llzk_note": "Documented Picus+LLZK limitation: cross-table LogUp multiplicity cancellation requires joint multi-table rational-sum reasoning.",
    })

    # B-V8: SP1 / OpenVM LogUp missing opcode/domain tag in bus tuple (cross-opcode collision)
    cases.append({
        "internal_id": "B-V8",
        "circuit_class": "B_Plonky3_SP1_AIR",
        "is_vulnerable": True,
        "bug_family": "logup_missing_domain_tag",
        "historical_source": "SP1 / OpenVM cross-table bus audit class: omitted opcode tag in LogUp send/receive tuple allows MUL result to satisfy ADD lookup",
        "field": "KoalaBear",
        "prime": P_KOALABEAR,
        "format": "plonky3_air",
        "trace_rows": 4,
        "rust_body": """
pub struct {NAME};

impl<AB: AirBuilder> Air<AB> for {NAME} {{
    // cols: is_real, op_tag, a, b, res, tbl_tag, tbl_a, tbl_b, tbl_res, recv_mult
    fn eval(&self, builder: &mut AB) {{
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.assert_bool(local.is_real);
        builder.send("alu_bus", [local.a, local.b, local.res], local.is_real);
        builder.receive("alu_bus", [local.tbl_a, local.tbl_b, local.tbl_res], local.recv_mult);
    }}
}}
""",
        "fixed_inputs": {
            "is_real_r0": 1, "is_real_r1": 0, "is_real_r2": 0, "is_real_r3": 0,
            "op_tag_r0": 0, "op_tag_r1": 0, "op_tag_r2": 0, "op_tag_r3": 0,
            "a_r0": 2, "a_r1": 0, "a_r2": 0, "a_r3": 0,
            "b_r0": 3, "b_r1": 0, "b_r2": 0, "b_r3": 0,
            "tbl_tag_r0": 0, "tbl_tag_r1": 1, "tbl_tag_r2": 0, "tbl_tag_r3": 1,
            "tbl_a_r0": 2, "tbl_a_r1": 2, "tbl_a_r2": 4, "tbl_a_r3": 4,
            "tbl_b_r0": 3, "tbl_b_r1": 3, "tbl_b_r2": 5, "tbl_b_r3": 5,
            "tbl_res_r0": 5, "tbl_res_r1": 6, "tbl_res_r2": 9, "tbl_res_r3": 20,
        },
        "declared_public_inputs": ["op_tag_r0", "a_r0", "b_r0"],
        "target_signals": ["res_r0"],
        "honest_witness": {
            "is_real_r0": 1, "is_real_r1": 0, "is_real_r2": 0, "is_real_r3": 0,
            "op_tag_r0": 0, "op_tag_r1": 0, "op_tag_r2": 0, "op_tag_r3": 0,
            "a_r0": 2, "a_r1": 0, "a_r2": 0, "a_r3": 0,
            "b_r0": 3, "b_r1": 0, "b_r2": 0, "b_r3": 0,
            "res_r0": 5, "res_r1": 0, "res_r2": 0, "res_r3": 0,
            "tbl_tag_r0": 0, "tbl_tag_r1": 1, "tbl_tag_r2": 0, "tbl_tag_r3": 1,
            "tbl_a_r0": 2, "tbl_a_r1": 2, "tbl_a_r2": 4, "tbl_a_r3": 4,
            "tbl_b_r0": 3, "tbl_b_r1": 3, "tbl_b_r2": 5, "tbl_b_r3": 5,
            "tbl_res_r0": 5, "tbl_res_r1": 6, "tbl_res_r2": 9, "tbl_res_r3": 20,
            "recv_mult_r0": 1, "recv_mult_r1": 0, "recv_mult_r2": 0, "recv_mult_r3": 0,
        },
        "baseline_circomspect": "N/A",
        "baseline_circomspect_note": "Circom-only tool.",
        "baseline_picus": "N/A",
        "baseline_picus_note": "PLDI 2023 Picus is Circom-only.",
        "baseline_picus_llzk": "MISS",
        "baseline_picus_llzk_note": "Single-chip LLZK abstractions assume external bus lookups are deterministic unless the shared table rows are jointly analyzed.",
    })

    # B-V9: Halo2 / Scroll zkEVM missing custom gate constraint for active selector branch s_mul
    cases.append({
        "internal_id": "B-V9",
        "circuit_class": "B_Plonky3_SP1_AIR",
        "is_vulnerable": True,
        "bug_family": "air_missing_selector_gate",
        "historical_source": "Halo2 / Scroll zkEVM audit class: missing custom-gate polynomial for active selector branch s_mul",
        "field": "BabyBear",
        "prime": P_BABYBEAR,
        "format": "plonky3_air",
        "trace_rows": 4,
        "rust_body": """
pub struct {NAME};

impl<AB: AirBuilder> Air<AB> for {NAME} {{
    // cols: s_add, s_mul, a, b, c
    fn eval(&self, builder: &mut AB) {{
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.assert_bool(local.s_add);
        builder.assert_bool(local.s_mul);
        builder.assert_zero(local.s_add + local.s_mul - 1);
        builder.assert_zero(local.s_add * (local.a + local.b - local.c));
    }}
}}
""",
        "fixed_inputs": {
            "s_add_r0": 1, "s_add_r1": 0, "s_add_r2": 1, "s_add_r3": 0,
            "s_mul_r0": 0, "s_mul_r1": 1, "s_mul_r2": 0, "s_mul_r3": 1,
            "a_r0": 3, "a_r1": 4, "a_r2": 5, "a_r3": 6,
            "b_r0": 7, "b_r1": 8, "b_r2": 9, "b_r3": 10,
        },
        "declared_public_inputs": ["s_add_r0", "s_mul_r1", "a_r0", "a_r1", "b_r0", "b_r1"],
        "target_signals": ["c_r0", "c_r1", "c_r2", "c_r3"],
        "honest_witness": {
            "s_add_r0": 1, "s_add_r1": 0, "s_add_r2": 1, "s_add_r3": 0,
            "s_mul_r0": 0, "s_mul_r1": 1, "s_mul_r2": 0, "s_mul_r3": 1,
            "a_r0": 3, "a_r1": 4, "a_r2": 5, "a_r3": 6,
            "b_r0": 7, "b_r1": 8, "b_r2": 9, "b_r3": 10,
            "c_r0": 10, "c_r1": 32, "c_r2": 14, "c_r3": 60,
        },
        "baseline_circomspect": "N/A",
        "baseline_circomspect_note": "Circom-only tool.",
        "baseline_picus": "N/A",
        "baseline_picus_note": "PLDI 2023 Picus is Circom-only.",
        "baseline_picus_llzk": "CATCH",
        "baseline_picus_llzk_note": "Picus+LLZK catches unconstrained output c when s_add=0, s_mul=1.",
    })

    # B-V10: HARD REALISTIC BOUNDARY CASE -- Plonky3 / SP1 Fiat-Shamir transcript omission
    # (Soukhanov & Kilic 2024-2025 disclosure: AIR polynomials themselves ARE sound, bug is in verifier transcript!)
    cases.append({
        "internal_id": "B-V10",
        "circuit_class": "B_Plonky3_SP1_AIR",
        "is_vulnerable": True,
        "bug_family": "verifier_fiat_shamir_omission",
        "historical_source": "Plonky3 / SP1 critical disclosure (Soukhanov & Kilic): verifier samples challenge before observing opened chip evaluations in Fiat-Shamir transcript (AIR polynomials locally sound)",
        "field": "BabyBear",
        "prime": P_BABYBEAR,
        "format": "plonky3_air",
        "trace_rows": 4,
        "rust_body": """
pub struct {NAME};

impl<AB: AirBuilder> Air<AB> for {NAME} {{
    // cols: state, inp, init_state, out
    fn eval(&self, builder: &mut AB) {{
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.when_first_row().assert_zero(local.state - local.init_state);
        builder.when_transition().assert_zero(next.state - 2 * local.state - local.inp);
        builder.when_last_row().assert_zero(local.out - local.state);
    }}
}}

pub fn verify_openings(challenger: &mut Challenger, eval_a: u32, eval_b: u32, expected: u32) -> bool {{
    challenger.observe(eval_a);
    let alpha = challenger.sample();
    let combined = eval_a + alpha * eval_b;
    combined == expected
}}
""",
        "fixed_inputs": {
            "init_state_r0": 1, "init_state_r1": 1, "init_state_r2": 1, "init_state_r3": 1,
            "inp_r0": 3, "inp_r1": 4, "inp_r2": 5, "inp_r3": 0,
        },
        "declared_public_inputs": ["init_state_r0", "inp_r0", "inp_r1", "inp_r2"],
        "target_signals": ["out_r3", "state_r0", "state_r1", "state_r2", "state_r3"],
        "honest_witness": {
            "state_r0": 1, "state_r1": 5, "state_r2": 14, "state_r3": 33,
            "inp_r0": 3, "inp_r1": 4, "inp_r2": 5, "inp_r3": 0,
            "init_state_r0": 1, "init_state_r1": 1, "init_state_r2": 1, "init_state_r3": 1,
            "out_r0": 0, "out_r1": 0, "out_r2": 0, "out_r3": 33,
        },
        "baseline_circomspect": "N/A",
        "baseline_circomspect_note": "Circom-only tool.",
        "baseline_picus": "N/A",
        "baseline_picus_note": "PLDI 2023 Picus is Circom-only.",
        "baseline_picus_llzk": "MISS",
        "baseline_picus_llzk_note": "Circuit/AIR determinism tools verify eval() only and miss verifier/Fiat-Shamir transcript omissions.",
    })

    # --- CLASS B SAFE FIXED CONTROLS (4) ---

    # B-S1: Safe fixed is_real accumulator WITH assert_bool(is_real) (Fixes B-V1)
    cases.append({
        "internal_id": "B-S1",
        "circuit_class": "B_Plonky3_SP1_AIR",
        "is_vulnerable": False,
        "bug_family": "safe_control_air_is_real_bool",
        "historical_source": "Safe fixed control: Plonky3/SP1 active-row accumulator with assert_bool(is_real)",
        "field": "BabyBear",
        "prime": P_BABYBEAR,
        "format": "plonky3_air",
        "trace_rows": 4,
        "rust_body": """
pub struct {NAME};

impl<AB: AirBuilder> Air<AB> for {NAME} {{
    // cols: is_real, val, cnt, acc, target_cnt
    fn eval(&self, builder: &mut AB) {{
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.assert_bool(local.is_real);
        builder.when_first_row().assert_zero(local.acc);
        builder.when_first_row().assert_zero(local.cnt);

        builder.when_transition().assert_zero((1 - local.is_real) * next.is_real);
        builder.when_transition().assert_zero(next.cnt - local.cnt - local.is_real);
        builder.when_transition().assert_zero(next.acc - local.acc - local.is_real * local.val);

        builder.when_last_row().assert_zero(local.cnt - local.target_cnt);
    }}
}}
""",
        "fixed_inputs": {
            "val_r0": 10, "val_r1": 20, "val_r2": 30, "val_r3": 0,
            "target_cnt_r0": 2, "target_cnt_r1": 2, "target_cnt_r2": 2, "target_cnt_r3": 2,
        },
        "declared_public_inputs": ["val_r0", "val_r1", "val_r2", "target_cnt_r3"],
        "target_signals": ["acc_r3", "is_real_r0", "is_real_r1"],
        "honest_witness": {
            "is_real_r0": 1, "is_real_r1": 1, "is_real_r2": 0, "is_real_r3": 0,
            "val_r0": 10, "val_r1": 20, "val_r2": 30, "val_r3": 0,
            "cnt_r0": 0, "cnt_r1": 1, "cnt_r2": 2, "cnt_r3": 2,
            "acc_r0": 0, "acc_r1": 10, "acc_r2": 30, "acc_r3": 30,
            "target_cnt_r0": 2, "target_cnt_r1": 2, "target_cnt_r2": 2, "target_cnt_r3": 2,
        },
        "baseline_circomspect": "N/A",
        "baseline_circomspect_note": "Circom-only tool.",
        "baseline_picus": "N/A",
        "baseline_picus_note": "PLDI 2023 Picus is Circom-only.",
        "baseline_picus_llzk": "VERIFIED_SAFE",
    })

    # B-S2: Safe fixed monotonic clock WITH 4-bit range check on diff (Fixes B-V6)
    cases.append({
        "internal_id": "B-S2",
        "circuit_class": "B_Plonky3_SP1_AIR",
        "is_vulnerable": False,
        "bug_family": "safe_control_air_monotonic_clk",
        "historical_source": "Safe fixed control: KoalaBear monotonic timestamp AIR with 4-bit diff range check",
        "field": "KoalaBear",
        "prime": P_KOALABEAR,
        "format": "plonky3_air",
        "trace_rows": 4,
        "rust_body": """
pub struct {NAME};

impl<AB: AirBuilder> Air<AB> for {NAME} {{
    // cols: clk, b0, b1, b2, b3, start_clk, end_clk
    fn eval(&self, builder: &mut AB) {{
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.assert_bool(local.b0);
        builder.assert_bool(local.b1);
        builder.assert_bool(local.b2);
        builder.assert_bool(local.b3);

        builder.when_first_row().assert_zero(local.clk - local.start_clk);
        builder.when_last_row().assert_zero(local.clk - local.end_clk);
        builder.when_transition().assert_zero(
            next.clk - local.clk - 1 - local.b0 - 2 * local.b1 - 4 * local.b2 - 8 * local.b3
        );
    }}
}}
""",
        "fixed_inputs": {
            "start_clk_r0": 100, "start_clk_r1": 100, "start_clk_r2": 100, "start_clk_r3": 100,
            "end_clk_r0": 103, "end_clk_r1": 103, "end_clk_r2": 103, "end_clk_r3": 103,
        },
        "declared_public_inputs": ["start_clk_r0", "end_clk_r3"],
        "target_signals": ["clk_r1", "clk_r2"],
        "honest_witness": {
            "clk_r0": 100, "clk_r1": 101, "clk_r2": 102, "clk_r3": 103,
            "b0_r0": 0, "b0_r1": 0, "b0_r2": 0, "b0_r3": 0,
            "b1_r0": 0, "b1_r1": 0, "b1_r2": 0, "b1_r3": 0,
            "b2_r0": 0, "b2_r1": 0, "b2_r2": 0, "b2_r3": 0,
            "b3_r0": 0, "b3_r1": 0, "b3_r2": 0, "b3_r3": 0,
            "start_clk_r0": 100, "start_clk_r1": 100, "start_clk_r2": 100, "start_clk_r3": 100,
            "end_clk_r0": 103, "end_clk_r1": 103, "end_clk_r2": 103, "end_clk_r3": 103,
        },
        "baseline_circomspect": "N/A",
        "baseline_circomspect_note": "Circom-only tool.",
        "baseline_picus": "N/A",
        "baseline_picus_note": "PLDI 2023 Picus is Circom-only.",
        "baseline_picus_llzk": "VERIFIED_SAFE",
    })

    # B-S3: Safe fixed LogUp range check WITH send_mult == is_real (Fixes B-V7)
    cases.append({
        "internal_id": "B-S3",
        "circuit_class": "B_Plonky3_SP1_AIR",
        "is_vulnerable": False,
        "bug_family": "safe_control_logup_mult",
        "historical_source": "Safe fixed control: BabyBear LogUp range check binding send_mult == is_real",
        "field": "BabyBear",
        "prime": P_BABYBEAR,
        "format": "plonky3_air",
        "trace_rows": 4,
        "rust_body": """
pub struct {NAME};

impl<AB: AirBuilder> Air<AB> for {NAME} {{
    // cols: is_real, x, send_mult, tbl_val, recv_mult
    fn eval(&self, builder: &mut AB) {{
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.assert_bool(local.is_real);
        builder.assert_zero(local.is_real * (local.x - 2) * (local.x - 999));
        builder.assert_zero(local.send_mult - local.is_real);
        builder.when_transition().assert_zero(local.is_real * next.is_real * (next.x - local.x));

        builder.send("range_bus", [local.x], local.send_mult);
        builder.receive("range_bus", [local.tbl_val], local.recv_mult);
    }}
}}
""",
        "fixed_inputs": {
            "is_real_r0": 1, "is_real_r1": 1, "is_real_r2": 0, "is_real_r3": 0,
            "tbl_val_r0": 0, "tbl_val_r1": 1, "tbl_val_r2": 2, "tbl_val_r3": 3,
        },
        "declared_public_inputs": ["is_real_r0", "is_real_r1", "tbl_val_r0", "tbl_val_r1", "tbl_val_r2", "tbl_val_r3"],
        "target_signals": ["x_r0", "x_r1"],
        "honest_witness": {
            "is_real_r0": 1, "is_real_r1": 1, "is_real_r2": 0, "is_real_r3": 0,
            "x_r0": 2, "x_r1": 2, "x_r2": 0, "x_r3": 0,
            "send_mult_r0": 1, "send_mult_r1": 1, "send_mult_r2": 0, "send_mult_r3": 0,
            "tbl_val_r0": 0, "tbl_val_r1": 1, "tbl_val_r2": 2, "tbl_val_r3": 3,
            "recv_mult_r0": 0, "recv_mult_r1": 0, "recv_mult_r2": 2, "recv_mult_r3": 0,
        },
        "baseline_circomspect": "N/A",
        "baseline_circomspect_note": "Circom-only tool.",
        "baseline_picus": "N/A",
        "baseline_picus_note": "PLDI 2023 Picus is Circom-only.",
        "baseline_picus_llzk": "VERIFIED_SAFE",
    })

    # B-S4: Safe fixed tagged LogUp bus + complete selector gates (Fixes B-V8 + B-V9)
    cases.append({
        "internal_id": "B-S4",
        "circuit_class": "B_Plonky3_SP1_AIR",
        "is_vulnerable": False,
        "bug_family": "safe_control_tagged_bus_and_gates",
        "historical_source": "Safe fixed control: KoalaBear tagged LogUp bus + complete s_add/s_mul selector gates",
        "field": "KoalaBear",
        "prime": P_KOALABEAR,
        "format": "plonky3_air",
        "trace_rows": 4,
        "rust_body": """
pub struct {NAME};

impl<AB: AirBuilder> Air<AB> for {NAME} {{
    // cols: is_real, s_add, s_mul, op_tag, a, b, res, tbl_tag, tbl_a, tbl_b, tbl_res, recv_mult
    fn eval(&self, builder: &mut AB) {{
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.assert_bool(local.is_real);
        builder.assert_bool(local.s_add);
        builder.assert_bool(local.s_mul);
        builder.assert_zero(local.s_add + local.s_mul - 1);
        builder.assert_zero(local.s_add * (local.a + local.b - local.res));
        builder.assert_zero(local.s_mul * (local.a * local.b - local.res));
        builder.assert_zero(local.op_tag - local.s_mul);

        builder.send("alu_bus", [local.op_tag, local.a, local.b, local.res], local.is_real);
        builder.receive("alu_bus", [local.tbl_tag, local.tbl_a, local.tbl_b, local.tbl_res], local.recv_mult);
    }}
}}
""",
        "fixed_inputs": {
            "is_real_r0": 1, "is_real_r1": 1, "is_real_r2": 0, "is_real_r3": 0,
            "s_add_r0": 1, "s_add_r1": 0, "s_add_r2": 1, "s_add_r3": 0,
            "s_mul_r0": 0, "s_mul_r1": 1, "s_mul_r2": 0, "s_mul_r3": 1,
            "op_tag_r0": 0, "op_tag_r1": 1, "op_tag_r2": 0, "op_tag_r3": 1,
            "a_r0": 2, "a_r1": 2, "a_r2": 4, "a_r3": 4,
            "b_r0": 3, "b_r1": 3, "b_r2": 5, "b_r3": 5,
            "tbl_tag_r0": 0, "tbl_tag_r1": 1, "tbl_tag_r2": 0, "tbl_tag_r3": 1,
            "tbl_a_r0": 2, "tbl_a_r1": 2, "tbl_a_r2": 4, "tbl_a_r3": 4,
            "tbl_b_r0": 3, "tbl_b_r1": 3, "tbl_b_r2": 5, "tbl_b_r3": 5,
            "tbl_res_r0": 5, "tbl_res_r1": 6, "tbl_res_r2": 9, "tbl_res_r3": 20,
        },
        "declared_public_inputs": ["op_tag_r0", "op_tag_r1", "a_r0", "a_r1", "b_r0", "b_r1"],
        "target_signals": ["res_r0", "res_r1", "res_r2", "res_r3"],
        "honest_witness": {
            "is_real_r0": 1, "is_real_r1": 1, "is_real_r2": 0, "is_real_r3": 0,
            "s_add_r0": 1, "s_add_r1": 0, "s_add_r2": 1, "s_add_r3": 0,
            "s_mul_r0": 0, "s_mul_r1": 1, "s_mul_r2": 0, "s_mul_r3": 1,
            "op_tag_r0": 0, "op_tag_r1": 1, "op_tag_r2": 0, "op_tag_r3": 1,
            "a_r0": 2, "a_r1": 2, "a_r2": 4, "a_r3": 4,
            "b_r0": 3, "b_r1": 3, "b_r2": 5, "b_r3": 5,
            "res_r0": 5, "res_r1": 6, "res_r2": 9, "res_r3": 20,
            "tbl_tag_r0": 0, "tbl_tag_r1": 1, "tbl_tag_r2": 0, "tbl_tag_r3": 1,
            "tbl_a_r0": 2, "tbl_a_r1": 2, "tbl_a_r2": 4, "tbl_a_r3": 4,
            "tbl_b_r0": 3, "tbl_b_r1": 3, "tbl_b_r2": 5, "tbl_b_r3": 5,
            "tbl_res_r0": 5, "tbl_res_r1": 6, "tbl_res_r2": 9, "tbl_res_r3": 20,
            "recv_mult_r0": 1, "recv_mult_r1": 1, "recv_mult_r2": 0, "recv_mult_r3": 0,
        },
        "baseline_circomspect": "N/A",
        "baseline_circomspect_note": "Circom-only tool.",
        "baseline_picus": "N/A",
        "baseline_picus_note": "PLDI 2023 Picus is Circom-only.",
        "baseline_picus_llzk": "VERIFIED_SAFE",
    })

    return cases


def main() -> None:
    BLIND_DIR.mkdir(parents=True, exist_ok=True)
    # Clean any previous blind files to ensure deterministic frozen state
    for old in BLIND_DIR.iterdir():
        if old.is_file():
            old.unlink()

    raw_cases = build_raw_cases()
    assert len(raw_cases) == 28, f"Expected 28 cases, got {len(raw_cases)}"

    # Deterministic blind shuffle so case numbering leaks neither class nor label
    rng = random.Random(20261204)
    perm = list(range(len(raw_cases)))
    rng.shuffle(perm)

    manifest_entries: List[Dict[str, Any]] = []
    blind_index: List[str] = []

    for idx, orig_idx in enumerate(perm, start=1):
        c = raw_cases[orig_idx]
        case_id = f"case_{idx:02d}"
        blind_index.append(case_id)

        if c["format"] == "circom":
            ext = "circom"
            mod_name = f"Circuit{idx:02d}"
            raw_src = "pragma circom 2.1.0;\n" + c["circom_body"].format(NAME=mod_name).strip() + "\n"
            src_lines = [ln for ln in raw_src.splitlines() if not ln.strip().startswith("//")]
            src_text = "\n".join(src_lines) + "\n"
        else:
            ext = "rs"
            mod_name = f"ChipAir{idx:02d}"
            raw_src = c["rust_body"].format(NAME=mod_name).strip() + "\n"
            # Preserve only neutral column declaration marker `// cols:`? No, even cleaner:
            # convert column list to an actual Rust struct definition so ZERO comments exist!
            cols_line = [ln for ln in raw_src.splitlines() if "// cols:" in ln][0]
            cols = [x.strip() for x in cols_line.split("// cols:")[1].split(",")]
            struct_def = f"pub struct {mod_name}Cols<T> {{\n" + "".join(
                f"    pub {col}: T,\n" for col in cols
            ) + "}\n\n"
            body_lines = [ln for ln in raw_src.splitlines() if not ln.strip().startswith("//")]
            src_text = struct_def + "\n".join(body_lines) + "\n"

        src_path = BLIND_DIR / f"{case_id}.{ext}"
        src_path.write_text(src_text, encoding="utf-8")
        src_sha256 = hashlib.sha256(src_text.encode("utf-8")).hexdigest()

        meta: Dict[str, Any] = {
            "case_id": case_id,
            "format": c["format"],
            "source_file": f"{case_id}.{ext}",
            "field": c["field"],
            "prime": str(c["prime"]),
            "fixed_inputs": {k: str(v) for k, v in c["fixed_inputs"].items()},
            "declared_public_inputs": list(c["declared_public_inputs"]),
            "target_signals": list(c["target_signals"]),
            "honest_witness": {k: str(v) for k, v in c["honest_witness"].items()},
        }
        if "trace_rows" in c:
            meta["trace_rows"] = c["trace_rows"]

        meta_path = BLIND_DIR / f"{case_id}.meta.json"
        meta_text = json.dumps(meta, indent=2, sort_keys=True) + "\n"
        meta_path.write_text(meta_text, encoding="utf-8")

        manifest_entries.append({
            "case_id": case_id,
            "internal_id": c["internal_id"],
            "circuit_class": c["circuit_class"],
            "is_vulnerable": c["is_vulnerable"],
            "bug_family": c["bug_family"],
            "historical_source": c["historical_source"],
            "field": c["field"],
            "source_file": f"{case_id}.{ext}",
            "source_sha256": src_sha256,
            "baseline_circomspect": c["baseline_circomspect"],
            "baseline_circomspect_note": c["baseline_circomspect_note"],
            "baseline_picus": c["baseline_picus"],
            "baseline_picus_note": c["baseline_picus_note"],
            "baseline_picus_llzk": c.get("baseline_picus_llzk", "N/A"),
            "baseline_picus_llzk_note": c.get("baseline_picus_llzk_note", ""),
        })

    # Write blind index (only neutral case_ids)
    (BLIND_DIR / "blind_index.json").write_text(
        json.dumps({"cases": blind_index}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Write sealed ground-truth manifest (NEVER read by auditor!)
    manifest = {
        "corpus_version": "n10_t2_frozen_v1",
        "total_cases": len(manifest_entries),
        "vulnerable_count": sum(1 for e in manifest_entries if e["is_vulnerable"]),
        "safe_control_count": sum(1 for e in manifest_entries if not e["is_vulnerable"]),
        "class_a_vulnerable": sum(
            1 for e in manifest_entries if e["circuit_class"] == "A_Circom_R1CS" and e["is_vulnerable"]
        ),
        "class_a_safe": sum(
            1 for e in manifest_entries if e["circuit_class"] == "A_Circom_R1CS" and not e["is_vulnerable"]
        ),
        "class_b_vulnerable": sum(
            1 for e in manifest_entries if e["circuit_class"] == "B_Plonky3_SP1_AIR" and e["is_vulnerable"]
        ),
        "class_b_safe": sum(
            1 for e in manifest_entries if e["circuit_class"] == "B_Plonky3_SP1_AIR" and not e["is_vulnerable"]
        ),
        "entries": manifest_entries,
    }
    (CORPUS_DIR / "ground_truth_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        f"Built frozen blind corpus: {manifest['total_cases']} cases "
        f"(Class A: {manifest['class_a_vulnerable']} vuln + {manifest['class_a_safe']} safe; "
        f"Class B: {manifest['class_b_vulnerable']} vuln + {manifest['class_b_safe']} safe)."
    )


if __name__ == "__main__":
    main()
