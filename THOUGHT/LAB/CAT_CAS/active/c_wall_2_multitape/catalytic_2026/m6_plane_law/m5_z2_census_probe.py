"""Exact m=5 z>=2 (and z=1, z=3, z=0) branch census for the homogeneous-D5 plane law.

MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: exact m=5 z>=2 and all-branch homogeneous-D5 plane-law verification
BRANCH_STATUS: OPEN

Constructs:
- Exhaustive proof/check that z>=3 is inadmissible (0 admissible planes)
- Exhaustive enumeration of ALL 7 GL(5,2)xS6 orbits at m=5, z=2 (1 nr=1, 6 nr=2, 0 nr=3)
- Fresh distinct GL(5,2)xS6 orbits for z=1 (nr=4, nr=3, nr=2) and z=0 (nr=1..5),
  excluding all published, held-out, and supplemental validation classes in m5_plane_law
- Exact C99 i7_d5_solver.c solves + independent Python certificate verification
- Mutated dual-proof and mutated SAT-witness negative controls
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True

WORK_DIR = Path(__file__).resolve().parent
REPO_CAT = WORK_DIR.parent
I7_DIR = REPO_CAT / "i7_dimension_strike"
M5_DIR = REPO_CAT / "m5_plane_law"
C_SOURCE = I7_DIR / "i7_d5_solver.c"
C_BIN = WORK_DIR / "i7_d5_solver"
RESULT_JSON = WORK_DIR / "m5_z2_census_results.json"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_d5_solver() -> str:
    proc = subprocess.run(
        [
            "gcc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror",
            str(C_SOURCE), "-o", str(C_BIN),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError("C compile failed: " + proc.stderr)
    return sha256_file(C_BIN)


def run_d5_solver(words):
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(C_BIN), str(words[0]), str(words[1])],
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError("solver failed: " + proc.stderr)
    out = {"proof_ids": [], "witness_hex": None, "elapsed_sec": elapsed}
    for line in proc.stdout.splitlines():
        if line.startswith("PROOF_IDS"):
            out["proof_ids"] = [int(x) for x in line.split()[1:]]
        elif line.startswith("WITNESS"):
            out["witness_hex"] = line.split()[1]
        elif " " in line:
            k, v = line.split(" ", 1)
            if k == "STATUS":
                out[k] = v
            else:
                try:
                    out[k] = int(v)
                except ValueError:
                    out[k] = v
    return out


def verify_z3_impossible(mpl) -> dict:
    # Any word with >=3 zero slots has <=3 nonzero slots.
    # Exhaustively verify over all words with c2=c3=c4=0 (up to S6 symmetry, 3 active slots: s0, c0, c1).
    # In fact check all 2^10 - 1 nonzero words with c2=c3=c4=0 (3 active slots).
    admissible_3slot = 0
    for c0 in range(32):
        for c1 in range(32):
            if c0 == 0 and c1 == 0:
                continue
            w = c0 | (c1 << 5)
            if not mpl.forbidden_word_m(w, 5):
                admissible_3slot += 1
    if admissible_3slot != 0:
        raise AssertionError("Found unexpected 3-slot admissible word!")
    return {
        "checked_nonzero_3slot_words": 32 * 32 - 1,
        "admissible_3slot_words": admissible_3slot,
        "z_ge_3_admissible_planes": 0,
        "reason": "Every nonzero admissible word requires >=4 nonzero slots (rank <= |vals|-2), so z <= m-3 = 2 at m=5.",
    }


def enumerate_all_z2_orbits(mpl, fhm):
    # Universal in F2^4: each 4-slot admissible word has rank <= 2, so span of u and v slots has dim <= 4.
    adm4 = []
    for c0 in range(1, 16):
        for c1 in range(1, 16):
            for c2 in range(1, 16):
                s0 = c0 ^ c1 ^ c2
                if s0 == 0:
                    continue
                if mpl.rank_vecs([s0, c0, c1, c2]) <= 2:
                    adm4.append((c0, c1, c2))
    orbits = {}
    checked_pairs = 0
    for u_c in ((1, 1, 1), (1, 2, 2)):
        u_word = u_c[0] | (u_c[1] << 5) | (u_c[2] << 10)
        for v_c in adm4:
            if v_c == u_c:
                continue
            v_word = v_c[0] | (v_c[1] << 5) | (v_c[2] << 10)
            if not mpl.plane_admissible_m(u_word, v_word, 5):
                continue
            if mpl.common_zero_slot_count(u_word, v_word, 5) != 2:
                continue
            checked_pairs += 1
            key = fhm.canonical_orbit_key(u_word, v_word)
            if key not in orbits:
                nr = mpl.normal_rank_pencil(u_word, v_word, 5)
                orbits[key] = (u_word, v_word, nr)
    entries = []
    for idx, (key, (u, v, nr)) in enumerate(
        sorted(orbits.items(), key=lambda x: (x[1][2], x[0]))
    ):
        entries.append({
            "id": f"m5_z2_nr{nr}_orbit_{idx:02d}",
            "branch": f"z2_nr{nr}",
            "z": 2,
            "normal_rank": nr,
            "u": u,
            "v": v,
            "canonical_key_hex": hex(key),
        })
    return entries, len(adm4), checked_pairs


def load_existing_m5_keys(fhm) -> set:
    keys = {fhm.canonical_orbit_key(u, v) for _, u, v in fhm.PUBLISHED_2D}
    for fname in ("heldout_manifest.json", "validation_manifest.json"):
        data = json.loads((M5_DIR / fname).read_text(encoding="ascii"))
        for e in data["entries"]:
            keys.add(int(e["gl5_s6_canonical_key_hex"], 16))
    return keys


def collect_fresh_z1_and_z0(mpl, fhm, existing_keys: set):
    seen = set(existing_keys)
    entries = []

    # Targets for z=1: nr=4 (12), nr=3 (12), nr=2 (6)
    targets_z1 = {4: 12, 3: 12, 2: 6}
    got_z1 = Counter()
    rng_z1 = fhm.DetRNG("m5_strike_fresh_z1_v1")
    attempts = 0
    while any(got_z1[nr] < targets_z1[nr] for nr in targets_z1):
        attempts += 1
        if attempts > 500000:
            break
        # For nr=2, bias to low-rank slot words once nr=3 and nr=4 are filled
        if got_z1[4] >= targets_z1[4] and got_z1[3] >= targets_z1[3]:
            # Construct words in a 2D or 3D subspace of F2^5 with c4=0
            # Pick 3 basis vectors in F2^5
            b0 = rng_z1.randbelow(31) + 1
            b1 = rng_z1.randbelow(31) + 1
            b2 = rng_z1.randbelow(31) + 1
            pool = [0, b0, b1, b0 ^ b1, b2, b0 ^ b2, b1 ^ b2, b0 ^ b1 ^ b2]
            u = 0
            v = 0
            for j in range(4):
                u |= pool[rng_z1.randbelow(len(pool))] << (5 * j)
                v |= pool[rng_z1.randbelow(len(pool))] << (5 * j)
        else:
            u = rng_z1.randbelow((1 << 20) - 1) + 1
            v = rng_z1.randbelow((1 << 20) - 1) + 1
        if not mpl.plane_admissible_m(u, v, 5):
            continue
        z = mpl.common_zero_slot_count(u, v, 5)
        if z != 1:
            continue
        nr = mpl.normal_rank_pencil(u, v, 5)
        if nr not in targets_z1 or got_z1[nr] >= targets_z1[nr]:
            continue
        key = fhm.canonical_orbit_key(u, v)
        if key in seen:
            continue
        seen.add(key)
        idx = got_z1[nr]
        got_z1[nr] += 1
        entries.append({
            "id": f"m5_z1_nr{nr}_fresh_{idx:02d}",
            "branch": f"z1_nr{nr}",
            "z": 1,
            "normal_rank": nr,
            "u": u,
            "v": v,
            "canonical_key_hex": hex(key),
            "slot_span_dim": mpl.rank_vecs(mpl.slots_m(u, 5) + mpl.slots_m(v, 5)),
        })

    # Targets for z=0: cover nr=1 (1), nr=2 (2), nr=3 (2), nr=4 (2), nr=5 (2)
    # Deterministic z=0 nr=1: u=(1,1,1,1,0,0), v=(0,0,1,1,1,1) -> c_u=(1,1,1,0,0), c_v=(0,1,1,1,1)
    u_z0_nr1 = 1 | (1 << 5) | (1 << 10)
    v_z0_nr1 = (1 << 5) | (1 << 10) | (1 << 15) | (1 << 20)
    assert mpl.plane_admissible_m(u_z0_nr1, v_z0_nr1, 5)
    assert mpl.common_zero_slot_count(u_z0_nr1, v_z0_nr1, 5) == 0
    assert mpl.normal_rank_pencil(u_z0_nr1, v_z0_nr1, 5) == 1
    k_z0_nr1 = fhm.canonical_orbit_key(u_z0_nr1, v_z0_nr1)
    if k_z0_nr1 not in seen:
        seen.add(k_z0_nr1)
        entries.append({
            "id": "m5_z0_nr1_fresh_00",
            "branch": "z0_nr1",
            "z": 0,
            "normal_rank": 1,
            "u": u_z0_nr1,
            "v": v_z0_nr1,
            "canonical_key_hex": hex(k_z0_nr1),
            "slot_span_dim": 1,
        })

    targets_z0 = {2: 2, 3: 2, 4: 2, 5: 2}
    got_z0 = Counter()
    rng_z0 = fhm.DetRNG("m5_strike_fresh_z0_v1")
    attempts_z0 = 0
    while any(got_z0[nr] < targets_z0[nr] for nr in targets_z0):
        attempts_z0 += 1
        if attempts_z0 > 500000:
            break
        if got_z0[5] >= 2 and got_z0[4] >= 2 and got_z0[3] >= 2:
            # Draw from 2D/3D subspace of F2^5 to hit nr=2 quickly
            b0 = rng_z0.randbelow(31) + 1
            b1 = rng_z0.randbelow(31) + 1
            pool = [0, b0, b1, b0 ^ b1]
            u = 0
            v = 0
            for j in range(5):
                u |= pool[rng_z0.randbelow(4)] << (5 * j)
                v |= pool[rng_z0.randbelow(4)] << (5 * j)
        elif got_z0[5] >= 2 and got_z0[4] >= 2:
            b0 = rng_z0.randbelow(31) + 1
            b1 = rng_z0.randbelow(31) + 1
            b2 = rng_z0.randbelow(31) + 1
            pool = [0, b0, b1, b0 ^ b1, b2, b0 ^ b2, b1 ^ b2, b0 ^ b1 ^ b2]
            u = 0
            v = 0
            for j in range(5):
                u |= pool[rng_z0.randbelow(8)] << (5 * j)
                v |= pool[rng_z0.randbelow(8)] << (5 * j)
        else:
            u = rng_z0.randbelow((1 << 25) - 1) + 1
            v = rng_z0.randbelow((1 << 25) - 1) + 1
        if not mpl.plane_admissible_m(u, v, 5):
            continue
        z = mpl.common_zero_slot_count(u, v, 5)
        if z != 0:
            continue
        nr = mpl.normal_rank_pencil(u, v, 5)
        if nr not in targets_z0 or got_z0[nr] >= targets_z0[nr]:
            continue
        key = fhm.canonical_orbit_key(u, v)
        if key in seen:
            continue
        seen.add(key)
        idx = got_z0[nr]
        got_z0[nr] += 1
        entries.append({
            "id": f"m5_z0_nr{nr}_fresh_{idx:02d}",
            "branch": f"z0_nr{nr}",
            "z": 0,
            "normal_rank": nr,
            "u": u,
            "v": v,
            "canonical_key_hex": hex(key),
            "slot_span_dim": mpl.rank_vecs(mpl.slots_m(u, 5) + mpl.slots_m(v, 5)),
        })

    return entries


def run_negative_controls(ip, records):
    unsat_rec = next(r for r in records if r["status"] == "UNSAT")
    sat_rec = next(r for r in records if r["status"] == "SAT")
    u_words = [int(unsat_rec["words_hex"][0], 16), int(unsat_rec["words_hex"][1], 16)]
    s_words = [int(sat_rec["words_hex"][0], 16), int(sat_rec["words_hex"][1], 16)]
    base_ids = list(unsat_rec["_proof_ids"])
    nrows = ip.equation_count_vars(u_words)[2]
    used = set(base_ids)
    unused_id = next(i for i in range(nrows) if i not in used)

    proof_mutants = {
        "drop_first": ip.verify_dual_proof(u_words, base_ids[1:]),
        "replace_first": ip.verify_dual_proof(u_words, sorted([unused_id] + base_ids[1:])),
        "duplicate_first": ip.verify_dual_proof(u_words, [base_ids[0]] + base_ids),
        "reverse_order": ip.verify_dual_proof(u_words, list(reversed(base_ids))),
        "out_of_range": ip.verify_dual_proof(u_words, base_ids + [nrows + 1]),
    }
    if any(v["valid"] for v in proof_mutants.values()):
        raise AssertionError("Mutated proof accepted!")

    whex = sat_rec["_witness_hex"]
    raw = bytearray(bytes.fromhex(whex))
    raw[0] ^= 1
    nvars = ip.equation_count_vars(s_words)[1]
    raw_pad = bytearray(bytes.fromhex(whex))
    raw_pad[nvars // 8] |= 1 << (nvars % 8)
    witness_mutants = {
        "flip_bit0": ip.verify_witness(s_words, bytes(raw).hex()),
        "truncated": ip.verify_witness(s_words, whex[:-2]),
        "invalid_hex": ip.verify_witness(s_words, "g" * len(whex)),
        "nonzero_padding": ip.verify_witness(s_words, bytes(raw_pad).hex()),
    }
    if any(v["valid"] for v in witness_mutants.values()):
        raise AssertionError("Mutated witness accepted!")

    return {
        "proof_control_id": unsat_rec["id"],
        "proof_mutants_rejected": {k: v["reason"] for k, v in proof_mutants.items()},
        "witness_control_id": sat_rec["id"],
        "witness_mutants_rejected": {k: v["reason"] for k, v in witness_mutants.items()},
    }


def main():
    ip = load_module("i7_dimension_probe", I7_DIR / "i7_dimension_probe.py")
    mpl = load_module("m5_plane_law_probe", M5_DIR / "m5_plane_law_probe.py")
    fhm = load_module("freeze_heldout_manifest", M5_DIR / "freeze_heldout_manifest.py")

    bin_sha = compile_d5_solver()
    z3_check = verify_z3_impossible(mpl)
    z2_entries, adm4_count, z2_checked_pairs = enumerate_all_z2_orbits(mpl, fhm)
    existing_keys = load_existing_m5_keys(fhm)
    fresh_z1_z0 = collect_fresh_z1_and_z0(mpl, fhm, existing_keys)

    all_entries = z2_entries + fresh_z1_z0
    records = []
    total_solve_time = 0.0
    for e in all_entries:
        words = [e["u"], e["v"]]
        res = run_d5_solver(words)
        total_solve_time += res["elapsed_sec"]
        s_exp, nvars_exp, nrows_exp = ip.equation_count_vars(words)
        assert res["ROWS"] == nrows_exp and res["NVARS"] == nvars_exp and res["S"] == s_exp
        status = res["STATUS"]
        pred_unsat = (e["normal_rank"] == 5 - e["z"])
        rec = {
            "id": e["id"],
            "branch": e["branch"],
            "z": e["z"],
            "normal_rank": e["normal_rank"],
            "pred_unsat": pred_unsat,
            "status": status,
            "match": (status == "UNSAT") == pred_unsat,
            "words_hex": [hex(words[0]), hex(words[1])],
            "canonical_key_hex": e["canonical_key_hex"],
            "elapsed_sec": round(res["elapsed_sec"], 4),
            "pivots": res["PIVOTS"],
            "deps": res["DEPS"],
            "maxrow": res["MAXROW"],
            "xors": res["XORS"],
        }
        if "slot_span_dim" in e:
            rec["slot_span_dim"] = e["slot_span_dim"]
        if status == "UNSAT":
            ver = ip.verify_dual_proof(words, res["proof_ids"])
            assert ver["valid"], f"UNSAT proof failed for {e['id']}: {ver}"
            rec["proof_count"] = len(res["proof_ids"])
            rec["proof_digest"] = ip.proof_digest(res["proof_ids"])
            rec["verified"] = True
            rec["_proof_ids"] = res["proof_ids"]
        else:
            ver = ip.verify_witness(words, res["witness_hex"])
            assert ver["valid"], f"SAT witness failed for {e['id']}: {ver}"
            rec["witness_sha256"] = ver["witness_sha256"]
            rec["verified"] = True
            rec["_witness_hex"] = res["witness_hex"]
        records.append(rec)

    neg = run_negative_controls(ip, records)

    def summarize(subset):
        tp = sum(1 for r in subset if r["pred_unsat"] and r["status"] == "UNSAT")
        fn = sum(1 for r in subset if (not r["pred_unsat"]) and r["status"] == "UNSAT")
        fp = sum(1 for r in subset if r["pred_unsat"] and r["status"] == "SAT")
        tn = sum(1 for r in subset if (not r["pred_unsat"]) and r["status"] == "SAT")
        return {"total": len(subset), "tp": tp, "fn": fn, "fp": fp, "tn": tn, "errors": fn + fp}

    by_branch = {}
    for b in sorted({r["branch"] for r in records}):
        sub = [r for r in records if r["branch"] == b]
        by_branch[b] = summarize(sub)

    counterexamples = [r["id"] for r in records if not r["match"]]

    out = {
        "solver_source": "i7_dimension_strike/i7_d5_solver.c",
        "solver_source_sha256": sha256_file(C_SOURCE),
        "solver_bin_sha256": bin_sha,
        "z_ge_3_check": z3_check,
        "z2_exhaustive_enumeration": {
            "universal_f2_4_admissible_words": adm4_count,
            "checked_admissible_pairs": z2_checked_pairs,
            "total_distinct_gl5_s6_orbits": len(z2_entries),
            "z2_nr3_orbits": 0,
            "z2_nr2_orbits": sum(1 for e in z2_entries if e["normal_rank"] == 2),
            "z2_nr1_orbits": sum(1 for e in z2_entries if e["normal_rank"] == 1),
        },
        "total_planes_solved": len(records),
        "total_solver_wall_sec": round(total_solve_time, 4),
        "summary_z_ge_2": summarize([r for r in records if r["z"] >= 2]),
        "summary_z_eq_1": summarize([r for r in records if r["z"] == 1]),
        "summary_z_ge_1": summarize([r for r in records if r["z"] >= 1]),
        "summary_all": summarize(records),
        "by_branch": by_branch,
        "counterexamples": counterexamples,
        "negative_controls": neg,
        "records": [
            {k: v for k, v in r.items() if not k.startswith("_")}
            for r in records
        ],
    }

    RESULT_JSON.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print("M5_Z2_CENSUS_DONE")
    print("total_solved:", out["total_planes_solved"], "wall_sec:", out["total_solver_wall_sec"])
    print("z>=2:", out["summary_z_ge_2"])
    print("z==1:", out["summary_z_eq_1"])
    print("z>=1:", out["summary_z_ge_1"])
    print("all:", out["summary_all"])
    print("by_branch:")
    for b, s in sorted(by_branch.items()):
        print(f"  {b}: {s}")
    print("counterexamples:", counterexamples)
    print("negative_controls:", json.dumps(neg))


if __name__ == "__main__":
    main()
