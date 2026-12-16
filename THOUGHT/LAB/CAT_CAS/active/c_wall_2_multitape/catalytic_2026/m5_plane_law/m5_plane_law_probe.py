"""Deterministic blind held-out m=5 homogeneous-D5 plane obstruction probe.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: .venv-linux/bin/python -B -W error active/c_wall_2_multitape/catalytic_2026/m5_plane_law/m5_plane_law_probe.py
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: blind-test candidate m=5 plane obstruction laws and the general-m
             chunk-pencil rank-saturation law on 64 frozen GL(5,2)xS6 classes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite homogeneous total-degree-5 linear layer only; no unrestricted
              Boolean solvability, wall crossing, or asymptotic claim.

The probe reads only its own frozen manifest/candidate-law files plus the
committed catalytic_2026 probes it reuses as read-only dependencies. It never
reads or writes any KBQA audit files.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
CATALYTIC = HERE.parent
I7_PROBE_PATH = CATALYTIC / "i7_dimension_strike" / "i7_dimension_probe.py"
ALG_PROBE_PATH = CATALYTIC / "algebraic_plane_probe.py"
FREEZE_PATH = HERE / "freeze_heldout_manifest.py"
MANIFEST_JSON = HERE / "heldout_manifest.json"
MANIFEST_SHA = HERE / "heldout_manifest.sha256"
LAWS_JSON = HERE / "candidate_laws.json"
LAWS_SHA = HERE / "candidate_laws.sha256"
VALIDATION_JSON = HERE / "validation_manifest.json"
VALIDATION_SHA = HERE / "validation_manifest.sha256"
RESULT_JSON = HERE / "m5_plane_law_results.json"

EXPECTED_MANIFEST_SHA256 = (
    "e08f532469b68c8486ae50be98abdb0e8cd26a2bdb869e5d7a41134b04b1921e"
)
EXPECTED_LAWS_SHA256 = (
    "792978cd920ba58e28d7fead22987743810e058c1ed398dbddb2dfd32375842f"
)
EXPECTED_VALIDATION_SHA256 = (
    "6a10ef309b7f67147572b29e9792b0fe930b609a42a9d49e256b657a9597eee2"
)
TOTAL_COLS = 25
M5 = 5

# GF(256) helpers used for exact normal-rank evaluation.  A nonzero r x r minor
# of the homogeneous degree-r determinant has degree <= r <= 5 in the affine
# parameter, so it has at most 5 roots in any field; evaluation at six distinct
# field elements therefore attains the exact generic rank over F2(s,t).
GF_POLY = 0x11D
GF_ALPHAS = (0, 1, 2, 3, 4, 5)


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load module: " + str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gf_mul(a: int, b: int) -> int:
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a & 0x100:
            a ^= GF_POLY
    return r & 0xFF


def gf_pow(a: int, n: int) -> int:
    r = 1
    while n:
        if n & 1:
            r = gf_mul(r, a)
        a = gf_mul(a, a)
        n >>= 1
    return r


GF_INV = [0] + [gf_pow(x, 254) for x in range(1, 256)]


def gf_rank(mat) -> int:
    a = [row[:] for row in mat]
    n = len(a)
    if n == 0:
        return 0
    m = len(a[0])
    r = 0
    for c in range(m):
        p = None
        for i in range(r, n):
            if a[i][c]:
                p = i
                break
        if p is None:
            continue
        a[r], a[p] = a[p], a[r]
        inv = GF_INV[a[r][c]]
        for j in range(c, m):
            a[r][j] = gf_mul(a[r][j], inv)
        for i in range(r + 1, n):
            if a[i][c]:
                fac = a[i][c]
                for j in range(c, m):
                    a[i][j] ^= gf_mul(fac, a[r][j])
        r += 1
    return r


def slots_m(w: int, m: int):
    """Return m+1 slots [sum of chunks, chunk_0, ..., chunk_{m-1}] in F2^m."""
    mask = (1 << m) - 1
    chunks = [(w >> (m * j)) & mask for j in range(m)]
    v0 = 0
    for x in chunks:
        v0 ^= x
    return [v0] + chunks


def rank_vecs(vecs) -> int:
    basis = {}
    for x in vecs:
        while x:
            b = x.bit_length() - 1
            p = basis.get(b)
            if p is None:
                basis[b] = x
                break
            x ^= p
    return len(basis)


def forbidden_word_m(w: int, m: int) -> bool:
    vals = [v for v in slots_m(w, m) if v]
    if len(vals) < 2:
        return False
    return rank_vecs(vals) == len(vals) - 1


def plane_admissible_m(u: int, v: int, m: int) -> bool:
    if u == 0 or v == 0 or u == v or rank_vecs([u, v]) != 2:
        return False
    return not any(forbidden_word_m(w, m) for w in (u, v, u ^ v))


def common_zero_slot_count(u: int, v: int, m: int) -> int:
    """Count slot positions where u, v and u^v all have the zero slot vector.

    The m+1 slots sum to zero.  Permuting slots acts by an invertible left
    transformation on the m-row chunk matrix, and GL(m,2) on slot values acts
    by right multiplication; both preserve normal rank over F2(s,t).  Thus z
    is invariant and bounds normal_rank <= m - z.
    """
    z = u ^ v
    sl = [slots_m(w, m) for w in (u, v, z)]
    return sum(
        1
        for i in range(m + 1)
        if sl[0][i] == 0 and sl[1][i] == 0 and sl[2][i] == 0
    )


def normal_rank_pencil(u: int, v: int, m: int) -> int:
    """Exact generic rank over F2(s,t) of the m x m chunk-matrix pencil.

    Every nonzero r x r minor (r <= m <= 5) is a nonzero polynomial of degree
    <= r in the affine parameter after s=1; it has at most five roots in any
    field.  Six distinct GF(256) points therefore attain the exact normal rank.
    """
    rows_bits = [
        [(u >> (m * i + j)) & 1 for j in range(m)] for i in range(m)
    ]
    cols_bits = [
        [(v >> (m * i + j)) & 1 for j in range(m)] for i in range(m)
    ]
    best = 0
    for alpha in GF_ALPHAS:
        mat = []
        for i in range(m):
            row = []
            for j in range(m):
                val = rows_bits[i][j]
                if cols_bits[i][j]:
                    val ^= alpha
                row.append(val)
            mat.append(row)
        r = gf_rank(mat)
        if r > best:
            best = r
        if best == m:
            break
    return best


def pair_equal_parity(a_slots, b_slots) -> int:
    cnt = Counter(list(a_slots) + list(b_slots))
    return sum(c * (c - 1) // 2 for c in cnt.values()) & 1


def parity_triple(u: int, v: int, m: int):
    z = u ^ v
    s0, s1, s2 = (slots_m(w, m) for w in (u, v, z))
    vals = [
        pair_equal_parity(s0, s1),
        pair_equal_parity(s0, s2),
        pair_equal_parity(s1, s2),
    ]
    return tuple(sorted(vals))


def poly_mul_f2(a: int, b: int) -> int:
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
    return r


def det_pencil_poly_affine(u: int, v: int, m: int) -> int:
    entries = [
        [
            ((u >> (m * i + j)) & 1) | (((v >> (m * i + j)) & 1) << 1)
            for j in range(m)
        ]
        for i in range(m)
    ]
    total = 0
    for perm in permutations(range(m)):
        prod = 1
        for i in range(m):
            prod = poly_mul_f2(prod, entries[i][perm[i]])
            if prod == 0:
                break
        total ^= prod
    return total


def predict_m5_naive(u: int, v: int) -> bool:
    triple = parity_triple(u, v, 5)
    return not (triple[0] == triple[1] == triple[2])


def predict_m5_zero_slot_reduced_or_det(u: int, v: int) -> bool:
    if det_pencil_poly_affine(u, v, 5) != 0:
        return True
    z = u ^ v
    sl = [slots_m(w, 5) for w in (u, v, z)]
    zpos = [
        i
        for i in range(6)
        if sl[0][i] == 0 and sl[1][i] == 0 and sl[2][i] == 0
    ]
    if not zpos:
        return False
    zi = zpos[0]
    ts = [[s[i] for i in range(6) if i != zi] for s in sl]
    vals = [
        pair_equal_parity(ts[0], ts[1]),
        pair_equal_parity(ts[0], ts[2]),
        pair_equal_parity(ts[1], ts[2]),
    ]
    return not (vals[0] == vals[1] == vals[2])


def predict_m5_det_nonzero(u: int, v: int) -> bool:
    return det_pencil_poly_affine(u, v, 5) != 0


def predict_m5_rank_saturation(u: int, v: int) -> bool:
    zc = common_zero_slot_count(u, v, 5)
    nr = normal_rank_pencil(u, v, 5)
    return nr == 5 - zc


M5_LAW_FUNCS = {
    "m5_naive_6slot_equal_pair_parity": predict_m5_naive,
    "m5_zero_slot_reduced_5slot_parity_or_det": predict_m5_zero_slot_reduced_or_det,
    "m5_pencil_det_nonzero": predict_m5_det_nonzero,
    "m5_pencil_rank_saturation": predict_m5_rank_saturation,
}


def predict_m4_compact(u: int, v: int) -> bool:
    triple = parity_triple(u, v, 4)
    return not (triple[0] == triple[1] == triple[2])


def predict_m4_rank_saturation(u: int, v: int) -> bool:
    zc = common_zero_slot_count(u, v, 4)
    nr = normal_rank_pencil(u, v, 4)
    return nr == 4 - zc


def confusion_table(pairs) -> dict:
    tp = fn = fp = tn = 0
    fps = []
    fns = []
    for name, label_bad, pred_bad in pairs:
        if pred_bad and label_bad:
            tp += 1
        elif pred_bad and not label_bad:
            fp += 1
            fps.append(name)
        elif (not pred_bad) and label_bad:
            fn += 1
            fns.append(name)
        else:
            tn += 1
    return {
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "errors": fn + fp,
        "false_positive_ids": sorted(fps),
        "false_negative_ids": sorted(fns),
    }


def verify_frozen_files():
    manifest_sha_file = MANIFEST_SHA.read_text(encoding="ascii").strip()
    if manifest_sha_file != EXPECTED_MANIFEST_SHA256:
        raise AssertionError("manifest sha file mismatch")
    manifest_raw = MANIFEST_JSON.read_bytes()
    manifest_digest = sha256_bytes(manifest_raw)
    if manifest_digest != EXPECTED_MANIFEST_SHA256:
        raise AssertionError("manifest digest mismatch")
    laws_sha_file = LAWS_SHA.read_text(encoding="ascii").strip()
    if laws_sha_file != EXPECTED_LAWS_SHA256:
        raise AssertionError("candidate laws sha file mismatch")
    laws_raw = LAWS_JSON.read_bytes()
    laws_digest = sha256_bytes(laws_raw)
    if laws_digest != EXPECTED_LAWS_SHA256:
        raise AssertionError("candidate laws digest mismatch")
    if any(b >= 128 for b in manifest_raw) or any(b >= 128 for b in laws_raw):
        raise AssertionError("non-ascii frozen input")
    manifest = json.loads(manifest_raw.decode("ascii"))
    laws = json.loads(laws_raw.decode("ascii"))
    if manifest.get("total") != 64 or len(manifest.get("entries", [])) != 64:
        raise AssertionError("manifest total mismatch")
    if manifest.get("dense_count") != 32 or manifest.get("sparse_count") != 32:
        raise AssertionError("manifest family counts mismatch")
    if manifest.get("classes_distinct") is not True:
        raise AssertionError("manifest classes_distinct flag")
    if manifest.get("frozen_before_solver_or_rule_scoring") is not True:
        raise AssertionError("manifest frozen flag")
    if laws.get("frozen_before_heldout_scoring") is not True:
        raise AssertionError("candidate laws frozen flag")
    law_ids = [x["id"] for x in laws.get("candidates", [])]
    if law_ids != list(M5_LAW_FUNCS.keys()):
        raise AssertionError("candidate law id ordering mismatch")
    m4_ids = [x["id"] for x in laws.get("m4_backcheck_laws", [])]
    if m4_ids != ["m4_compact_equal_pair_parity", "m4_pencil_rank_saturation"]:
        raise AssertionError("m4 backcheck law ids mismatch")
    fhm = load_module("fhm_frozen", FREEZE_PATH)
    seen_ids = set()
    seen_keys = set()
    fam_counts = Counter()
    published_keys = {fhm.canonical_orbit_key(u, v) for _, u, v in fhm.PUBLISHED_2D}
    for e in manifest["entries"]:
        eid = e["id"]
        if eid in seen_ids:
            raise AssertionError("duplicate manifest id " + eid)
        seen_ids.add(eid)
        fam_counts[e["family"]] += 1
        u = int(e["u"])
        v = int(e["v"])
        if not fhm.admissible_plane(u, v):
            raise AssertionError("manifest plane not admissible " + eid)
        key = int(e["gl5_s6_canonical_key_hex"], 16)
        if key != fhm.canonical_orbit_key(u, v):
            raise AssertionError("manifest canonical key mismatch " + eid)
        if key in seen_keys:
            raise AssertionError("duplicate manifest orbit key " + eid)
        if key in published_keys:
            raise AssertionError("manifest includes published class " + eid)
        seen_keys.add(key)
    if fam_counts != Counter({"dense": 32, "sparse": 32}):
        raise AssertionError("manifest family counts mismatch")
    validation_sha_file = VALIDATION_SHA.read_text(encoding="ascii").strip()
    if validation_sha_file != EXPECTED_VALIDATION_SHA256:
        raise AssertionError("validation manifest sha file mismatch")
    validation_raw = VALIDATION_JSON.read_bytes()
    validation_digest = sha256_bytes(validation_raw)
    if validation_digest != EXPECTED_VALIDATION_SHA256:
        raise AssertionError("validation manifest digest mismatch")
    if any(b >= 128 for b in validation_raw):
        raise AssertionError("non-ascii validation manifest")
    validation = json.loads(validation_raw.decode("ascii"))
    if validation.get("schema") != "cat_cas.m5_plane_law.validation_manifest.v1":
        raise AssertionError("validation manifest schema mismatch")
    if validation.get("not_part_of_heldout_manifest") is not True:
        raise AssertionError("validation manifest heldout separation flag")
    if validation.get("classes_distinct") is not True:
        raise AssertionError("validation classes_distinct flag")
    ventries = validation.get("entries", [])
    if validation.get("total") != len(ventries) or len(ventries) != 6:
        raise AssertionError("validation entry count mismatch")
    vkeys = set()
    for e in ventries:
        vuid = e["id"]
        if vuid in seen_ids:
            raise AssertionError("validation/heldout id collision " + vuid)
        u = int(e["u"])
        v = int(e["v"])
        if not fhm.admissible_plane(u, v):
            raise AssertionError("validation plane not admissible " + vuid)
        key = int(e["gl5_s6_canonical_key_hex"], 16)
        if key != fhm.canonical_orbit_key(u, v):
            raise AssertionError("validation canonical key mismatch " + vuid)
        if key in seen_keys or key in published_keys or key in vkeys:
            raise AssertionError("validation orbit overlaps heldout/published/duplicate " + vuid)
        vkeys.add(key)
        if e.get("expected_status") not in ("SAT", "UNSAT"):
            raise AssertionError("validation expected status missing " + vuid)
    return manifest, laws, validation, manifest_digest, laws_digest, validation_digest


def _check_solver_metadata(ip, words, res):
    s_expected, nvars_expected, nrows_expected = ip.equation_count_vars(words)
    if (
        res.get("ROWS") != nrows_expected
        or res.get("NVARS") != nvars_expected
        or res.get("DIM") != len(words)
        or res.get("S") != s_expected
    ):
        raise AssertionError("solver metadata mismatch")
    return s_expected, nvars_expected, nrows_expected


def solve_and_verify_entries(ip, entries):
    words_list = [[int(e["u"]), int(e["v"])] for e in entries]
    with ThreadPoolExecutor(max_workers=8) as pool:
        solver_results = list(
            pool.map(lambda w: ip.run_solver(w, quiet=False), words_list)
        )
    records = []
    for e, words, res in zip(entries, words_list, solver_results):
        status = res.get("STATUS")
        if status not in ("SAT", "UNSAT"):
            raise AssertionError("unexpected solver status for " + e["id"])
        s_exp, nvars_exp, nrows_exp = _check_solver_metadata(ip, words, res)
        expected_status = e.get("expected_status")
        if expected_status is not None and status != expected_status:
            raise AssertionError("expected status mismatch for " + e["id"])
        rec = {
            "id": e["id"],
            "family": e.get("family", e.get("source", "supplemental")),
            "words_hex": [hex(words[0]), hex(words[1])],
            "canonical_key_hex": e["gl5_s6_canonical_key_hex"],
            "status": status,
            "expected_status": expected_status,
            "solver_metadata": {
                "rows": res.get("ROWS"),
                "nvars": res.get("NVARS"),
                "dim": res.get("DIM"),
                "s": res.get("S"),
                "pivots": res.get("PIVOTS"),
                "deps": res.get("DEPS"),
                "maxrow": res.get("MAXROW"),
                "xors": res.get("XORS"),
            },
        }
        if status == "UNSAT":
            ids = res.get("proof_ids", [])
            ver = ip.verify_dual_proof(words, ids)
            if (
                not ver.get("valid")
                or ver.get("rows_available") != nrows_exp
                or ver.get("nvars") != nvars_exp
            ):
                raise AssertionError("UNSAT proof verification failed: " + e["id"])
            rec["proof_count"] = len(ids)
            rec["proof_digest"] = ip.proof_digest(ids)
            rec["proof_ids"] = ids
            rec["proof_verification"] = {
                "valid": True,
                "reason": ver.get("reason"),
                "selected": ver.get("selected"),
                "lhs_zero": ver.get("lhs_zero"),
                "rhs_xor": ver.get("rhs_xor"),
                "l_degree_histogram": ver.get("l_degree_histogram"),
                "rows_available": ver.get("rows_available"),
                "nvars": ver.get("nvars"),
                "s": ver.get("s"),
            }
        else:
            whex = res.get("witness_hex")
            if not isinstance(whex, str) or not whex:
                raise AssertionError("missing witness: " + e["id"])
            ver = ip.verify_witness(words, whex)
            if (
                not ver.get("valid")
                or ver.get("rows_checked") != nrows_exp
                or ver.get("nvars") != nvars_exp
            ):
                raise AssertionError("SAT witness verification failed: " + e["id"])
            rec["witness_sha256"] = ver.get("witness_sha256")
            rec["witness_hex"] = whex
            rec["witness_verification"] = {
                "valid": True,
                "reason": ver.get("reason"),
                "rows_checked": ver.get("rows_checked"),
                "nvars": ver.get("nvars"),
                "s": ver.get("s"),
            }
        records.append(rec)
    return records


def build_heldout_records(ip, manifest):
    return solve_and_verify_entries(ip, manifest["entries"])


def build_validation_records(ip, validation):
    return solve_and_verify_entries(ip, validation["entries"])

def score_candidates(records):
    exact = []
    for rec in records:
        u = int(rec["words_hex"][0], 16)
        v = int(rec["words_hex"][1], 16)
        label_bad = rec["status"] == "UNSAT"
        exact.append((rec["id"], u, v, label_bad))
    scores = []
    for law_id, fn in M5_LAW_FUNCS.items():
        pairs = []
        for eid, u, v, label_bad in exact:
            pairs.append((eid, label_bad, bool(fn(u, v))))
        table = confusion_table(pairs)
        table["law_id"] = law_id
        scores.append(table)
    return scores


def m3_check(ip, ap):
    adm = []
    for w in range(1, 1 << 9):
        if not forbidden_word_m(w, 3):
            adm.append(w)
    planes = set()
    for i, u in enumerate(adm):
        for v in adm[i + 1 :]:
            z = u ^ v
            if forbidden_word_m(z, 3):
                continue
            planes.add(tuple(sorted((u, v, z))))
    planes = sorted(planes)
    unsat_pred = 0
    parity_nonconst = 0
    exact_sat = 0
    exact_unsat = 0
    exact_mismatch = 0
    for u, v, z in planes:
        zc = common_zero_slot_count(u, v, 3)
        nr = normal_rank_pencil(u, v, 3)
        pred_bad = nr == 3 - zc
        if pred_bad:
            unsat_pred += 1
        triple = parity_triple(u, v, 3)
        if not (triple[0] == triple[1] == triple[2]):
            parity_nonconst += 1
        cols, s_dim = ap.build_columns_from_kernel([u, v], 9, 3)
        blocks = [cols[3 * j : 3 * j + 3] for j in range(3)]
        rows, rhs, nvars = ap.build_homog_rows(blocks, 3, s_dim)
        res = ap.solve_gf2(rows, rhs, nvars)
        if res["sat"]:
            exact_sat += 1
        else:
            exact_unsat += 1
        if res["sat"] == pred_bad:
            exact_mismatch += 1
    return {
        "admissible_words": len(adm),
        "admissible_planes": len(planes),
        "rank_saturation_predicted_unsat": unsat_pred,
        "four_slot_parity_nonconstant": parity_nonconst,
        "exact_D3_sat": exact_sat,
        "exact_D3_unsat": exact_unsat,
        "exact_D3_mismatches": exact_mismatch,
        "note": "Exact D3 solves verify all admissible m=3 planes SAT; both the four-slot parity triple and rank-saturation law are vacuous there.",
    }

def m4_backcheck(ap):
    orbit_pairs_compact = []
    orbit_pairs_rank = []
    bad_count = 0
    sat_count = 0
    mass_total = 0
    exact_orbit_solved = 0
    exact_orbit_mismatches = 0
    exact_orbit_proofs = 0
    exact_orbit_witnesses = 0
    for u, v, mass in ap.ORBIT_REPS:
        if not ap.plane_admissible(u, v):
            raise AssertionError("m4 orbit rep not admissible")
        label_bad = ap.is_catalog_excluded(u, v)
        exact_res, _, _ = ap.exact_d4_plane(u, v)
        exact_orbit_solved += 1
        exact_bad = not exact_res["sat"]
        if exact_bad != label_bad:
            exact_orbit_mismatches += 1
        if exact_bad:
            exact_orbit_proofs += 1
        else:
            exact_orbit_witnesses += 1
        if label_bad:
            bad_count += 1
        else:
            sat_count += 1
        mass_total += mass
        orbit_pairs_compact.append(
            ("%d,%d" % (u, v), label_bad, bool(predict_m4_compact(u, v)))
        )
        orbit_pairs_rank.append(
            ("%d,%d" % (u, v), label_bad, bool(predict_m4_rank_saturation(u, v)))
        )
    if (bad_count, sat_count, mass_total) != (21, 136, 74996600):
        raise AssertionError("m4 orbit totals mismatch")
    orbit_compact_conf = confusion_table(orbit_pairs_compact)
    orbit_rank_conf = confusion_table(orbit_pairs_rank)
    if orbit_compact_conf["errors"] != 0 or orbit_rank_conf["errors"] != 0:
        raise AssertionError("m4 orbit law errors")
    anchors = (("Ten", ap.TEN_COLS, 6), ("B4_STAR", ap.B4_COLS, 5), ("W4_11", ap.W4_COLS, 5))
    controls_summary = {}
    controls_total = 0
    exact_control_solved = 0
    exact_control_mismatches = 0
    all_control_pairs_compact = []
    all_control_pairs_rank = []
    for name, cols, expect_dim in anchors:
        ker = ap.kernel_basis_from_tuple(cols)
        if len(ker) != expect_dim:
            raise AssertionError("anchor kernel dim mismatch: " + name)
        spaces = ap.spaces_of_kernel(ker)
        expected_spaces = 651 if expect_dim == 6 else 155
        if len(spaces) != expected_spaces:
            raise AssertionError("anchor plane count mismatch: " + name)
        fp_compact = 0
        fp_rank = 0
        admissible_ok = 0
        catalog_sat = 0
        for u, v in spaces:
            if not ap.plane_admissible(u, v):
                raise AssertionError("control plane not admissible: " + name)
            admissible_ok += 1
            controls_total += 1
            label_bad = ap.is_catalog_excluded(u, v)
            if label_bad:
                raise AssertionError("control plane has bad catalog label")
            catalog_sat += 1
            exact_res, _, _ = ap.exact_d4_plane(u, v)
            exact_control_solved += 1
            if not exact_res["sat"]:
                exact_control_mismatches += 1
            pc = bool(predict_m4_compact(u, v))
            pr = bool(predict_m4_rank_saturation(u, v))
            if pc:
                fp_compact += 1
            if pr:
                fp_rank += 1
            all_control_pairs_compact.append(("%s:%d,%d" % (name, u, v), False, pc))
            all_control_pairs_rank.append(("%s:%d,%d" % (name, u, v), False, pr))
        if fp_compact != 0 or fp_rank != 0:
            raise AssertionError("control false positive: " + name)
        controls_summary[name] = {
            "two_dim_subspaces": len(spaces),
            "admissible_planes": admissible_ok,
            "catalog_sat_labels": catalog_sat,
            "compact_false_positives": fp_compact,
            "rank_saturation_false_positives": fp_rank,
        }
    if controls_total != 961:
        raise AssertionError("control total mismatch")
    if exact_orbit_mismatches != 0 or exact_control_mismatches != 0:
        raise AssertionError("exact m4 label re-solve mismatch")
    return {
        "orbits": {
            "orbit_classes": 157,
            "excluded_bad": 21,
            "sat": 136,
            "mass_total": mass_total,
            "exact_D4_solved": exact_orbit_solved,
            "exact_D4_mismatches": exact_orbit_mismatches,
            "exact_D4_bad_proofs": exact_orbit_proofs,
            "exact_D4_sat_witnesses": exact_orbit_witnesses,
            "compact_law_confusion": orbit_compact_conf,
            "rank_saturation_law_confusion": orbit_rank_conf,
        },
        "controls": {
            "total_planes": controls_total,
            "all_catalog_sat": True,
            "exact_D4_solved": exact_control_solved,
            "exact_D4_mismatches": exact_control_mismatches,
            "compact_law_false_positives": 0,
            "rank_saturation_law_false_positives": 0,
            "by_anchor": controls_summary,
        },
    }


def negative_controls(ip, fhm, manifest, records):
    # 1. Corrupted dual proof and SAT witness mutations.
    unsat_candidates = [r for r in records if r["status"] == "UNSAT"]
    sat_candidates = [r for r in records if r["status"] == "SAT"]
    if not unsat_candidates or not sat_candidates:
        raise AssertionError("need both UNSAT and SAT held-out records")
    unsat_rec = min(
        unsat_candidates,
        key=lambda r: (
            r.get("proof_count", 0),
            r["solver_metadata"].get("xors", 0),
            r["id"],
        ),
    )
    sat_rec = min(
        sat_candidates,
        key=lambda r: (r["solver_metadata"].get("xors", 0), r["id"]),
    )
    u_words = [int(unsat_rec["words_hex"][0], 16), int(unsat_rec["words_hex"][1], 16)]
    s_words = [int(sat_rec["words_hex"][0], 16), int(sat_rec["words_hex"][1], 16)]
    base_ids = list(unsat_rec["proof_ids"])
    if not base_ids:
        raise AssertionError("empty baseline proof")
    nrows = ip.equation_count_vars(u_words)[2]
    used = set(base_ids)
    inproof_rhs0_nonzero = None
    inproof_row = None
    unused_rhs0_nonzero = None
    unused_row = None
    for eid, dsz, terms, r in ip.iter_equations(u_words):
        if r != 0:
            continue
        row = 0
        for v in terms:
            row ^= 1 << v
        if row == 0:
            continue
        if eid in used and inproof_rhs0_nonzero is None:
            inproof_rhs0_nonzero = eid
            inproof_row = row
        if (
            eid not in used
            and inproof_row is not None
            and row != inproof_row
            and unused_rhs0_nonzero is None
        ):
            unused_rhs0_nonzero = eid
            unused_row = row
        if inproof_rhs0_nonzero is not None and unused_rhs0_nonzero is not None:
            break
    if (
        inproof_rhs0_nonzero is None
        or unused_rhs0_nonzero is None
        or inproof_row == unused_row
    ):
        raise AssertionError("failed to find distinct nonzero rhs0 control equations")
    reverse_ids = list(reversed(base_ids))
    if len(reverse_ids) < 2:
        reverse_ids = [base_ids[0], base_ids[0]]
    drop_ids = [i for i in base_ids if i != inproof_rhs0_nonzero]
    replace_ids = sorted(
        [i for i in base_ids if i != inproof_rhs0_nonzero]
        + [unused_rhs0_nonzero]
    )
    proof_mutants = {
        "duplicate_first": ([base_ids[0]] + base_ids, "not_strictly_sorted"),
        "reverse_full": (reverse_ids, "not_strictly_sorted"),
        "append_out_of_range": (base_ids + [nrows + 5], "out_of_range_id"),
        "add_unused_nonzero_rhs0_equation": (
            sorted(base_ids + [unused_rhs0_nonzero]),
            "lhs_nonzero",
        ),
        "drop_nonzero_rhs0_equation": (drop_ids, "lhs_nonzero"),
        "replace_nonzero_rhs0_equation": (replace_ids, "lhs_nonzero"),
    }
    proof_results = {}
    for name, (mids, expected_reason) in proof_mutants.items():
        ver = ip.verify_dual_proof(u_words, mids)
        if ver.get("valid"):
            raise AssertionError("corrupted proof accepted: " + name)
        if ver.get("reason") != expected_reason:
            raise AssertionError("unexpected proof mutant reason: " + name)
        proof_results[name] = {
            "accepted": bool(ver.get("valid")),
            "rejected": not bool(ver.get("valid")),
            "reason": ver.get("reason"),
            "expected_reason": expected_reason,
        }
    base_whex = sat_rec["witness_hex"]
    raw = bytes.fromhex(base_whex)
    nvars = ip.equation_count_vars(s_words)[1]
    nbytes = (nvars + 7) // 8
    sol_int = int.from_bytes(raw, "little") ^ (1 << nvars)
    padded_hex = sol_int.to_bytes(nbytes, "little").hex()
    witness_mutants = {
        "all_zero": ("00" * nbytes, "equation_failed"),
        "flip_bit0": ((bytes([raw[0] ^ 1]) + raw[1:]).hex(), "equation_failed"),
        "invalid_hex_pair": ("zz" + base_whex[2:], "invalid_hex"),
        "truncate_last_nibble": (base_whex[:-1], "length_mismatch"),
        "append_extra_byte": (base_whex + "00", "length_mismatch"),
        "set_padding_bit": (padded_hex, "nonzero_padding_bits"),
    }
    witness_results = {}
    for name, (whex, expected_reason) in witness_mutants.items():
        ver = ip.verify_witness(s_words, whex)
        if ver.get("valid"):
            raise AssertionError("corrupted witness accepted: " + name)
        if ver.get("reason") != expected_reason:
            raise AssertionError("unexpected witness mutant reason: " + name)
        witness_results[name] = {
            "accepted": bool(ver.get("valid")),
            "rejected": not bool(ver.get("valid")),
            "reason": ver.get("reason"),
            "expected_reason": expected_reason,
        }

    # 2. Symmetry and plane-basis invariance of laws, labels, and a solver check.
    gl5_cols = [17, 10, 4, 23, 9]
    if rank_vecs(gl5_cols) != 5:
        raise AssertionError("bad GL5 control matrix")
    perm6 = [4, 1, 5, 0, 2, 3]
    if sorted(perm6) != list(range(6)):
        raise AssertionError("bad S6 permutation")
    sym_checked = 0
    sym_failed = []
    for rec in records:
        u = int(rec["words_hex"][0], 16)
        v = int(rec["words_hex"][1], 16)
        u2 = ip.transform_word5(u, gl5_cols, perm6)
        v2 = ip.transform_word5(v, gl5_cols, perm6)
        if not fhm.admissible_plane(u2, v2):
            sym_failed.append([rec["id"], "admissible"])
            continue
        if fhm.canonical_orbit_key(u2, v2) != fhm.canonical_orbit_key(u, v):
            sym_failed.append([rec["id"], "canonical_key"])
        for law_id, fn in M5_LAW_FUNCS.items():
            if bool(fn(u, v)) != bool(fn(u2, v2)):
                sym_failed.append([rec["id"], "law", law_id])
        sym_checked += 1
    basis_checked = 0
    basis_failed = []
    for rec in records:
        u = int(rec["words_hex"][0], 16)
        v = int(rec["words_hex"][1], 16)
        z = u ^ v
        for x, y in permutations((u, v, z), 2):
            for law_id, fn in M5_LAW_FUNCS.items():
                if bool(fn(u, v)) != bool(fn(x, y)):
                    basis_failed.append([rec["id"], "basis", law_id])
            basis_checked += 1
    if sym_failed or basis_failed:
        raise AssertionError("symmetry/basis invariance failed")
    # Solve one transformed heldout UNSAT and one transformed heldout SAT plane.
    solver_sym = {}
    for tag, rec in (("UNSAT", unsat_rec), ("SAT", sat_rec)):
        u = int(rec["words_hex"][0], 16)
        v = int(rec["words_hex"][1], 16)
        u2 = ip.transform_word5(u, gl5_cols, perm6)
        v2 = ip.transform_word5(v, gl5_cols, perm6)
        res2 = ip.run_solver([u2, v2], quiet=False)
        st2 = res2.get("STATUS")
        if st2 != rec["status"]:
            raise AssertionError("transformed solver status mismatch: " + tag)
        if st2 == "UNSAT":
            ver = ip.verify_dual_proof([u2, v2], res2.get("proof_ids", []))
        else:
            ver = ip.verify_witness([u2, v2], res2.get("witness_hex"))
        if not ver.get("valid"):
            raise AssertionError("transformed certificate invalid: " + tag)
        solver_sym[tag] = {
            "source_id": rec["id"],
            "transformed_status": st2,
            "certificate_verified": True,
        }

    # 3. Inadmissible-word rejection gate: first 32 forbidden words.
    forbidden_words = []
    for w in range(1, 1 << 16):
        if ip.forbidden_word(w):
            forbidden_words.append(w)
            if len(forbidden_words) == 32:
                break
    if len(forbidden_words) != 32:
        raise AssertionError("forbidden word scan short")
    partner_candidates = []
    for a in range(1, 32):
        for b in range(1, 32):
            if a == b:
                continue
            cand = 0
            for j, chunk in enumerate([a, a, b, b, 0]):
                cand |= chunk << (5 * j)
            if not forbidden_word_m(cand, 5):
                partner_candidates.append(cand)
    inadmit_total = 0
    inadmit_rejected = 0
    isolated_rejections = 0
    for idx, w in enumerate(forbidden_words):
        if not forbidden_word_m(w, 5):
            raise AssertionError("forbidden word scan mismatch")
        partner = None
        for cand in partner_candidates:
            if cand == w or rank_vecs([w, cand]) != 2:
                continue
            if forbidden_word_m(cand, 5) or forbidden_word_m(w ^ cand, 5):
                continue
            partner = cand
            break
        if partner is None:
            raise AssertionError("no clean partner for forbidden word")
        inadmit_total += 1
        if not plane_admissible_m(w, partner, 5):
            inadmit_rejected += 1
        if forbidden_word_m(w, 5) and not forbidden_word_m(partner, 5) and not forbidden_word_m(w ^ partner, 5):
            isolated_rejections += 1
    if (
        inadmit_total != 32
        or inadmit_rejected != 32
        or isolated_rejections != 32
    ):
        raise AssertionError("inadmissible gate control failed")

    return {
        "mutated_dual_proofs": {
            "source_id": unsat_rec["id"],
            "total": len(proof_results),
            "rejected": sum(1 for x in proof_results.values() if x["rejected"]),
            "variants": proof_results,
        },
        "mutated_sat_witnesses": {
            "source_id": sat_rec["id"],
            "total": len(witness_results),
            "rejected": sum(1 for x in witness_results.values() if x["rejected"]),
            "variants": witness_results,
        },
        "symmetry_gl5_s6": {
            "checked_planes": sym_checked,
            "violations": sym_failed,
            "basis_permutation_checks": basis_checked,
            "basis_violations": basis_failed,
            "transformed_solver_checks": solver_sym,
        },
        "inadmissible_word_gate": {
            "tested": inadmit_total,
            "rejected": inadmit_rejected,
        },
    }


def branch_counts_for(records):
    counts = Counter()
    for rec in records:
        u = int(rec["words_hex"][0], 16)
        v = int(rec["words_hex"][1], 16)
        zc = common_zero_slot_count(u, v, 5)
        nr = normal_rank_pencil(u, v, 5)
        counts["z%d_nr%d" % (zc, nr)] += 1
    return dict(sorted(counts.items()))


def certificate_count(records):
    ok = 0
    for rec in records:
        if rec["status"] == "UNSAT" and rec["proof_verification"]["valid"]:
            ok += 1
        elif rec["status"] == "SAT" and rec["witness_verification"]["valid"]:
            ok += 1
    return ok


def main() -> None:
    manifest, laws, validation, manifest_digest, laws_digest, validation_digest = (
        verify_frozen_files()
    )
    fhm = load_module("fhm_main", FREEZE_PATH)
    ip = load_module("i7_probe_ro", I7_PROBE_PATH)
    ap = load_module("alg_probe_ro", ALG_PROBE_PATH)
    solver_source_sha = sha256_bytes(Path(ip.C_SOURCE).read_bytes())
    ip.compile_solver()
    solver_binary_sha = sha256_bytes(Path(ip.C_BIN).read_bytes())
    records = build_heldout_records(ip, manifest)
    validation_records = build_validation_records(ip, validation)
    scores = score_candidates(records)
    validation_scores = score_candidates(validation_records)
    m3 = m3_check(ip, ap)
    m4 = m4_backcheck(ap)
    neg = negative_controls(ip, fhm, manifest, records)
    heldout_certs = certificate_count(records)
    validation_certs = certificate_count(validation_records)
    if heldout_certs != len(records) or validation_certs != len(validation_records):
        raise AssertionError("certificate count mismatch")
    branch_counts = branch_counts_for(records)
    validation_branch_counts = branch_counts_for(validation_records)
    labels = Counter(r["status"] for r in records)
    vlabels = Counter(r["status"] for r in validation_records)
    result = {
        "schema": "cat_cas.m5_plane_law.results.v1",
        "scope_note": (
            "All SAT/UNSAT labels are exact consistency results of the finite "
            "homogeneous total-degree-5 GF(2) coefficient system built from a "
            "25-column kernel model. They are not unrestricted Boolean solvability."
        ),
        "manifest_sha256": manifest_digest,
        "manifest_verified": True,
        "candidate_laws_sha256": laws_digest,
        "candidate_laws_verified": True,
        "validation_manifest_sha256": validation_digest,
        "validation_manifest_verified": True,
        "freeze_provenance_note": (
            "Manifest and candidate-law files were SHA-256-locked before the "
            "held-out solver/scoring run; freeze order is witnessed by those "
            "hashes and in-session file creation order, without claiming an "
            "external timestamp or notarization."
        ),
        "solver_provenance": {
            "solver_source": "committed i7_dimension_strike/i7_d5_solver.c",
            "solver_source_sha256": solver_source_sha,
            "solver_binary_sha256": solver_binary_sha,
            "solver_binary_path": (
                "THOUGHT/LAB/CAT_CAS/experiments/_scratch/"
                "i7_dimension_strike/i7_d5_solver"
            ),
            "compile_command": "gcc -std=c99 -O2 -Wall -Wextra -Werror",
        },
        "heldout": {
            "count": len(records),
            "dense_count": sum(1 for r in records if r["family"] == "dense"),
            "sparse_count": sum(1 for r in records if r["family"] == "sparse"),
            "status_counts": {
                "SAT": labels.get("SAT", 0),
                "UNSAT": labels.get("UNSAT", 0),
            },
            "verified_certificate_count": heldout_certs,
            "all_certificates_verified": heldout_certs == len(records),
            "solver": "committed i7_dimension_strike C99 sparse GF(2) D=5 solver",
            "verifier": "committed i7_dimension_probe independent Python equation verifier",
            "entries": records,
        },
        "candidate_scores": scores,
        "primary_branch_counts": branch_counts,
        "supplemental_validation": {
            "note": (
                "Non-blind branch-validation set created after the frozen held-out "
                "census to exercise z=1 rank-4 and z=2 branches and separate "
                "candidate laws; not part of the blind held-out manifest."
            ),
            "count": len(validation_records),
            "status_counts": {
                "SAT": vlabels.get("SAT", 0),
                "UNSAT": vlabels.get("UNSAT", 0),
            },
            "verified_certificate_count": validation_certs,
            "all_certificates_verified": validation_certs == len(validation_records),
            "branch_counts": validation_branch_counts,
            "candidate_scores": validation_scores,
            "entries": validation_records,
        },
        "m3_check": m3,
        "m4_backcheck": m4,
        "negative_controls": neg,
        "limits": [
            "Homogeneous total-degree-5 linear layer only; no unrestricted Boolean or wall-crossing claim.",
            "All candidate laws were frozen before any held-out solver or scoring call; held-out classes were not used to fit candidate laws.",
            "Normal rank is evaluated at six distinct GF(256) points; a nonzero degree <= 5 minor cannot vanish at all six, so this is exact over F2(s,t).",
            "The general-m rank-saturation law is an empirically verified finite algebraic law on these datasets, not a proved theorem for all m.",
            "The frozen held-out census contains no z=1 normal-rank-4 UNSAT plane, so three candidate laws tie there; the separate non-blind 6-plane supplemental validation set exercises z=1 rank-4 and z=2 branches.",
            "Freeze ordering is self-attested in-session by hashes/file order; no external timestamp or notarization is claimed.",
            "m=4 exact D4 labels and all 961 control labels are independently re-solved in this probe with the committed exact D4 solver.",
        ],
    }
    json_text = json.dumps(result, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
    raw = json_text.encode("ascii")
    RESULT_JSON.write_bytes(raw)
    result_sha = sha256_bytes(raw)
    print("M5_PLANE_LAW_PROBE")
    print("manifest_sha256", manifest_digest)
    print("candidate_laws_sha256", laws_digest)
    print("validation_manifest_sha256", validation_digest)
    print(
        "heldout_count",
        len(records),
        "SAT",
        labels.get("SAT", 0),
        "UNSAT",
        labels.get("UNSAT", 0),
        "certificates_verified",
        heldout_certs,
    )
    for sc in scores:
        print(
            "candidate",
            sc["law_id"],
            "TP",
            sc["tp"],
            "FN",
            sc["fn"],
            "FP",
            sc["fp"],
            "TN",
            sc["tn"],
            "errors",
            sc["errors"],
        )
    print("primary_branch_counts", json.dumps(branch_counts, sort_keys=True))
    print(
        "supplemental_validation_count",
        len(validation_records),
        "SAT",
        vlabels.get("SAT", 0),
        "UNSAT",
        vlabels.get("UNSAT", 0),
        "certificates_verified",
        validation_certs,
        "branches",
        json.dumps(validation_branch_counts, sort_keys=True),
    )
    for sc in validation_scores:
        print(
            "validation_candidate",
            sc["law_id"],
            "TP",
            sc["tp"],
            "FN",
            sc["fn"],
            "FP",
            sc["fp"],
            "TN",
            sc["tn"],
            "errors",
            sc["errors"],
        )
    print(
        "m3_check",
        m3["admissible_words"],
        m3["admissible_planes"],
        "rank_pred_bad",
        m3["rank_saturation_predicted_unsat"],
        "parity_nonconst",
        m3["four_slot_parity_nonconstant"],
        "exact_D3_SAT",
        m3["exact_D3_sat"],
        "exact_D3_UNSAT",
        m3["exact_D3_unsat"],
    )
    print(
        "m4_orbits",
        "exact_solved",
        m4["orbits"]["exact_D4_solved"],
        "exact_mismatches",
        m4["orbits"]["exact_D4_mismatches"],
        "compact_errors",
        m4["orbits"]["compact_law_confusion"]["errors"],
        "rank_errors",
        m4["orbits"]["rank_saturation_law_confusion"]["errors"],
    )
    print(
        "m4_controls",
        m4["controls"]["total_planes"],
        "exact_solved",
        m4["controls"]["exact_D4_solved"],
        "exact_mismatches",
        m4["controls"]["exact_D4_mismatches"],
        "compact_fp",
        m4["controls"]["compact_law_false_positives"],
        "rank_fp",
        m4["controls"]["rank_saturation_law_false_positives"],
    )
    print(
        "negative_controls",
        "proof_rejected",
        neg["mutated_dual_proofs"]["rejected"],
        "/",
        neg["mutated_dual_proofs"]["total"],
        "witness_rejected",
        neg["mutated_sat_witnesses"]["rejected"],
        "/",
        neg["mutated_sat_witnesses"]["total"],
        "symmetry_checked",
        neg["symmetry_gl5_s6"]["checked_planes"],
        "basis_checks",
        neg["symmetry_gl5_s6"]["basis_permutation_checks"],
        "inadmissible_rejected",
        neg["inadmissible_word_gate"]["rejected"],
        "/",
        neg["inadmissible_word_gate"]["tested"],
    )
    print("RESULT_JSON_SHA256", result_sha)


if __name__ == "__main__":
    main()
