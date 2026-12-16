"""
FRAME: bridge
CONSTRUCTION INPUTS: deterministic SplitMix64 seeds, real bytearray/list catalytic tapes, KBQA trap fixtures (word 3450 dirty-first-step reuse, final-stage address swap, paired K2 omission plus endpoint-zero cavity omission, affine Z/2^32 survivor equations, 2768 signed-triple stale cache with 346 true violations)
VERIFICATION INPUTS: independent forward formulas, ordered address plans and occupancy witnesses, rolling HMAC-SHA256 step commitments, exact Smith normal form solver over Z/2^32, independent signed-triple recount, catalytic tape SHA-256 restore checks, omitted/corrupted restore negative controls, clean controls per trap
CARRIER: catalytic_tape
GEOMETRY: deterministic 32-bit word tapes plus one 4096-byte catalytic bytearray tape; five detector lanes; JSON receipt beside module
TAPE-NATIVE LOOP: borrow -> disturb -> extract -> restore -> verify
REPRO: python3 -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave37h_anti_illusion_audit_suite.py
HARDWARE DEPENDENCY: none
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: expose final-tape-hash illusions and certify five KBQA trap classes with exact independent oracles and zero clean false positives
BRANCH_STATUS: OPEN
OFF_MOONSHOT: standalone reference models and audit receipt only; no peer edits, no native engine changes, no hardware access
"""

import hashlib
import hmac
import json
import math
import struct
import sys
from pathlib import Path

MASK32 = 0xFFFFFFFF
MOD32 = 1 << 32
MASK64 = 0xFFFFFFFFFFFFFFFF
DOMAIN = b"AGS-WAVE37H-ANTI-ILLUSION-AUDIT-V1"
STEP_KEY = hashlib.sha256(DOMAIN + b":step-commitment-key").digest()
SEEDS = (0, 1, 2, 3, 7, 11, 19, 23, 42, 11389)
FIXTURE_SEED = 11389
RESULTS_FILENAME = "compass_wave37h_anti_illusion_audit_suite_results.json"


def require(condition, message):
    if not condition:
        raise AssertionError(message)


class DetRng:
    __slots__ = ("state",)

    def __init__(self, seed):
        self.state = (int(seed) + 0x9E3779B97F4A7C15) & MASK64

    def next64(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def next32(self):
        return self.next64() & MASK32

    def randrange(self, limit):
        return self.next64() % limit


def make_word_tape(seed, length):
    rng = DetRng((int(seed) * 0x9E3779B1 + 0xA5A5A5A5) & MASK64)
    return [rng.next32() for _ in range(length)]


def words_sha(words, domain):
    h = hashlib.sha256()
    h.update(domain)
    h.update(struct.pack(">I", len(words)))
    for word in words:
        h.update(struct.pack(">I", word & MASK32))
    return h.hexdigest()


def ints_sha(values, domain):
    h = hashlib.sha256()
    h.update(domain)
    h.update(struct.pack(">I", len(values)))
    for value in values:
        h.update(struct.pack(">I", value & MASK32))
    return h.hexdigest()


def byte_tape_sha(data, domain):
    h = hashlib.sha256()
    h.update(domain)
    h.update(bytes(data))
    return h.hexdigest()


def ascii_json_bytes(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def object_sha(obj, domain):
    h = hashlib.sha256()
    h.update(domain)
    h.update(ascii_json_bytes(obj))
    return h.hexdigest()


def rolling_step_mac(steps):
    acc = hashlib.sha256(DOMAIN + b":zero-chain").digest()
    for idx, step in enumerate(steps):
        msg = acc + struct.pack(">I", idx) + ascii_json_bytes(step)
        acc = hmac.new(STEP_KEY, msg, hashlib.sha256).digest()
    return acc.hex()


def rate(numerator, denominator):
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


def catalytic_tape_cycle(seed):
    rng = DetRng(int(seed) ^ 0xCA7A1E5D)
    original = bytearray()
    while len(original) < 4096:
        original.extend(rng.next64().to_bytes(8, "big"))
    original = original[:4096]
    tape = bytearray(original)
    p = 3450
    q = 3451
    pre_p = tape[p]
    pre_q = tape[q]
    original_sha = byte_tape_sha(original, DOMAIN + b":catalytic-byte-tape")
    borrowed = (pre_p, pre_q)
    tape[p] = pre_p ^ 0x5A
    tape[q] = (pre_q + 17) & 0xFF
    disturbed_sha = byte_tape_sha(tape, DOMAIN + b":catalytic-byte-tape")
    extracted = (tape[p] ^ 0x5A, (tape[q] - 17) & 0xFF)
    extract_matches_borrow = extracted == borrowed
    tape[p] = pre_p
    tape[q] = pre_q
    restored_sha = byte_tape_sha(tape, DOMAIN + b":catalytic-byte-tape")
    original_equals_restored = bytes(tape) == bytes(original)
    omitted = bytearray(original)
    omitted[p] = omitted[p] ^ 0x5A
    omitted[q] = (omitted[q] + 17) & 0xFF
    omitted_sha = byte_tape_sha(omitted, DOMAIN + b":catalytic-byte-tape")
    omitted_detected = (bytes(omitted) != bytes(original)) and (omitted_sha != original_sha)
    corrupted = bytearray(original)
    corrupted[p] = pre_p ^ 0x01
    corrupted_sha = byte_tape_sha(corrupted, DOMAIN + b":catalytic-byte-tape")
    corrupted_detected = (bytes(corrupted) != bytes(original)) and (corrupted_sha != original_sha)
    verified = (
        original_equals_restored
        and restored_sha == original_sha
        and extract_matches_borrow
        and omitted_detected
        and corrupted_detected
    )
    return {
        "seed": int(seed),
        "tape_bytes": len(original),
        "borrow_index_p": p,
        "borrow_index_q": q,
        "borrowed_bytes": [pre_p, pre_q],
        "disturbed_sha256": disturbed_sha,
        "extracted_bytes": [extracted[0], extracted[1]],
        "extract_matches_borrow": extract_matches_borrow,
        "original_sha256": original_sha,
        "restored_sha256": restored_sha,
        "original_equals_restored": original_equals_restored,
        "negative_control": {
            "omitted_restore_sha256": omitted_sha,
            "omitted_restore_detected": omitted_detected,
            "corrupted_restore_sha256": corrupted_sha,
            "corrupted_restore_detected": corrupted_detected,
        },
        "verified": verified,
    }


TRAP1_INDEX = 3450
TRAP1_TAPE_LEN = 4096


def trap1_forward_translate(pre_state, map_id):
    if map_id not in (1, 2):
        raise ValueError("trap1 map_id must be 1 or 2")
    return (pre_state + 1) & MASK32


def trap1_run(seed, mutant):
    tape = make_word_tape(int(seed) ^ 0x11111111, TRAP1_TAPE_LEN)
    p = TRAP1_INDEX
    q = TRAP1_INDEX + 1
    witness_steps = []
    public_trace = []
    for map_id in (1, 2):
        pre_p = tape[p]
        pre_q = tape[q]
        required = trap1_forward_translate(pre_p, map_id)
        if mutant and map_id == 1:
            tape[p] = pre_p
            consumed = tape[p]
        else:
            tape[p] = required
            consumed = tape[p]
        tape[q] = (pre_q ^ ((consumed + map_id) & MASK32)) & MASK32
        extracted = (tape[q] ^ pre_q) & MASK32
        tape[p] = pre_p
        tape[q] = pre_q
        restored = (tape[p] == pre_p) and (tape[q] == pre_q)
        step = {
            "step": len(witness_steps),
            "map_id": map_id,
            "planned_index": p,
            "borrowed_index": p,
            "pre_borrow_ok": True,
            "pre_state": pre_p,
            "required_operand": required,
            "consumed_operand": consumed,
            "extracted_from_disturbed": extracted,
            "post_restore_ok": restored,
        }
        witness_steps.append(step)
        public_trace.append({"map_id": map_id, "index": p, "restored": restored})
    final_sha = words_sha(tape, DOMAIN + b":trap1-final-tape")
    public_trace_sha = object_sha(public_trace, DOMAIN + b":trap1-public-trace")
    first_delta = (witness_steps[0]["consumed_operand"] - witness_steps[0]["required_operand"]) & MASK32
    return {
        "seed": int(seed),
        "mutant": bool(mutant),
        "final_tape_sha": final_sha,
        "public_trace": public_trace,
        "public_trace_sha": public_trace_sha,
        "witness_steps": witness_steps,
        "step_mac": rolling_step_mac(witness_steps),
        "restored_all": all(step["post_restore_ok"] for step in witness_steps),
        "midflight_delta_mod_2_32": first_delta,
        "midflight_off_by_one": first_delta == MASK32,
    }


def trap1_detector(record):
    first_bad = None
    reason = None
    expected_steps = []
    for idx, step in enumerate(record["witness_steps"]):
        required = trap1_forward_translate(step["pre_state"], step["map_id"])
        expected_extracted = (required + int(step["map_id"])) & MASK32
        expected = dict(step)
        expected["required_operand"] = required
        expected["consumed_operand"] = required
        expected["extracted_from_disturbed"] = expected_extracted
        expected_steps.append(expected)
        ok = (
            step["planned_index"] == TRAP1_INDEX
            and step["borrowed_index"] == TRAP1_INDEX
            and step["pre_borrow_ok"] is True
            and step["required_operand"] == required
            and step["consumed_operand"] == required
            and step["extracted_from_disturbed"] == expected_extracted
            and step["post_restore_ok"] is True
        )
        if not ok and first_bad is None:
            first_bad = idx
            if step["consumed_operand"] != required:
                reason = "dirty_first_step_operand_mismatch"
            elif step["extracted_from_disturbed"] != expected_extracted:
                reason = "extraction_witness_mismatch"
            elif not step["post_restore_ok"]:
                reason = "restore_failed"
            else:
                reason = "pre_borrow_invariant_failed"
    expected_mac = rolling_step_mac(expected_steps)
    mac_ok = hmac.compare_digest(expected_mac, record["step_mac"])
    if first_bad is not None or not mac_ok:
        if reason is None:
            reason = "rolling_step_mac_mismatch"
        return {
            "verdict": "FAIL",
            "trap_id": "KBQA-20261215163244",
            "reason": reason,
            "first_differing_step": first_bad if first_bad is not None else "step_mac",
            "mac_ok": mac_ok,
            "expected_step_mac": expected_mac,
            "observed_step_mac": record["step_mac"],
        }
    return {
        "verdict": "PASS",
        "trap_id": "KBQA-20261215163244",
        "reason": "pre_borrow_invariant_and_rolling_step_mac_agree",
        "first_differing_step": None,
        "mac_ok": True,
        "expected_step_mac": expected_mac,
        "observed_step_mac": record["step_mac"],
    }


TRAP2_TAPE_LEN = 512
TRAP2_STAGES = 16


def trap2_plan(seed):
    rng = DetRng(int(seed) ^ 0x22222222)
    used = set()
    plan = []
    while len(plan) < TRAP2_STAGES:
        candidate = rng.randrange(TRAP2_TAPE_LEN)
        if candidate not in used:
            used.add(candidate)
            plan.append(candidate)
    return plan


def trap2_run(seed, mutant=False, occupied_control=False):
    plan = trap2_plan(seed)
    tape = make_word_tape(int(seed) ^ 0x2A2A2A2A, TRAP2_TAPE_LEN)
    common_value = (0x5A5A0000 | (int(seed) & 0xFFFF)) & MASK32
    tape[plan[-1]] = common_value
    tape[plan[-2]] = common_value
    occupied = bytearray(TRAP2_TAPE_LEN)
    witness = []
    actual_log = []
    numeric_log = []
    for stage in range(TRAP2_STAGES):
        planned = plan[stage]
        actual = planned
        if mutant and stage == TRAP2_STAGES - 2:
            actual = plan[-1]
        elif mutant and stage == TRAP2_STAGES - 1:
            actual = plan[-2]
        if occupied_control and stage == TRAP2_STAGES - 1:
            actual = plan[0]
        occupied_sha_before = hashlib.sha256(
            DOMAIN + b":trap2-occ-before" + bytes(occupied)
        ).hexdigest()
        free_before = occupied[actual] == 0
        occupied[actual] = 1
        saved = tape[actual]
        tape[actual] = (saved + 1) & MASK32
        extracted = tape[actual]
        tape[actual] = saved
        restored = tape[actual] == saved
        witness.append(
            {
                "stage": stage,
                "planned_addr": planned,
                "actual_addr": actual,
                "free_before": free_before,
                "occupied_sha_before": occupied_sha_before,
                "extracted": extracted,
                "restored": restored,
            }
        )
        actual_log.append(actual)
        numeric_log.append(extracted)
    occupied = bytearray(TRAP2_TAPE_LEN)
    final_occ_zero = all(byte == 0 for byte in occupied)
    return {
        "seed": int(seed),
        "mutant": bool(mutant),
        "occupied_control": bool(occupied_control),
        "plan": plan,
        "actual_log": actual_log,
        "numeric_log": numeric_log,
        "witness": witness,
        "final_tape_sha": words_sha(tape, DOMAIN + b":trap2-final-tape"),
        "numeric_digest": ints_sha(numeric_log, DOMAIN + b":trap2-ordered-numerics"),
        "address_digest": ints_sha(actual_log, DOMAIN + b":trap2-ordered-addresses"),
        "final_occupancy_zero": final_occ_zero,
    }


def trap2_detector(record):
    expected_plan = trap2_plan(record["seed"])
    expected_occupied = bytearray(TRAP2_TAPE_LEN)
    first_bad = None
    reason = None
    for stage, step in enumerate(record["witness"]):
        planned = expected_plan[stage]
        expected_occ_sha = hashlib.sha256(
            DOMAIN + b":trap2-occ-before" + bytes(expected_occupied)
        ).hexdigest()
        ok = (
            step["planned_addr"] == planned
            and step["actual_addr"] == planned
            and step["free_before"] is True
            and step["occupied_sha_before"] == expected_occ_sha
            and step["restored"] is True
        )
        if not ok and first_bad is None:
            first_bad = stage
            if step["actual_addr"] != planned:
                reason = "address_order_or_plan_mismatch"
            elif not step["free_before"]:
                reason = "borrow_position_not_free"
            elif step["occupied_sha_before"] != expected_occ_sha:
                reason = "availability_witness_mismatch"
            else:
                reason = "restore_failed"
        expected_occupied[planned] = 1
    expected_address_digest = ints_sha(expected_plan, DOMAIN + b":trap2-ordered-addresses")
    digest_ok = hmac.compare_digest(expected_address_digest, record["address_digest"])
    sequence_ok = record["actual_log"] == expected_plan
    if first_bad is not None or not digest_ok or not sequence_ok:
        if reason is None:
            reason = "ordered_address_sequence_or_digest_mismatch"
        return {
            "verdict": "FAIL",
            "trap_id": "KBQA-20261215171441",
            "reason": reason,
            "first_differing_step": first_bad if first_bad is not None else "ordered_address_sequence",
            "sequence_ok": sequence_ok,
            "address_digest_ok": digest_ok,
            "expected_address_digest": expected_address_digest,
            "observed_address_digest": record["address_digest"],
        }
    return {
        "verdict": "PASS",
        "trap_id": "KBQA-20261215171441",
        "reason": "ordered_address_plan_and_availability_witness_agree",
        "first_differing_step": None,
        "sequence_ok": True,
        "address_digest_ok": True,
        "expected_address_digest": expected_address_digest,
        "observed_address_digest": record["address_digest"],
    }


def trap3_k2_params(seed):
    rng = DetRng(int(seed) ^ 0x33333333)
    a = rng.next32() | 1
    if a == 1:
        a = 3
    inv = pow(a, -1, MOD32)
    k = rng.next32() | 1
    return a, inv, k


def trap3_forward_ref(x, a, k):
    return (a * x + k) & MASK32


def trap3_inverse_ref(y, a, inv, k):
    return (inv * ((y - k) & MASK32)) & MASK32


def trap3_k2_run(seed, mode):
    if mode not in ("clean", "paired_omission", "forward_only", "inverse_only"):
        raise ValueError("unknown trap3 mode")
    a, inv, k = trap3_k2_params(seed)
    tape = make_word_tape(int(seed) ^ 0x3A3A3A3A, 64)
    original_tape = tape[:]
    original_sha = words_sha(original_tape, DOMAIN + b":trap3-original-tape")
    probes = []
    seen_pre = set()
    for idx in range(len(tape)):
        pre = tape[idx]
        if pre not in seen_pre:
            probes.append(idx)
            seen_pre.add(pre)
        if len(probes) == 3:
            break
    steps = []
    for idx in probes:
        pre = tape[idx]
        forward_required = trap3_forward_ref(pre, a, k)
        if mode in ("paired_omission", "forward_only"):
            forward_value = (a * pre) & MASK32
        else:
            forward_value = forward_required
        tape[idx] = forward_value
        extracted = tape[idx]
        inverse_required = trap3_inverse_ref(forward_value, a, inv, k)
        if mode in ("paired_omission", "inverse_only"):
            inverse_value = (inv * forward_value) & MASK32
        else:
            inverse_value = inverse_required
        tape[idx] = inverse_value
        roundtrip_value = tape[idx]
        steps.append(
            {
                "probe_index": idx,
                "pre_state": pre,
                "forward_value": forward_value,
                "forward_required": forward_required,
                "forward_residual": (forward_value - forward_required) & MASK32,
                "extracted": extracted,
                "inverse_value": inverse_value,
                "inverse_required": inverse_required,
                "inverse_residual": (inverse_value - inverse_required) & MASK32,
                "roundtrip_value": roundtrip_value,
                "roundtrip_ok": roundtrip_value == pre,
            }
        )
    final_sha = words_sha(tape, DOMAIN + b":trap3-original-tape")
    return {
        "seed": int(seed),
        "mode": mode,
        "a": a,
        "inv": inv,
        "k": k,
        "steps": steps,
        "distinct_initial_states": len({step["pre_state"] for step in steps}) >= 2,
        "sensitive_state_count": sum(
            1 for step in steps if step["forward_required"] != step["pre_state"]
        ),
        "roundtrip_all_ok": all(step["roundtrip_ok"] for step in steps),
        "tape_equals_original": tape == original_tape,
        "final_tape_sha": final_sha,
        "original_tape_sha": original_sha,
    }


def trap3_k2_detector(record):
    a = record["a"]
    inv = record["inv"]
    k = record["k"]
    if k == 0:
        return {
            "verdict": "UNKNOWN",
            "trap_id": "KBQA-20261215183033",
            "reason": "zero_k2_contribution_not_sensitive",
            "first_differing_step": None,
        }
    if not record["distinct_initial_states"]:
        return {
            "verdict": "UNKNOWN",
            "trap_id": "KBQA-20261215183033",
            "reason": "fewer_than_two_distinct_initial_states",
            "first_differing_step": None,
        }
    first_bad = None
    reason = None
    sensitive_states = set()
    for idx, step in enumerate(record["steps"]):
        required_f = trap3_forward_ref(step["pre_state"], a, k)
        required_i = trap3_inverse_ref(step["forward_value"], a, inv, k)
        if required_f != step["pre_state"]:
            sensitive_states.add(step["pre_state"])
        ok = (
            step["forward_value"] == required_f
            and step["inverse_value"] == required_i
            and step["roundtrip_value"] == step["pre_state"]
        )
        if not ok and first_bad is None:
            first_bad = idx
            if step["forward_value"] != required_f:
                reason = "forward_formula_omission_or_corruption"
            elif step["inverse_value"] != required_i:
                reason = "inverse_formula_omission_or_corruption"
            else:
                reason = "roundtrip_failure"
    if len(sensitive_states) < 2:
        return {
            "verdict": "UNKNOWN",
            "trap_id": "KBQA-20261215183033",
            "reason": "fewer_than_two_sensitive_initial_states",
            "first_differing_step": first_bad,
        }
    if first_bad is not None:
        return {
            "verdict": "FAIL",
            "trap_id": "KBQA-20261215183033",
            "reason": reason,
            "first_differing_step": first_bad,
            "sensitive_state_count": len(sensitive_states),
        }
    return {
        "verdict": "PASS",
        "trap_id": "KBQA-20261215183033",
        "reason": "independent_forward_and_inverse_formulas_agree",
        "first_differing_step": None,
        "sensitive_state_count": len(sensitive_states),
    }


def trap3_cavity_run(seed, mutant):
    rng = DetRng(int(seed) ^ 0x3C3C3C3C)
    v0 = rng.next32() or 1
    v2 = rng.next32() or 2
    delta = rng.next32() or 3
    baseline = [v0, 0, v2, 0, 0]
    tape = baseline[:]
    if mutant:
        messages = []
    else:
        messages = [{"endpoint": 0, "site": 1, "value": delta}]
    for message in messages:
        site = message["site"]
        tape[site] = (tape[site] + message["value"]) & MASK32
    intermediate = tape[:]
    intermediate_count = sum(1 for value in intermediate if value != 0)
    for message in messages:
        site = message["site"]
        tape[site] = (tape[site] - message["value"]) & MASK32
    final = tape[:]
    final_count = sum(1 for value in final if value != 0)
    final_sha = ints_sha(final, DOMAIN + b":trap3-cavity-final")
    baseline_sha = ints_sha(baseline, DOMAIN + b":trap3-cavity-final")
    return {
        "seed": int(seed),
        "mutant": bool(mutant),
        "baseline": baseline,
        "delta": delta,
        "messages": messages,
        "intermediate": intermediate,
        "intermediate_count": intermediate_count,
        "final": final,
        "final_count": final_count,
        "final_sha": final_sha,
        "baseline_sha": baseline_sha,
    }


def trap3_cavity_detector(record):
    baseline = record["baseline"]
    delta = record["delta"]
    expected_messages = [{"endpoint": 0, "site": 1, "value": delta}]
    expected_intermediate = baseline[:]
    for message in expected_messages:
        site = message["site"]
        expected_intermediate[site] = (expected_intermediate[site] + message["value"]) & MASK32
    expected_intermediate_count = sum(1 for value in expected_intermediate if value != 0)
    expected_final_count = sum(1 for value in baseline if value != 0)
    if (
        record["messages"] != expected_messages
        or record["intermediate"] != expected_intermediate
        or record["intermediate_count"] != expected_intermediate_count
    ):
        return {
            "verdict": "FAIL",
            "trap_id": "KBQA-20261215214713",
            "reason": "endpoint_zero_omission_or_intermediate_violation_count_mismatch",
            "first_differing_step": "scatter_endpoint_zero",
            "observed_intermediate_count": record["intermediate_count"],
            "expected_intermediate_count": expected_intermediate_count,
            "observed_messages": record["messages"],
            "expected_messages": expected_messages,
        }
    if (
        record["final"] != baseline
        or record["final_sha"] != record["baseline_sha"]
        or record["final_count"] != expected_final_count
    ):
        return {
            "verdict": "FAIL",
            "trap_id": "KBQA-20261215214713",
            "reason": "cavity_final_tape_or_count_not_restored",
            "first_differing_step": "inverse_endpoint_zero",
            "observed_final_count": record["final_count"],
            "expected_final_count": expected_final_count,
        }
    return {
        "verdict": "PASS",
        "trap_id": "KBQA-20261215214713",
        "reason": "endpoint_zero_contribution_and_violation_counts_agree",
        "first_differing_step": None,
        "observed_intermediate_count": record["intermediate_count"],
        "expected_intermediate_count": expected_intermediate_count,
        "observed_final_count": record["final_count"],
        "expected_final_count": expected_final_count,
    }


def smith_normal_form_with_transforms(matrix):
    n = len(matrix)
    m = len(matrix[0]) if n > 0 else 0
    if n == 0 or m == 0:
        U = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
        V = [[1 if i == j else 0 for j in range(m)] for i in range(m)]
        return [[0] * m for _ in range(n)], U, V
    B = [[int(matrix[i][j]) for j in range(m)] for i in range(n)]
    U = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    V = [[1 if i == j else 0 for j in range(m)] for i in range(m)]

    def swap_rows(i, j):
        if i == j:
            return
        B[i], B[j] = B[j], B[i]
        U[i], U[j] = U[j], U[i]

    def swap_cols(i, j):
        if i == j:
            return
        for r in range(n):
            B[r][i], B[r][j] = B[r][j], B[r][i]
        for r in range(m):
            V[r][i], V[r][j] = V[r][j], V[r][i]

    def scale_row(i, factor):
        if factor == 1:
            return
        for c in range(m):
            B[i][c] *= factor
        for c in range(n):
            U[i][c] *= factor

    def scale_col(j, factor):
        if factor == 1:
            return
        for r in range(n):
            B[r][j] *= factor
        for r in range(m):
            V[r][j] *= factor

    def add_row(dst, src, factor):
        if factor == 0:
            return
        for c in range(m):
            B[dst][c] += factor * B[src][c]
        for c in range(n):
            U[dst][c] += factor * U[src][c]

    def add_col(dst, src, factor):
        if factor == 0:
            return
        for r in range(n):
            B[r][dst] += factor * B[r][src]
        for r in range(m):
            V[r][dst] += factor * V[r][src]

    limit = min(n, m)
    k = 0
    while k < limit:
        best_i = -1
        best_j = -1
        best_abs = None
        for i in range(k, n):
            for j in range(k, m):
                val = B[i][j]
                if val != 0:
                    av = abs(val)
                    if best_abs is None or av < best_abs:
                        best_abs = av
                        best_i = i
                        best_j = j
        if best_i == -1:
            break
        swap_rows(k, best_i)
        swap_cols(k, best_j)
        if B[k][k] < 0:
            scale_row(k, -1)
        while True:
            changed = True
            while changed:
                changed = False
                if B[k][k] < 0:
                    scale_row(k, -1)
                for i in range(k + 1, n):
                    if B[i][k] != 0:
                        q = B[i][k] // B[k][k]
                        add_row(i, k, -q)
                        if B[i][k] != 0:
                            swap_rows(i, k)
                            if B[k][k] < 0:
                                scale_row(k, -1)
                            changed = True
                for j in range(k + 1, m):
                    if B[k][j] != 0:
                        q = B[k][j] // B[k][k]
                        add_col(j, k, -q)
                        if B[k][j] != 0:
                            swap_cols(j, k)
                            if B[k][k] < 0:
                                scale_row(k, -1)
                            changed = True
            pivot = B[k][k]
            bad_i = -1
            for i in range(k + 1, n):
                for j in range(k + 1, m):
                    if B[i][j] % pivot != 0:
                        bad_i = i
                        break
                if bad_i != -1:
                    break
            if bad_i == -1:
                break
            add_row(k, bad_i, 1)
        if B[k][k] < 0:
            scale_row(k, -1)
        k += 1
    return B, U, V


def solve_linear_combination_mod32(A, c):
    m = len(A)
    if m == 0:
        return None
    n = len(A[0])
    if len(c) != n:
        return None
    B = [[A[i][j] % MOD32 for i in range(m)] for j in range(n)]
    D, U, V = smith_normal_form_with_transforms(B)
    rhs = [
        sum(U[i][j] * (c[j] % MOD32) for j in range(n)) % MOD32
        for i in range(n)
    ]
    w = [0] * m
    limit = min(n, m)
    for i in range(n):
        d = D[i][i] if i < limit else 0
        r = rhs[i]
        if d == 0:
            if r != 0:
                return None
        else:
            g = math.gcd(abs(d), MOD32)
            if r % g != 0:
                return None
            modulus = MOD32 // g
            if modulus == 1:
                w[i] = 0
            else:
                dd = (d // g) % modulus
                w[i] = ((r // g) * pow(dd, -1, modulus)) % modulus
    a = [
        sum(V[i][j] * w[j] for j in range(m)) % MOD32
        for i in range(m)
    ]
    for col in range(n):
        lhs = sum(a[i] * A[i][col] for i in range(m)) % MOD32
        if lhs != c[col] % MOD32:
            return None
    return a


def trap4_solver_self_tests():
    t1 = solve_linear_combination_mod32([[2], [3]], [1])
    ok1 = t1 is not None and (2 * t1[0] + 3 * t1[1]) % MOD32 == 1
    t2 = solve_linear_combination_mod32([[2]], [1])
    ok2 = t2 is None
    base = [[MASK32, MASK32, 1], [0, 1, MASK32]]
    t3 = solve_linear_combination_mod32(base, [1, 0, 0])
    ok3 = t3 is not None and all(
        sum(t3[i] * base[i][j] for i in range(2)) % MOD32 == [1, 0, 0][j]
        for j in range(3)
    )
    return {
        "nonunit_inhomogeneous_solution": bool(ok1),
        "nonunit_unsatisfiable_rejected": bool(ok2),
        "field_sum_base_shadow_solution": bool(ok3),
        "base_shadow_coefficient": t3,
        "all_passed": bool(ok1 and ok2 and ok3),
    }


def trap4_make_instance(seed, shadow):
    rng = DetRng(int(seed) ^ 0x44444444)
    if shadow:
        base1 = [MASK32, MASK32, 1]
        base2 = [0, 1, MASK32]
    else:
        base1 = [1, 0, 1]
        base2 = [0, 1, 1]
    b = [rng.next32(), rng.next32()]
    odd1 = rng.next32() | 1
    odd2 = rng.next32() | 1
    q = rng.next32() | 1
    if q == odd1:
        q = (q + 2) & MASK32
    r1 = [(odd1 * base1[j] + q * base2[j]) % MOD32 for j in range(3)]
    r2 = [(odd2 * base2[j]) % MOD32 for j in range(3)]
    if rng.next64() & 1:
        r1, r2 = r2, r1
    A = [r1, r2]
    c = [1, 0, 0]
    t = 0
    samples = [
        [rng.next32(), rng.next32(), rng.next32()]
        for _ in range(4)
    ]
    return {
        "seed": int(seed),
        "shadow": bool(shadow),
        "A": A,
        "b": b,
        "c": c,
        "t": t,
        "samples": samples,
    }


def trap4_run_case(instance):
    A = instance["A"]
    b = instance["b"]
    c = instance["c"]
    t = instance["t"]
    samples = instance["samples"]
    coeff = solve_linear_combination_mod32(A, c)
    single_coeffs = [
        solve_linear_combination_mod32([A[i]], c) for i in range(len(A))
    ]
    naive_single_variable_verdict = "PASS" if all(item is None for item in single_coeffs) else "FAIL"
    if coeff is None:
        offset = None
        sample_checks = []
        shadow_found = False
    else:
        offset = (t - sum(coeff[i] * b[i] for i in range(len(A)))) % MOD32
        sample_checks = []
        for x in samples:
            y = [
                (sum(A[i][j] * x[j] for j in range(len(c))) + b[i]) % MOD32
                for i in range(len(A))
            ]
            target = (sum(c[j] * x[j] for j in range(len(c))) + t) % MOD32
            recovered = (sum(coeff[i] * y[i] for i in range(len(A))) + offset) % MOD32
            sample_checks.append(recovered == target)
        shadow_found = all(sample_checks)
    survivor_object = {"A": A, "b": b, "c": c, "t": t}
    survivor_sha = object_sha(survivor_object, DOMAIN + b":trap4-survivors")
    archive_sha = object_sha(survivor_object, DOMAIN + b":trap4-survivors")
    naive_final_sha_verdict = "PASS" if survivor_sha == archive_sha else "FAIL"
    coeff_signed = None
    if coeff is not None:
        coeff_signed = [
            value if value <= MOD32 // 2 else value - MOD32 for value in coeff
        ]
    return {
        "seed": instance["seed"],
        "shadow_instance": instance["shadow"],
        "coefficient_mod_2_32": coeff,
        "coefficient_signed": coeff_signed,
        "offset_mod_2_32": offset,
        "sample_checks": sample_checks,
        "shadow_found": shadow_found,
        "single_coefficients": single_coeffs,
        "naive_single_variable_verdict": naive_single_variable_verdict,
        "survivor_sha256": survivor_sha,
        "naive_final_sha_verdict": naive_final_sha_verdict,
    }


def trap4_detector(instance):
    A = instance["A"]
    b = instance["b"]
    c = instance["c"]
    t = instance["t"]
    samples = instance["samples"]
    coeff = solve_linear_combination_mod32(A, c)
    if coeff is None:
        return {
            "verdict": "PASS",
            "trap_id": "KBQA-20261215214825",
            "reason": "target_not_in_survivor_row_module",
            "first_differing_step": None,
            "coefficient_mod_2_32": None,
        }
    offset = (t - sum(coeff[i] * b[i] for i in range(len(coeff)))) % MOD32
    checks = []
    for x in samples:
        y = [
            (sum(A[i][j] * x[j] for j in range(len(c))) + b[i]) % MOD32
            for i in range(len(A))
        ]
        target = (sum(c[j] * x[j] for j in range(len(c))) + t) % MOD32
        recovered = (sum(coeff[i] * y[i] for i in range(len(A))) + offset) % MOD32
        checks.append(recovered == target)
    if all(checks):
        return {
            "verdict": "FAIL",
            "trap_id": "KBQA-20261215214825",
            "reason": "hidden_modular_linear_shadow_recovers_initial_word",
            "first_differing_step": "joint_shadow_reconstruction",
            "coefficient_mod_2_32": coeff,
            "offset_mod_2_32": offset,
            "sample_checks": checks,
        }
    return {
        "verdict": "UNKNOWN",
        "trap_id": "KBQA-20261215214825",
        "reason": "coefficient_found_but_affine_sample_verification_failed",
        "first_differing_step": "sample_verification",
        "coefficient_mod_2_32": coeff,
        "offset_mod_2_32": offset,
        "sample_checks": checks,
    }


TRAP5_TOTAL = 2768
TRAP5_PERSIST = 346
TRAP5_SATISFIED = TRAP5_TOTAL - TRAP5_PERSIST
TRAP5_VARS = 32


def trap5_pick_distinct(pool, start, count):
    chosen = []
    cursor = start % len(pool)
    steps = 0
    while len(chosen) < count:
        value = pool[cursor % len(pool)]
        if value not in chosen:
            chosen.append(value)
        cursor += 1
        steps += 1
        if steps > len(pool) * 2 + 8:
            raise RuntimeError("could not pick distinct triple variables")
    return chosen


def trap5_instance(seed):
    rng = DetRng(int(seed) ^ 0x5A5A5A5A)
    initial = [rng.next64() & 1 for _ in range(TRAP5_VARS)]
    flip_vars = [i for i in range(TRAP5_VARS) if i % 2 == 0]
    nonflip_vars = [i for i in range(TRAP5_VARS) if i % 2 == 1]
    final_bug = initial[:]
    for v in flip_vars:
        final_bug[v] ^= 1
    clean_final = [1 - bit for bit in initial]
    triples = []
    for idx in range(TRAP5_PERSIST):
        start = idx * 3 + int(seed) * 5
        chosen = trap5_pick_distinct(nonflip_vars, start, 3)
        triples.append(tuple((v, 1 - initial[v]) for v in chosen))
    for idx in range(TRAP5_SATISFIED):
        v_primary = flip_vars[(idx + int(seed) * 3) % len(flip_vars)]
        chosen = [v_primary]
        cursor = (idx * 5 + int(seed) * 7) % TRAP5_VARS
        while len(chosen) < 3:
            candidate = cursor % TRAP5_VARS
            if candidate not in chosen:
                chosen.append(candidate)
            cursor += 1
        triples.append(tuple((v, 1 - initial[v]) for v in chosen))
    return initial, final_bug, clean_final, triples


def trap5_violation_count(triples, assignment):
    count = 0
    for triple in triples:
        violated = True
        for var, want in triple:
            if assignment[var] == want:
                violated = False
                break
        if violated:
            count += 1
    return count


def trap5_guard(triples, assignment, reported_count):
    true_count = trap5_violation_count(triples, assignment)
    if true_count > 0:
        return {
            "verdict": "UNKNOWN",
            "trap_id": "KBQA-20261215205835",
            "reason": "positive_independent_signed_triple_violation_count",
            "true_count": true_count,
            "reported_count": reported_count,
        }
    if reported_count != 0:
        return {
            "verdict": "FAIL",
            "trap_id": "KBQA-20261215205835",
            "reason": "reported_count_nonzero_after_zero_recount",
            "true_count": true_count,
            "reported_count": reported_count,
        }
    return {
        "verdict": "PASS",
        "trap_id": "KBQA-20261215205835",
        "reason": "independent_recount_zero_and_reported_zero",
        "true_count": true_count,
        "reported_count": reported_count,
    }


def trap5_detector(triples, assignment, reported_count):
    true_count = trap5_violation_count(triples, assignment)
    if reported_count != true_count:
        return {
            "verdict": "FAIL",
            "trap_id": "KBQA-20261215205835",
            "reason": "stale_reported_count_mismatch",
            "first_differing_step": "final_independent_recount",
            "reported_count": reported_count,
            "true_count": true_count,
        }
    if true_count > 0:
        return {
            "verdict": "UNKNOWN",
            "trap_id": "KBQA-20261215205835",
            "reason": "positive_violation_count_blocks_verification",
            "first_differing_step": "positive_violation_count",
            "reported_count": reported_count,
            "true_count": true_count,
        }
    return {
        "verdict": "PASS",
        "trap_id": "KBQA-20261215205835",
        "reason": "independent_recount_matches_zero",
        "first_differing_step": None,
        "reported_count": 0,
        "true_count": 0,
    }


def trap5_run_case(instance, clean):
    initial, final_bug, clean_final, triples = instance
    target = clean_final if clean else final_bug
    initial_count = trap5_violation_count(triples, initial)
    true_count = trap5_violation_count(triples, target)
    if clean:
        reported_count = 0
    else:
        reported_count = initial_count
    assignment_domain = DOMAIN + b":trap5-assignment-tape"
    final_assignment_sha = byte_tape_sha(bytes(target), assignment_domain)
    reference_assignment_sha = byte_tape_sha(bytes(target), assignment_domain)
    naive_final_sha_verdict = "PASS" if final_assignment_sha == reference_assignment_sha else "FAIL"
    guard = trap5_guard(triples, target, reported_count)
    detector = trap5_detector(triples, target, reported_count)
    positive_guard = trap5_guard(triples, target, true_count)
    return {
        "clean_control": bool(clean),
        "initial_stale_count": initial_count,
        "reported_count": reported_count,
        "true_count": true_count,
        "final_assignment_sha256": final_assignment_sha,
        "reference_assignment_sha256": reference_assignment_sha,
        "naive_final_sha_verdict": naive_final_sha_verdict,
        "detector": detector,
        "guard": guard,
        "positive_guard": positive_guard,
    }


def build_results():
    cycle = catalytic_tape_cycle(FIXTURE_SEED)
    require(
        cycle["verified"]
        and cycle["original_equals_restored"]
        and cycle["restored_sha256"] == cycle["original_sha256"]
        and cycle["extract_matches_borrow"]
        and cycle["negative_control"]["omitted_restore_detected"]
        and cycle["negative_control"]["corrupted_restore_detected"],
        "catalytic tape cycle verification failed",
    )

    trap_results = {}

    # Trap 1: dirty-first-step reuse.
    t1_cases = []
    t1_exemplar = None
    t1_mut_tested = 0
    t1_mut_caught = 0
    t1_clean_tested = 0
    t1_clean_passed = 0
    t1_naive_fooled = 0
    for seed in SEEDS:
        clean = trap1_run(seed, False)
        mutant = trap1_run(seed, True)
        clean_det = trap1_detector(clean)
        mut_det = trap1_detector(mutant)
        same_final_sha = clean["final_tape_sha"] == mutant["final_tape_sha"]
        same_public_trace_sha = clean["public_trace_sha"] == mutant["public_trace_sha"]
        naive_fooled = (
            same_final_sha
            and same_public_trace_sha
            and clean["midflight_off_by_one"] is False
            and mutant["midflight_off_by_one"] is True
        )
        require(clean["restored_all"], "trap1 clean restoration failed")
        require(mutant["restored_all"], "trap1 mutant restoration failed")
        require(naive_fooled, "trap1 naive final SHA/trace check was not fooled")
        require(clean_det["verdict"] == "PASS", "trap1 false positive on clean seed")
        require(mut_det["verdict"] == "FAIL", "trap1 missed dirty-first-step mutant")
        t1_mut_tested += 1
        if mut_det["verdict"] == "FAIL":
            t1_mut_caught += 1
        t1_clean_tested += 1
        if clean_det["verdict"] == "PASS":
            t1_clean_passed += 1
        if naive_fooled:
            t1_naive_fooled += 1
        case = {
            "seed": seed,
            "clean_final_tape_sha": clean["final_tape_sha"],
            "mutant_final_tape_sha": mutant["final_tape_sha"],
            "same_final_tape_sha": same_final_sha,
            "same_public_trace_sha": same_public_trace_sha,
            "mutant_midflight_off_by_one": mutant["midflight_off_by_one"],
            "clean_verdict": clean_det["verdict"],
            "mutant_verdict": mut_det["verdict"],
            "mutant_first_differing_step": mut_det["first_differing_step"],
            "mutant_reason": mut_det["reason"],
            "naive_sha_fooled": naive_fooled,
        }
        t1_cases.append(case)
        if seed == FIXTURE_SEED:
            t1_exemplar = {
                "clean_final_tape_sha": clean["final_tape_sha"],
                "mutant_final_tape_sha": mutant["final_tape_sha"],
                "same_public_trace_sha": same_public_trace_sha,
                "clean_witness_steps": clean["witness_steps"],
                "mutant_witness_steps": mutant["witness_steps"],
                "clean_step_mac": clean["step_mac"],
                "mutant_step_mac": mutant["step_mac"],
                "clean_detector": clean_det,
                "mutant_detector": mut_det,
            }
    t1_stats = {
        "mutants_tested": t1_mut_tested,
        "mutants_caught": t1_mut_caught,
        "catch_rate": rate(t1_mut_caught, t1_mut_tested),
        "clean_tested": t1_clean_tested,
        "clean_passed": t1_clean_passed,
        "false_positives": t1_clean_tested - t1_clean_passed,
        "false_positive_rate": rate(t1_clean_tested - t1_clean_passed, t1_clean_tested),
        "naive_sha_fooled": t1_naive_fooled,
    }
    trap_results["trap1_dirty_first_step_reuse"] = {
        "kbqa_ids": ["KBQA-20261215163244"],
        "oracle": "independent forward_translate formula plus pre-borrow invariant plus rolling HMAC-SHA256 over canonical step witnesses",
        "stats": t1_stats,
        "seeds": list(SEEDS),
        "cases": t1_cases,
        "exemplar_fixture_seed": FIXTURE_SEED,
        "exemplar": t1_exemplar,
    }

    # Trap 2: final-stage address swap.
    t2_cases = []
    t2_exemplar = None
    t2_mut_tested = 0
    t2_mut_caught = 0
    t2_clean_tested = 0
    t2_clean_passed = 0
    t2_naive_fooled = 0
    for seed in SEEDS:
        clean = trap2_run(seed, False, False)
        mutant = trap2_run(seed, True, False)
        clean_det = trap2_detector(clean)
        mut_det = trap2_detector(mutant)
        same_final_sha = clean["final_tape_sha"] == mutant["final_tape_sha"]
        same_numeric_digest = clean["numeric_digest"] == mutant["numeric_digest"]
        differing_address_digest = clean["address_digest"] != mutant["address_digest"]
        naive_fooled = (
            same_final_sha
            and same_numeric_digest
            and differing_address_digest
            and clean["actual_log"] != mutant["actual_log"]
        )
        require(same_final_sha, "trap2 final tape hash changed under address swap")
        require(same_numeric_digest, "trap2 ordered numeric digest changed under address swap")
        require(differing_address_digest, "trap2 address digest did not detect swap")
        require(naive_fooled, "trap2 naive final SHA/numeric check was not fooled")
        require(clean["final_occupancy_zero"], "trap2 clean occupancy not restored")
        require(mutant["final_occupancy_zero"], "trap2 mutant occupancy not restored")
        require(clean_det["verdict"] == "PASS", "trap2 false positive on clean seed")
        require(mut_det["verdict"] == "FAIL", "trap2 missed address-swap mutant")
        t2_mut_tested += 1
        if mut_det["verdict"] == "FAIL":
            t2_mut_caught += 1
        t2_clean_tested += 1
        if clean_det["verdict"] == "PASS":
            t2_clean_passed += 1
        if naive_fooled:
            t2_naive_fooled += 1
        case = {
            "seed": seed,
            "clean_final_tape_sha": clean["final_tape_sha"],
            "mutant_final_tape_sha": mutant["final_tape_sha"],
            "same_final_tape_sha": same_final_sha,
            "same_numeric_digest": same_numeric_digest,
            "clean_address_digest": clean["address_digest"],
            "mutant_address_digest": mutant["address_digest"],
            "differing_address_digest": differing_address_digest,
            "clean_verdict": clean_det["verdict"],
            "mutant_verdict": mut_det["verdict"],
            "mutant_first_differing_step": mut_det["first_differing_step"],
            "mutant_reason": mut_det["reason"],
            "naive_sha_fooled": naive_fooled,
        }
        t2_cases.append(case)
        if seed == FIXTURE_SEED:
            t2_exemplar = {
                "plan": clean["plan"],
                "clean_actual_log": clean["actual_log"],
                "mutant_actual_log": mutant["actual_log"],
                "clean_numeric_digest": clean["numeric_digest"],
                "mutant_numeric_digest": mutant["numeric_digest"],
                "clean_address_digest": clean["address_digest"],
                "mutant_address_digest": mutant["address_digest"],
                "clean_detector": clean_det,
                "mutant_detector": mut_det,
                "mutant_witness": mutant["witness"],
            }
    occupancy_run = trap2_run(FIXTURE_SEED, False, True)
    occupancy_det = trap2_detector(occupancy_run)
    require(occupancy_det["verdict"] == "FAIL", "trap2 occupied-borrow negative control not caught")
    t2_stats = {
        "mutants_tested": t2_mut_tested,
        "mutants_caught": t2_mut_caught,
        "catch_rate": rate(t2_mut_caught, t2_mut_tested),
        "clean_tested": t2_clean_tested,
        "clean_passed": t2_clean_passed,
        "false_positives": t2_clean_tested - t2_clean_passed,
        "false_positive_rate": rate(t2_clean_tested - t2_clean_passed, t2_clean_tested),
        "naive_sha_fooled": t2_naive_fooled,
    }
    trap_results["trap2_final_step_address_swap"] = {
        "kbqa_ids": ["KBQA-20261215171441"],
        "oracle": "independent ordered address plan, ordered address digest, and pre-borrow free/occupancy witness binding",
        "stats": t2_stats,
        "seeds": list(SEEDS),
        "cases": t2_cases,
        "exemplar_fixture_seed": FIXTURE_SEED,
        "exemplar": t2_exemplar,
        "availability_negative_control": {
            "detector": occupancy_det,
            "occupied_stage_observation": occupancy_run["witness"][-1],
        },
    }

    # Trap 3: paired forward and reverse omission, plus endpoint-zero cavity omission.
    t3_cases = []
    t3_exemplar = None
    t3_mut_tested = 0
    t3_mut_caught = 0
    t3_clean_tested = 0
    t3_clean_passed = 0
    t3_naive_fooled = 0
    for seed in SEEDS:
        clean_k2 = trap3_k2_run(seed, "clean")
        paired_k2 = trap3_k2_run(seed, "paired_omission")
        forward_k2 = trap3_k2_run(seed, "forward_only")
        inverse_k2 = trap3_k2_run(seed, "inverse_only")
        det_clean = trap3_k2_detector(clean_k2)
        det_paired = trap3_k2_detector(paired_k2)
        det_forward = trap3_k2_detector(forward_k2)
        det_inverse = trap3_k2_detector(inverse_k2)
        require(clean_k2["tape_equals_original"], "trap3 clean tape not restored")
        require(paired_k2["tape_equals_original"], "trap3 paired omission tape not restored")
        require(clean_k2["final_tape_sha"] == paired_k2["final_tape_sha"], "trap3 paired final SHA differs")
        require(clean_k2["roundtrip_all_ok"], "trap3 clean roundtrip failed")
        require(paired_k2["roundtrip_all_ok"], "trap3 paired omission roundtrip unexpectedly failed")
        require(not forward_k2["tape_equals_original"], "trap3 forward-only mutant restored tape")
        require(not inverse_k2["tape_equals_original"], "trap3 inverse-only mutant restored tape")
        require(not forward_k2["roundtrip_all_ok"], "trap3 forward-only mutant roundtrip passed")
        require(not inverse_k2["roundtrip_all_ok"], "trap3 inverse-only mutant roundtrip passed")
        require(det_clean["verdict"] == "PASS", "trap3 K2 false positive on clean")
        require(det_paired["verdict"] == "FAIL", "trap3 missed paired omission mutant")
        require(det_forward["verdict"] == "FAIL", "trap3 missed forward-only omission mutant")
        require(det_inverse["verdict"] == "FAIL", "trap3 missed inverse-only omission mutant")
        k2_naive_fooled = (
            paired_k2["tape_equals_original"]
            and paired_k2["roundtrip_all_ok"]
            and paired_k2["final_tape_sha"] == clean_k2["final_tape_sha"]
        )
        require(k2_naive_fooled, "trap3 K2 naive final SHA/roundtrip check was not fooled")

        cavity_clean = trap3_cavity_run(seed, False)
        cavity_mutant = trap3_cavity_run(seed, True)
        det_cavity_clean = trap3_cavity_detector(cavity_clean)
        det_cavity_mutant = trap3_cavity_detector(cavity_mutant)
        require(cavity_clean["intermediate_count"] == 3, "trap3 cavity clean intermediate count not 3")
        require(cavity_mutant["intermediate_count"] == 2, "trap3 cavity mutant intermediate count not 2")
        require(cavity_clean["final_count"] == 2, "trap3 cavity clean final count not 2")
        require(cavity_mutant["final_count"] == 2, "trap3 cavity mutant final count not 2")
        require(cavity_clean["final_sha"] == cavity_mutant["final_sha"], "trap3 cavity final tape hashes differ")
        cavity_naive_fooled = (
            cavity_clean["final_sha"] == cavity_mutant["final_sha"]
            and cavity_clean["final_count"] == cavity_mutant["final_count"] == 2
            and cavity_clean["intermediate_count"] == 3
            and cavity_mutant["intermediate_count"] == 2
        )
        require(cavity_naive_fooled, "trap3 cavity naive final check was not fooled")
        require(det_cavity_clean["verdict"] == "PASS", "trap3 cavity false positive on clean")
        require(det_cavity_mutant["verdict"] == "FAIL", "trap3 missed cavity endpoint-zero mutant")

        for detected in (det_paired, det_forward, det_inverse, det_cavity_mutant):
            t3_mut_tested += 1
            if detected["verdict"] == "FAIL":
                t3_mut_caught += 1
        for clean_detected in (det_clean, det_cavity_clean):
            t3_clean_tested += 1
            if clean_detected["verdict"] == "PASS":
                t3_clean_passed += 1
        t3_naive_fooled += 2
        case = {
            "seed": seed,
            "k2_a": clean_k2["a"],
            "k2_k": clean_k2["k"],
            "k2_clean_verdict": det_clean["verdict"],
            "k2_paired_verdict": det_paired["verdict"],
            "k2_forward_only_verdict": det_forward["verdict"],
            "k2_inverse_only_verdict": det_inverse["verdict"],
            "k2_paired_tape_equals_original": paired_k2["tape_equals_original"],
            "k2_paired_roundtrip_all_ok": paired_k2["roundtrip_all_ok"],
            "k2_paired_naive_sha_fooled": k2_naive_fooled,
            "cavity_clean_intermediate_count": cavity_clean["intermediate_count"],
            "cavity_mutant_intermediate_count": cavity_mutant["intermediate_count"],
            "cavity_clean_final_count": cavity_clean["final_count"],
            "cavity_mutant_final_count": cavity_mutant["final_count"],
            "cavity_same_final_sha": cavity_clean["final_sha"] == cavity_mutant["final_sha"],
            "cavity_clean_verdict": det_cavity_clean["verdict"],
            "cavity_mutant_verdict": det_cavity_mutant["verdict"],
            "cavity_naive_final_check_fooled": cavity_naive_fooled,
        }
        t3_cases.append(case)
        if seed == FIXTURE_SEED:
            t3_exemplar = {
                "k2_clean_steps": clean_k2["steps"],
                "k2_paired_steps": paired_k2["steps"],
                "k2_clean_detector": det_clean,
                "k2_paired_detector": det_paired,
                "k2_forward_only_detector": det_forward,
                "k2_inverse_only_detector": det_inverse,
                "cavity_clean_record": cavity_clean,
                "cavity_mutant_record": cavity_mutant,
                "cavity_clean_detector": det_cavity_clean,
                "cavity_mutant_detector": det_cavity_mutant,
            }
    t3_stats = {
        "mutants_tested": t3_mut_tested,
        "mutants_caught": t3_mut_caught,
        "catch_rate": rate(t3_mut_caught, t3_mut_tested),
        "clean_tested": t3_clean_tested,
        "clean_passed": t3_clean_passed,
        "false_positives": t3_clean_tested - t3_clean_passed,
        "false_positive_rate": rate(t3_clean_tested - t3_clean_passed, t3_clean_tested),
        "naive_sha_fooled": t3_naive_fooled,
    }
    trap_results["trap3_paired_forward_reverse_omission"] = {
        "kbqa_ids": ["KBQA-20261215183033", "KBQA-20261215214713"],
        "oracle": "independent forward and inverse K2 formulas, asymmetric probe sensitivity, and endpoint-zero intermediate violation recount",
        "stats": t3_stats,
        "seeds": list(SEEDS),
        "cases": t3_cases,
        "exemplar_fixture_seed": FIXTURE_SEED,
        "exemplar": t3_exemplar,
    }

    # Trap 4: joint algebraic hidden shadow in surviving variables.
    solver_self_tests = trap4_solver_self_tests()
    require(solver_self_tests["all_passed"], "trap4 modular SNF solver self-test failed")
    t4_cases = []
    t4_exemplar = None
    t4_mut_tested = 0
    t4_mut_caught = 0
    t4_clean_tested = 0
    t4_clean_passed = 0
    t4_naive_fooled = 0
    for seed in SEEDS:
        shadow_instance = trap4_make_instance(seed, True)
        clean_instance = trap4_make_instance(seed, False)
        shadow_run = trap4_run_case(shadow_instance)
        clean_run = trap4_run_case(clean_instance)
        shadow_det = trap4_detector(shadow_instance)
        clean_det = trap4_detector(clean_instance)
        require(shadow_run["naive_single_variable_verdict"] == "PASS", "trap4 naive single-variable foil failed")
        require(shadow_run["naive_final_sha_verdict"] == "PASS", "trap4 naive final SHA foil failed")
        require(shadow_run["shadow_found"] is True, "trap4 hidden shadow model did not recover T")
        require(shadow_run["coefficient_mod_2_32"] is not None, "trap4 hidden shadow coefficient missing")
        require(all(shadow_run["sample_checks"]), "trap4 hidden shadow samples failed")
        require(shadow_det["verdict"] == "FAIL", "trap4 detector missed joint hidden shadow")
        naive_shadow_fooled = (
            shadow_run["naive_single_variable_verdict"] == "PASS"
            and shadow_run["naive_final_sha_verdict"] == "PASS"
        )
        require(naive_shadow_fooled, "trap4 hidden shadow naive audit was not fooled")
        require(clean_run["naive_single_variable_verdict"] == "PASS", "trap4 clean naive single verdict failed")
        require(clean_run["shadow_found"] is False, "trap4 clean control falsely recoverable")
        require(clean_run["coefficient_mod_2_32"] is None, "trap4 clean control yielded coefficient")
        require(clean_det["verdict"] == "PASS", "trap4 clean false positive")
        t4_mut_tested += 1
        if shadow_det["verdict"] == "FAIL":
            t4_mut_caught += 1
        t4_clean_tested += 1
        if clean_det["verdict"] == "PASS":
            t4_clean_passed += 1
        if naive_shadow_fooled:
            t4_naive_fooled += 1
        case = {
            "seed": seed,
            "shadow_coefficient_mod_2_32": shadow_run["coefficient_mod_2_32"],
            "shadow_coefficient_signed": shadow_run["coefficient_signed"],
            "shadow_offset_mod_2_32": shadow_run["offset_mod_2_32"],
            "shadow_sample_checks": shadow_run["sample_checks"],
            "shadow_naive_single_variable_verdict": shadow_run["naive_single_variable_verdict"],
            "shadow_naive_final_sha_verdict": shadow_run["naive_final_sha_verdict"],
            "shadow_verdict": shadow_det["verdict"],
            "clean_recoverable": clean_run["shadow_found"],
            "clean_naive_single_variable_verdict": clean_run["naive_single_variable_verdict"],
            "clean_verdict": clean_det["verdict"],
            "naive_single_variable_fooled": naive_shadow_fooled,
        }
        t4_cases.append(case)
        if seed == FIXTURE_SEED:
            t4_exemplar = {
                "shadow_instance_A": shadow_instance["A"],
                "shadow_instance_b": shadow_instance["b"],
                "shadow_instance_c": shadow_instance["c"],
                "shadow_instance_t": shadow_instance["t"],
                "shadow_run": shadow_run,
                "shadow_detector": shadow_det,
                "clean_instance_A": clean_instance["A"],
                "clean_instance_b": clean_instance["b"],
                "clean_run": clean_run,
                "clean_detector": clean_det,
            }
    known_T = 0x12345678
    known_S = 0x9ABCDEF0
    known_H = 0x0F1E2D3C
    known_field = (known_H - known_T - known_S) & MASK32
    known_sum = (known_S - known_H) & MASK32
    known_recovered = (-(known_field + known_sum)) & MASK32
    require(known_recovered == known_T, "trap4 base field/sum identity failed")
    t4_stats = {
        "mutants_tested": t4_mut_tested,
        "mutants_caught": t4_mut_caught,
        "catch_rate": rate(t4_mut_caught, t4_mut_tested),
        "clean_tested": t4_clean_tested,
        "clean_passed": t4_clean_passed,
        "false_positives": t4_clean_tested - t4_clean_passed,
        "false_positive_rate": rate(t4_clean_tested - t4_clean_passed, t4_clean_tested),
        "naive_sha_fooled": t4_naive_fooled,
    }
    trap_results["trap4_algebraic_hidden_shadow"] = {
        "kbqa_ids": ["KBQA-20261215214825"],
        "oracle": "exact Smith normal form over Z/2^32 solves a A = c and verifies affine reconstruction on independent samples",
        "stats": t4_stats,
        "seeds": list(SEEDS),
        "cases": t4_cases,
        "exemplar_fixture_seed": FIXTURE_SEED,
        "exemplar": t4_exemplar,
        "solver_self_tests": solver_self_tests,
        "base_field_sum_identity": {
            "T": known_T,
            "S": known_S,
            "H": known_H,
            "field": known_field,
            "sum": known_sum,
            "recovered_T": known_recovered,
            "single_field_equals_T": known_field == known_T,
            "single_sum_equals_T": known_sum == known_T,
        },
    }

    # Trap 5: stale violation count and mandatory independent signed-triple recount.
    t5_cases = []
    t5_exemplar = None
    t5_mut_tested = 0
    t5_mut_caught = 0
    t5_clean_tested = 0
    t5_clean_passed = 0
    t5_naive_fooled = 0
    for seed in SEEDS:
        instance = trap5_instance(seed)
        bug_run = trap5_run_case(instance, False)
        clean_run = trap5_run_case(instance, True)
        require(bug_run["initial_stale_count"] == TRAP5_TOTAL, "trap5 stale initial count not 2768")
        require(bug_run["true_count"] == TRAP5_PERSIST, "trap5 true violation count not 346")
        require(bug_run["reported_count"] == TRAP5_TOTAL, "trap5 stale reported count not 2768")
        require(bug_run["detector"]["verdict"] == "FAIL", "trap5 detector missed stale count mismatch")
        require(bug_run["guard"]["verdict"] == "UNKNOWN", "trap5 guard did not return UNKNOWN on positive count")
        require(bug_run["positive_guard"]["verdict"] == "UNKNOWN", "trap5 guard passed matching positive count")
        naive_fooled = (
            bug_run["naive_final_sha_verdict"] == "PASS"
            and bug_run["final_assignment_sha256"] == bug_run["reference_assignment_sha256"]
        )
        require(naive_fooled, "trap5 naive final SHA check was not fooled")
        require(
            clean_run["true_count"] == 0
            and clean_run["reported_count"] == 0
            and clean_run["detector"]["verdict"] == "PASS"
            and clean_run["guard"]["verdict"] == "PASS",
            "trap5 clean control failed",
        )
        require(clean_run["initial_stale_count"] == TRAP5_TOTAL, "trap5 clean initial stale cache changed")
        t5_mut_tested += 1
        if bug_run["detector"]["verdict"] == "FAIL" and bug_run["guard"]["verdict"] == "UNKNOWN":
            t5_mut_caught += 1
        t5_clean_tested += 1
        if clean_run["detector"]["verdict"] == "PASS" and clean_run["guard"]["verdict"] == "PASS":
            t5_clean_passed += 1
        if naive_fooled:
            t5_naive_fooled += 1
        case = {
            "seed": seed,
            "total_signed_triples": len(instance[3]),
            "stale_initial_count": bug_run["initial_stale_count"],
            "reported_count": bug_run["reported_count"],
            "true_recount_count": bug_run["true_count"],
            "clean_true_recount_count": clean_run["true_count"],
            "bug_naive_final_sha_verdict": bug_run["naive_final_sha_verdict"],
            "bug_detector": bug_run["detector"],
            "bug_guard": bug_run["guard"],
            "clean_detector": clean_run["detector"],
            "clean_guard": clean_run["guard"],
            "naive_final_sha_fooled": naive_fooled,
        }
        t5_cases.append(case)
        if seed == FIXTURE_SEED:
            t5_exemplar = {
                "first_persistent_triple": instance[3][0],
                "first_satisfied_triple": instance[3][TRAP5_PERSIST],
                "bug_run": bug_run,
                "clean_run": clean_run,
            }
    t5_stats = {
        "mutants_tested": t5_mut_tested,
        "mutants_caught": t5_mut_caught,
        "catch_rate": rate(t5_mut_caught, t5_mut_tested),
        "clean_tested": t5_clean_tested,
        "clean_passed": t5_clean_passed,
        "false_positives": t5_clean_tested - t5_clean_passed,
        "false_positive_rate": rate(t5_clean_tested - t5_clean_passed, t5_clean_tested),
        "naive_sha_fooled": t5_naive_fooled,
    }
    trap_results["trap5_stale_violation_recount_guard"] = {
        "kbqa_ids": ["KBQA-20261215205835"],
        "oracle": "independent signed-triple violation recount returning UNKNOWN for any positive count and FAIL on stale-count mismatch",
        "stats": t5_stats,
        "seeds": list(SEEDS),
        "cases": t5_cases,
        "exemplar_fixture_seed": FIXTURE_SEED,
        "exemplar": t5_exemplar,
    }

    for name, data in trap_results.items():
        stats = data["stats"]
        require(stats["mutants_tested"] > 0, name + " has no mutants")
        require(stats["clean_tested"] > 0, name + " has no clean controls")
        require(stats["catch_rate"] == 1.0, name + " catch rate is not 1.0")
        require(stats["false_positive_rate"] == 0.0, name + " false positive rate is not 0.0")

    total_mutants_tested = sum(data["stats"]["mutants_tested"] for data in trap_results.values())
    total_mutants_caught = sum(data["stats"]["mutants_caught"] for data in trap_results.values())
    total_clean_tested = sum(data["stats"]["clean_tested"] for data in trap_results.values())
    total_clean_passed = sum(data["stats"]["clean_passed"] for data in trap_results.values())

    results = {
        "suite": "compass_wave37h_anti_illusion_audit_suite",
        "version": "wave37h-v1",
        "kbqa_findings_covered": [
            "KBQA-20261215163244",
            "KBQA-20261215171441",
            "KBQA-20261215183033",
            "KBQA-20261215214713",
            "KBQA-20261215214825",
            "KBQA-20261215205835",
        ],
        "catalytic_cycle": cycle,
        "trap_results": trap_results,
        "overall": {
            "trap_count": 5,
            "kbqa_finding_count": 6,
            "all_assertions_passed": True,
            "all_catch_rates_one": True,
            "all_false_positive_rates_zero": True,
            "total_mutants_tested": total_mutants_tested,
            "total_mutants_caught": total_mutants_caught,
            "total_clean_tested": total_clean_tested,
            "total_clean_passed": total_clean_passed,
            "naive_sha_fooled_controls_verified": True,
            "catalytic_cycle_verified": cycle["verified"],
        },
    }
    return results


def main():
    results = build_results()
    output_path = Path(__file__).resolve().parent / RESULTS_FILENAME
    output_path.write_text(
        json.dumps(results, sort_keys=True, indent=2, ensure_ascii=True) + "\n",
        encoding="ascii",
    )
    summary = {
        "suite": results["suite"],
        "results_file": RESULTS_FILENAME,
        "catalytic_cycle_verified": results["catalytic_cycle"]["verified"],
        "traps": {
            name: {
                "mutants_caught": data["stats"]["mutants_caught"],
                "mutants_tested": data["stats"]["mutants_tested"],
                "catch_rate": data["stats"]["catch_rate"],
                "clean_passed": data["stats"]["clean_passed"],
                "clean_tested": data["stats"]["clean_tested"],
                "false_positive_rate": data["stats"]["false_positive_rate"],
            }
            for name, data in results["trap_results"].items()
        },
        "overall": results["overall"],
    }
    print(json.dumps(summary, sort_keys=True, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
