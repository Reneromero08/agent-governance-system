#!/usr/bin/env python3
"""Catalytic DFT control: tiny exact finite-field dirty-tape prototype.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -W error active/c_wall_2_multitape/catalytic_2026/catalytic_dft_control.py
MOONSHOT_BRANCH: wall2_catalytic_dft_calibration
CORE_TARGET: exact_dirty_tape_dft_restoration_and_wrong_involution_rejection
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite N=8 calibration/negative-control primitive; not a Wall-2 crossing and not an asymptotic catalytic algorithm claim.

MODEL (honest, finite array/write abstraction)
------------------------------------------------
Field: F_p with p = 17, transform size N = 8 (N divides p - 1), and
primitive 8th root omega = 9 (9^8 = 1 mod 17, 9^4 = 16 = -1 mod 17).
All decisions and answers use integer arithmetic only; no floating point.

Input x is the fixed public vector X_INPUT below, read-only and re-readable.
It is reported as input_bits = N * 5 = 40 bits but is not counted as clean
workspace. Output is a write-only stream of N field elements in F_17
(5 bits each, 40 bits emitted in total); it is reported as output_bits but is
not counted as clean workspace. This is the usual space-complexity convention:
read-only input and write-only output are boundary channels, not workspace.
The Python list used to print the JSON summary is host/harness capture outside
the model; if all 40 output bits had to be held in clean memory at once, the
exact clean peak would be 64 bits (29 + 7*5 prior outputs while the last live
answer is held; 69 is a looser bound that double-counts the current live
answer). Field multiply/add and twiddle lookup are modeled as atomic
combinational operations; loop-index arithmetic and Python overhead are not
in the clean-bit meter. `operation_count` counts field_mul, field_add,
tape_reads, tape_writes, and extract_xors only; it excludes loop control,
twiddle lookup, permutation/XOR constants inside writes, and SHA-256
verification (tape_changed_writes is reported separately).

Catalytic tape: a fixed bytearray of N = 8 bytes (64 catalytic bits). It is
borrowed dirty memory, not counted as clean workspace. Its initial contents
are arbitrary non-zero bytes; the primary case is [1..8] and additional
deterministic non-zero tapes (all 1s, all 255s, and a SHA-256-derived nonzero
stream) are also tested. Every tape read and write is counted.

For each DFT coefficient c_k = sum_n x_n * omega^(k*n) mod 17 (in 0..16):
  1. read dirty tape byte b = tape[k] as a clean baseline (8 bits),
  2. apply the forward byte involution I_m(b) = b XOR m with m = c_k,
  3. read observed disturbed byte b' = tape[k],
  4. decode the live answer as (b' XOR b) mod 17 = c_k and emit it,
  5. apply the SAME involution I_m again: I_m(I_m(b)) = b, restoring the
     exact original byte. Restoration is verified by SHA-256 of the whole
     tape before and after the run.

The tape is genuinely mutated during the forward step and restored in the
uncompute step. The DFT sum itself is accumulated in a 5-bit clean field
register in this tiny prototype; the catalytic tape is used as the dirty
reversible carrier/readout register for each coefficient. The fixed twiddle
table is treated as program ROM constants, not working memory. The clean
workspace meter counts only the named conceptual registers of this abstract
model, not Python interpreter overhead:

  k, n loop counters (3 bits each), acc (5), term (5), baseline raw byte (8),
  observed raw byte (8), live answer (5), and an 8-bit tape read-modify-write
  latch during each involution write (the mask XOR/permutation is combinational
  on the latch and clean mask). Runtime peak clean workspace = 29 bits, below
  the 64 catalytic bits; this is a model-local count, not an asymptotic bound.

Negative controls (all checked; script exits non-zero if any misbehaves):
  (a) omitted_inverse: skip the uncompute involution. Restoration MUST fail
      SHA-256 (the dirty tape remains disturbed).
  (b) wrong_involution: replace I_m by a different self-inverse byte map
      W_m(b) = S(b XOR m) XOR m, where S swaps the two nibbles of a byte.
      Because W_m is an involution, SHA-256 restoration still PASSES, but the
      independent live-answer check MUST FAIL and the variant is rejected.
      On the primary tape [1..8] and indeed on every byte b and mask m,
      W_m(b) XOR b = S(c) XOR c with c = b XOR m, which is always a multiple
      of 17 (17 * (high_nibble(c) XOR low_nibble(c))); the modulo-17 live
      answer therefore collapses to zero for every lane. An additional
      high-nibble tape confirms restoration and rejection on nonzero bytes.
      An extra wrong_root_involution variant keeps the correct XOR involution
      but uses a wrong primitive 8th root (omega^3 = 15) for the mask
      parameters; it also restores bytes by self-inverse XOR masks while
      failing the live-answer check.

LIMITS / WHAT THIS DOES NOT PROVE
---------------------------------
This is a calibration primitive, not an implementation of the full
asymptotic result of arXiv:2610.24377 (Orozco-Sheffield-Williams, "Computing
faster with a full memory: Catalytic algorithms break time-space lower
bounds"). It proves only that for this tiny N=8, F_17 instance the named
finite-array write model can: compute exact DFT values, disturb arbitrary
non-zero dirty bytes through a true involution, read back live answers from
the dirty carrier, restore the exact tape bytes (SHA-256 matched), and reject
a wrong involution even when SHA-256 restoration alone passes. It does NOT
establish any time-space lower-bound separation, any speedup over the direct
O(N^2) reference, or a catalytic simulation of a larger space-bounded machine.
The clean accumulator is only 5 bits because direct streaming DFT of a
re-readable input is already small-space in this model.
"""

import hashlib
import json
import sys

P = 17
N = 8
OMEGA = 9
WRONG_ROOT = 15  # 9^3 mod 17; still an exact primitive 8th root, wrong bin order

FIELD_BITS = (P - 1).bit_length()  # 5
INDEX_BITS = (N - 1).bit_length()  # 3
BYTE_BITS = 8
OUTPUT_BITS = N * FIELD_BITS      # 40
INPUT_BITS = N * FIELD_BITS       # 40

X_INPUT = (3, 1, 4, 1, 5, 9, 2, 6)  # fixed public test vector, all entries nonzero

TWIDDLES_CORRECT = tuple(pow(OMEGA, exponent, P) for exponent in range(N))
TWIDDLES_WRONG_ROOT = tuple(pow(WRONG_ROOT, exponent, P) for exponent in range(N))


class CleanMeter:
    """Explicit conceptual clean-workspace bit meter for the finite model."""

    def __init__(self):
        self.current = 0
        self.peak = 0

    def acquire(self, bits):
        if bits <= 0:
            raise ValueError("clean bits must be positive")
        self.current += bits
        if self.current > self.peak:
            self.peak = self.current

    def release(self, bits):
        if bits <= 0 or bits > self.current:
            raise ValueError("unbalanced clean meter release")
        self.current -= bits


class OpCounter:
    """Deterministic elementary operation counts for the declared modeled operations only (field ops, tape I/O, extract XOR; excludes loop control, ROM lookup, combinational constants, SHA-256)."""

    def __init__(self):
        self.field_mul = 0
        self.field_add = 0
        self.tape_reads = 0
        self.tape_writes = 0
        self.extract_xors = 0
        self.tape_changed_writes = 0

    def total(self):
        return (
            self.field_mul
            + self.field_add
            + self.tape_reads
            + self.tape_writes
            + self.extract_xors
        )

    def as_dict(self):
        return {
            "field_mul": self.field_mul,
            "field_add": self.field_add,
            "tape_reads": self.tape_reads,
            "tape_writes": self.tape_writes,
            "extract_xors": self.extract_xors,
            "tape_changed_writes": self.tape_changed_writes,
            "total": self.total(),
        }


def xor_mask_involution(byte_value, mask):
    """Correct byte involution I_m(b) = b XOR m; I_m(I_m(b)) = b."""
    return (byte_value ^ mask) & 0xFF


def wrong_nibble_involution(byte_value, mask):
    """Wrong but still self-inverse byte map W_m(b) = S(b XOR m) XOR m."""
    x = (byte_value ^ mask) & 0xFF
    swapped = ((x & 0x0F) << 4) | (x >> 4)
    return (swapped ^ mask) & 0xFF


def apply_tape_involution(tape, index, mask, involution_mode, meter, ops):
    """One counted tape read-modify-write with an involution."""
    if involution_mode not in ("xor", "wrong_nibble"):
        raise ValueError("unknown involution mode: " + str(involution_mode))
    meter.acquire(BYTE_BITS)  # read-modify-write latch
    old_value = tape[index]
    ops.tape_reads += 1
    if involution_mode == "xor":
        new_value = xor_mask_involution(old_value, mask)
    else:
        new_value = wrong_nibble_involution(old_value, mask)
    if new_value != old_value:
        ops.tape_changed_writes += 1
    tape[index] = new_value
    ops.tape_writes += 1
    meter.release(BYTE_BITS)


def direct_dft_reference(vector, root):
    """Independent direct O(N^2) reference using pow(root, k*j, P)."""
    length = len(vector)
    output = []
    for k in range(length):
        total = 0
        for j in range(length):
            total = (total + vector[j] * pow(root, k * j, P)) % P
        output.append(total)
    return output


def sha256_hex(data):
    return hashlib.sha256(bytes(data)).hexdigest()


def run_catalytic_dft(tape_initial, input_vector, twiddles, involution_mode="xor",
                      apply_restore=True):
    """Run the deterministic finite-array catalytic DFT prototype."""
    if len(tape_initial) != N or any(not isinstance(v, int) or not (0 <= v <= 255) for v in tape_initial):
        raise ValueError("tape must be N bytes in 0..255")
    if len(input_vector) != N or any(not isinstance(v, int) or not (0 <= v < P) for v in input_vector):
        raise ValueError("input vector must be N field entries in 0..P-1")
    if len(twiddles) != N or any(not isinstance(v, int) or not (0 <= v < P) for v in twiddles):
        raise ValueError("twiddles must be N field entries in 0..P-1")

    tape = bytearray(tape_initial)
    sha_before = sha256_hex(tape)
    meter = CleanMeter()
    ops = OpCounter()
    emitted = []

    for k in range(N):
        meter.acquire(INDEX_BITS)   # k
        meter.acquire(FIELD_BITS)   # acc
        acc = 0
        for n in range(N):
            meter.acquire(INDEX_BITS)  # n
            meter.acquire(FIELD_BITS)  # term
            term = (input_vector[n] * twiddles[(k * n) % N]) % P
            ops.field_mul += 1
            acc = (acc + term) % P
            ops.field_add += 1
            meter.release(FIELD_BITS)  # term
            meter.release(INDEX_BITS)  # n

        # Borrow dirty tape byte k: snapshot its exact raw byte.
        meter.acquire(BYTE_BITS)  # baseline
        baseline = tape[k]
        ops.tape_reads += 1

        # Forward involution disturbance of dirty byte k with mask c_k = acc.
        apply_tape_involution(tape, k, acc, involution_mode, meter, ops)

        # Live readout from the disturbed tape plus dirty baseline.
        meter.acquire(BYTE_BITS)  # observed
        observed = tape[k]
        ops.tape_reads += 1
        meter.acquire(FIELD_BITS)  # live answer
        live_answer = (observed ^ baseline) % P
        ops.extract_xors += 1
        emitted.append(live_answer)
        meter.release(FIELD_BITS)  # live answer
        meter.release(BYTE_BITS)   # observed
        meter.release(BYTE_BITS)   # baseline

        # Uncompute with the same self-inverse map restores the exact byte.
        if apply_restore:
            apply_tape_involution(tape, k, acc, involution_mode, meter, ops)

        meter.release(FIELD_BITS)  # acc
        meter.release(INDEX_BITS)  # k

    if meter.current != 0:
        raise RuntimeError("clean meter not balanced")

    sha_after = sha256_hex(tape)
    return {
        "tape_before": bytes(tape_initial),
        "tape_after": bytes(tape),
        "sha256_before": sha_before,
        "sha256_after": sha_after,
        "restoration_sha256_ok": sha_before == sha_after and bytes(tape) == bytes(tape_initial),
        "emitted": emitted,
        "clean_peak_bits": meter.peak,
        "catalytic_bytes": len(tape),
        "catalytic_bits": len(tape) * BYTE_BITS,
        "operations": ops.as_dict(),
        "operation_count": ops.total(),
    }


def nonzero_tape_from_seed(label, length):
    """Deterministic arbitrary non-zero bytes derived from SHA-256."""
    result = bytearray()
    counter = 0
    while len(result) < length:
        block = hashlib.sha256((label + ":" + str(counter)).encode("ascii")).digest()
        for value in block:
            if value != 0:
                result.append(value)
                if len(result) == length:
                    break
        counter += 1
    return bytes(result)


def main():
    reference = direct_dft_reference(X_INPUT, OMEGA)
    reference_wrong_root = direct_dft_reference(X_INPUT, WRONG_ROOT)

    phase_checks = {}
    failures = []

    def record(name, condition):
        phase_checks[name] = "PASS" if condition else "FAIL"
        if not condition:
            failures.append(name)
        return bool(condition)

    # Verify exact field/root facts without floats.
    record("field_omega_order_8", pow(OMEGA, N, P) == 1 and pow(OMEGA, N // 2, P) == P - 1)
    record("wrong_root_is_distinct_order_8", WRONG_ROOT != OMEGA
           and pow(WRONG_ROOT, N, P) == 1 and pow(WRONG_ROOT, N // 2, P) == P - 1)
    record("test_vector_outputs_nonzero", all(0 < v < P for v in reference))
    record("wrong_root_output_differs", reference_wrong_root != reference)

    # Check the involution identities over the whole byte domain.
    xor_self_inverse = all(
        xor_mask_involution(xor_mask_involution(b, m), m) == b
        for b in range(256) for m in range(P)
    )
    wrong_self_inverse = all(
        wrong_nibble_involution(wrong_nibble_involution(b, m), m) == b
        for b in range(256) for m in range(P)
    )
    record("xor_involution_self_inverse", xor_self_inverse)
    record("wrong_nibble_involution_self_inverse", wrong_self_inverse)

    # Positive runs over multiple deterministic arbitrary non-zero dirty tapes.
    tapes = [
        ("ascending_1_to_8", bytes(range(1, N + 1))),
        ("all_ones", bytes([1] * N)),
        ("all_255", bytes([255] * N)),
        ("sha256_seeded_nonzero", nonzero_tape_from_seed("catalytic-dft-2026", N)),
    ]
    positive_cases = []
    primary = None
    for name, tape_initial in tapes:
        result = run_catalytic_dft(
            tape_initial, X_INPUT, TWIDDLES_CORRECT, involution_mode="xor",
            apply_restore=True,
        )
        live_ok = result["emitted"] == reference
        nonzero_ok = all(byte_value != 0 for byte_value in tape_initial)
        # Verify the forward pass actually changed dirty bytes rather than
        # hashing an untouched tape. Changed writes happen in forward+restore;
        # count distinct forward changes by recomputing a forward-only check.
        forward_only = run_catalytic_dft(
            tape_initial, X_INPUT, TWIDDLES_CORRECT, involution_mode="xor",
            apply_restore=False,
        )
        disturbed_count = sum(
            1 for before, after in zip(tape_initial, forward_only["tape_after"])
            if before != after
        )
        case = {
            "tape_name": name,
            "tape_initial": list(tape_initial),
            "tape_initial_nonzero": nonzero_ok,
            "sha256_before": result["sha256_before"],
            "sha256_after": result["sha256_after"],
            "restoration_sha256_ok": result["restoration_sha256_ok"],
            "live_emitted": result["emitted"],
            "correctness_vs_direct_o_n2": live_ok,
            "disturbed_cells_forward": disturbed_count,
            "clean_peak_bits": result["clean_peak_bits"],
            "catalytic_bits": result["catalytic_bits"],
            "operation_count": result["operation_count"],
        }
        positive_cases.append(case)
        if primary is None:
            primary = (result, live_ok, disturbed_count, nonzero_ok, forward_only)

        record("positive_nonzero_tape_" + name, nonzero_ok)
        record("positive_restoration_" + name, result["restoration_sha256_ok"])
        record("positive_live_answer_" + name, live_ok)
        record("positive_tape_disturbed_" + name, disturbed_count > 0)

    primary_result, primary_live_ok, primary_disturbed, primary_nonzero, primary_forward = primary

    # Negative control (a): omit the inverse/uncompute step.
    omitted = run_catalytic_dft(
        tapes[0][1], X_INPUT, TWIDDLES_CORRECT, involution_mode="xor",
        apply_restore=False,
    )
    omitted_live_ok = omitted["emitted"] == reference
    record("omitted_inverse_fails_restoration", not omitted["restoration_sha256_ok"])
    record("omitted_inverse_changed_tape", omitted["tape_after"] != omitted["tape_before"])

    # Negative control (b): wrong but self-inverse byte involution W_m.
    wrong = run_catalytic_dft(
        tapes[0][1], X_INPUT, TWIDDLES_CORRECT, involution_mode="wrong_nibble",
        apply_restore=True,
    )
    wrong_live_ok = wrong["emitted"] == reference
    wrong_rejected = wrong["restoration_sha256_ok"] and not wrong_live_ok
    record("wrong_involution_passes_sha256_restoration", wrong["restoration_sha256_ok"])
    record("wrong_involution_fails_live_answer", not wrong_live_ok)
    record("wrong_involution_rejected", wrong_rejected)

    # High-nibble tape control: W_m(b) XOR b is always a multiple of 17, so the
    # incorrect live answer is universally the all-zero vector; verify this
    # structural identity and that a high-nibble tape still restores/rejects.
    nibble_diff_multiple_17 = all(
        (wrong_nibble_involution(b, m) ^ b) % P == 0
        for b in range(256) for m in range(P)
    )
    record("wrong_involution_difference_always_multiple_17", nibble_diff_multiple_17)
    wrong_high_tape = bytes([0x80 + i for i in range(N)])
    wrong_high = run_catalytic_dft(
        wrong_high_tape, X_INPUT, TWIDDLES_CORRECT, involution_mode="wrong_nibble",
        apply_restore=True,
    )
    wrong_high_live_ok = wrong_high["emitted"] == reference
    wrong_high_rejected = wrong_high["restoration_sha256_ok"] and not wrong_high_live_ok
    record("wrong_involution_high_nibble_passes_sha256", wrong_high["restoration_sha256_ok"])
    record("wrong_involution_high_nibble_fails_live_answer", not wrong_high_live_ok)
    record("wrong_involution_high_nibble_rejected", wrong_high_rejected)

    # Extra orientation check: wrong-root involution parameters still restore
    # bytes by self-inverse XOR masks, but yield wrong live answers.
    wrong_root = run_catalytic_dft(
        tapes[0][1], X_INPUT, TWIDDLES_WRONG_ROOT, involution_mode="xor",
        apply_restore=True,
    )
    wrong_root_live_ok = wrong_root["emitted"] == reference
    wrong_root_rejected = wrong_root["restoration_sha256_ok"] and not wrong_root_live_ok
    record("wrong_root_involution_passes_sha256_restoration",
           wrong_root["restoration_sha256_ok"])
    record("wrong_root_involution_fails_live_answer", not wrong_root_live_ok)
    record("wrong_root_involution_rejected", wrong_root_rejected)

    clean_peak = primary_result["clean_peak_bits"]
    catalytic_bits = primary_result["catalytic_bits"]
    operation_count = primary_result["operation_count"]
    record("clean_peak_bits_below_catalytic_bits", clean_peak < catalytic_bits)
    record("primary_restoration_ok", primary_result["restoration_sha256_ok"])
    record("primary_live_answer_ok", primary_live_ok)

    all_cases_ok = all(
        case["restoration_sha256_ok"]
        and case["correctness_vs_direct_o_n2"]
        and case["tape_initial_nonzero"]
        and case["disturbed_cells_forward"] > 0
        for case in positive_cases
    )
    record("all_nonzero_tape_cases_ok", all_cases_ok)

    pass_all = not failures

    summary = {
        "prototype": "catalytic_dft_control",
        "N": N,
        "p": P,
        "omega": OMEGA,
        "wrong_root": WRONG_ROOT,
        "catalytic_bits": catalytic_bits,
        "catalytic_bytes": primary_result["catalytic_bytes"],
        "clean_peak_bits": clean_peak,
        "output_bits_streamed_total": OUTPUT_BITS,
        "input_bits_readonly": INPUT_BITS,
        "clean_peak_bits_if_output_materialized_in_clean": clean_peak + (N - 1) * FIELD_BITS,
        "operation_count": operation_count,
        "operation_count_scope": "field_mul + field_add + tape_reads + tape_writes + extract_xors only; excludes loop control, twiddle lookup, combinational XOR/permutation constants, SHA-256",
        "operations": primary_result["operations"],
        "correctness_vs_direct_o_n2": primary_live_ok,
        "restoration_sha256_ok": primary_result["restoration_sha256_ok"],
        "sha256_before": primary_result["sha256_before"],
        "sha256_after": primary_result["sha256_after"],
        "expected_dft": reference,
        "live_dft": primary_result["emitted"],
        "tape_disturbed_cells_forward": primary_disturbed,
        "primary_tape_initial_nonzero": primary_nonzero,
        "positive_cases": positive_cases,
        "negative_controls": {
            "omitted_inverse": {
                "restoration_sha256_ok": omitted["restoration_sha256_ok"],
                "live_answer_ok": omitted_live_ok,
                "sha256_before": omitted["sha256_before"],
                "sha256_after": omitted["sha256_after"],
                "behaved_as_expected": not omitted["restoration_sha256_ok"],
                "restoration_failed_as_expected": not omitted["restoration_sha256_ok"],
                "operation_count": omitted["operation_count"],
            },
            "wrong_involution": {
                "description": "self-inverse nibble-swap-conjugated byte map W_m; W_m(b) XOR b = S(c) XOR c is always a multiple of 17 for c=b XOR m, so the mod-17 live answer collapses to all zeros; high-nibble tape separately checks restoration/rejection",
                "restoration_sha256_ok": wrong["restoration_sha256_ok"],
                "live_answer_ok": wrong_live_ok,
                "sha256_before": wrong["sha256_before"],
                "sha256_after": wrong["sha256_after"],
                "live_emitted": wrong["emitted"],
                "behaved_as_expected": wrong_rejected,
                "rejected": wrong_rejected,
                "operation_count": wrong["operation_count"],
                "high_nibble_tape": list(wrong_high_tape),
                "high_nibble_live_emitted": wrong_high["emitted"],
                "high_nibble_restoration_sha256_ok": wrong_high["restoration_sha256_ok"],
                "high_nibble_rejected": wrong_high_rejected,
            },
            "wrong_root_involution": {
                "description": "self-inverse XOR masks parameterized by wrong primitive root omega^3=15",
                "restoration_sha256_ok": wrong_root["restoration_sha256_ok"],
                "live_answer_ok": wrong_root_live_ok,
                "sha256_before": wrong_root["sha256_before"],
                "sha256_after": wrong_root["sha256_after"],
                "live_emitted": wrong_root["emitted"],
                "behaved_as_expected": wrong_root_rejected,
                "rejected": wrong_root_rejected,
                "operation_count": wrong_root["operation_count"],
            },
        },
        "wrong_involution_check": "PASS" if wrong_rejected and wrong_root_rejected else "FAIL",
        "assertions": phase_checks,
        "failures": failures,
        "PASS": pass_all,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if pass_all else 1


if __name__ == "__main__":
    sys.exit(main())
