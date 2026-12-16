"""Catalytic POW2 control prototype based on arXiv:2610.15554.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -W error active/c_wall_2_multitape/catalytic_2026/pow2_control.py
MOONSHOT_BRANCH: catalytic_pow2_control
CORE_TARGET: CLL-vs-LL witness POW2 via the arXiv:2610.15554 two-phase catalytic counter
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite executable calibration prototype; no Wall-2 crossing or asymptotic separation is claimed here
HARDWARE DEPENDENCY: none
GEOMETRY: unary input stream plus dirty packed bit counter with reversible bit-serial carry/borrow
TAPE-NATIVE LOOP: borrow dirty tape, Inc/Dec disturb, extract bit/carry answer, uncompute, verify SHA-256

Paper construction (Bhardwaj, "Unconditional Separation between LL and CLL",
arXiv:2610.15554v2, Theorem 3.1):
  The catalytic tape is an arbitrary dirty binary counter L.  Inc(b) sweeps
  the unary input once and adds 1 modulo 2^(b+1) per input symbol; Dec(b)
  sweeps once and subtracts 1 modulo 2^(b+1).  Phase 1 finds v = nu_2(n) by
  testing whether bit b changes across Inc(b)/Dec(b).  Phase 2 reads bit v,
  performs Inc(v), counts carries discarded at cell v up to 2, performs
  Dec(v), and accepts iff the bit equals the carry count.  Every Inc has a
  matching Dec, so every visited catalytic cell is restored.

What is simulated faithfully:
  - Unary input 1^n followed by END is exposed to the controller only through
    read_symbol() and rewind(); no public length accessor or numeric n is
    passed.  Private Python attributes (_total/_remaining/_n_bits) are not an
    isolation boundary; main() statically audits the controller/helper AST to
    reject private-length, bit_length, or len access on stream/tape.  op_count
    excludes the O(n) backward head sweep of rewind(); rewind_symbol_cost_excluded
    records n per rewind separately (two-way read-only input tape as in the
    paper's model).
  - Inc(b) and Dec(b) are bit-serial carry/borrow sweeps over the streamed
    input, touching only catalytic cells 0..b.
  - The catalytic tape has c(n) = max(1, n.bit_length()) bits (the paper's
    visited bound v+1 <= floor(log2 n)+1), packed into ceil(c(n)/8) bytes.
    All bits, including unused high bits in the last byte, start dirty and
    are hashed with SHA-256 before and after.
  - Clean work space is metered explicitly as monotonic bit-cell allocation
    for six logical work registers: b, v, head_pos (binary counter for the
    catalytic head), x (1 bit), y (2 bit saturating carry counter).  Peak
    clean bits in this model are 3 * counter_bits(v) + 3, equal to
    3 * max(1, bit_length(v)) + 3, which is O(log log n).  Finite control states
    are not counted, as in the standard TM space model.

Honest simulation limits:
  - This is a Python register/tape-bit simulation, not a literal TM tape-cell
    simulation; Python control flow and the harness's dirty-byte buffers are
    not claimed to be hardware cells.
  - op_count sums input symbol reads (including END markers), catalytic bit
    reads, catalytic bit writes, and clean-register touches; rewinds are
    reported separately.
  - Finite tests over 31 n values x 4 dirty patterns = 124 cases per mode
    verify the executable control, restoration, and negative controls only
    (not every n in 1..1024).  They do NOT prove the paper's asymptotic
    separation, the lower bound (Section 4), or unbounded behavior.  At these small n the clean-bit constant can exceed the
    catalytic-bit count; asymptotic O(log log n) vs O(log n) is a theorem in
    the paper, not a finite-run claim here.

Negative controls:
  - omit_final_dec: skip the final Dec(v) in Phase 2.  The remaining Inc(v)
    toggles bit v (n mod 2^(v+1) = 2^v), so SHA-256 restoration must fail.
  - wrong_involution: apply the self-inverse toggle W = flip bit v between
    reading x and Inc(v), then apply the same W after Dec(v).  Since
    W(W(.)) = identity and Inc/Dec are true inverses, the catalytic bytes
    restore exactly and pass SHA-256, but the live answer mismatches in
    several cases: all power-of-two cases are wrongly rejected and seven
    non-power cases become false accepts (observed 51/124 mismatches).  This
    mirrors the anti-illusion checks in NEO-20261216042306 and
    NEON-20261216035506: exact return does not certify a correct live answer.
"""
import ast
import hashlib
import inspect
import json
import sys


def counter_bits(value):
    value = int(value)
    if value < 0:
        raise ValueError("counter value must be non-negative")
    return max(1, value.bit_length())


class UnaryStream:
    """Unary input exposed only as read_symbol() -> '1'|'END' plus rewind()."""

    __slots__ = ("_total", "_remaining", "reads", "rewinds")

    def __init__(self, n):
        if n < 1:
            raise ValueError("unary input length must be >= 1")
        self._total = n
        self._remaining = n
        self.reads = 0
        self.rewinds = 0

    def rewind(self):
        self._remaining = self._total
        self.rewinds += 1

    def read_symbol(self):
        self.reads += 1
        if self._remaining > 0:
            self._remaining -= 1
            return "1"
        return "END"


class CatalyticTape:
    """Packed-bit dirty catalytic tape with internal access counters."""

    __slots__ = ("_buf", "_n_bits", "reads", "writes", "mutations",
                 "max_cell_plus_one")

    def __init__(self, n_bits, initial_bytes):
        if n_bits < 1:
            raise ValueError("catalytic tape needs at least one bit")
        byte_len = (n_bits + 7) // 8
        if len(initial_bytes) != byte_len:
            raise ValueError("initial catalytic bytes do not match bit capacity")
        self._buf = bytearray(initial_bytes)
        self._n_bits = n_bits
        self.reads = 0
        self.writes = 0
        self.mutations = 0
        self.max_cell_plus_one = 0

    def _checked_index(self, index):
        if index < 0 or index >= self._n_bits:
            raise IndexError("catalytic cell index out of bounds")
        if index + 1 > self.max_cell_plus_one:
            self.max_cell_plus_one = index + 1
        return index

    def get_bit(self, index):
        index = self._checked_index(index)
        self.reads += 1
        return (self._buf[index >> 3] >> (index & 7)) & 1

    def set_bit(self, index, value):
        index = self._checked_index(index)
        byte_index = index >> 3
        mask = 1 << (index & 7)
        old = (self._buf[byte_index] >> (index & 7)) & 1
        value = 1 if value else 0
        if value:
            self._buf[byte_index] |= mask
        else:
            self._buf[byte_index] &= 255 ^ mask
        self.writes += 1
        if old != value:
            self.mutations += 1

    def flip_bit(self, index):
        index = self._checked_index(index)
        self._buf[index >> 3] ^= 1 << (index & 7)
        self.writes += 1
        self.mutations += 1

    def snapshot_bytes(self):
        return bytes(self._buf)


class CleanMeter:
    """Monotonic bit-cell meter for named logical clean work registers."""

    __slots__ = ("allocated", "live_bits", "peak_bits", "touches")

    def __init__(self):
        self.allocated = {}
        self.live_bits = 0
        self.peak_bits = 0
        self.touches = 0

    def touch(self, name, width):
        if width < 1:
            raise ValueError("register width must be at least one bit")
        self.touches += 1
        old = self.allocated.get(name, 0)
        if width > old:
            self.allocated[name] = width
            self.live_bits += width - old
            if self.live_bits > self.peak_bits:
                self.peak_bits = self.live_bits


def _move_head_to_zero(meter, pos):
    while pos > 0:
        pos -= 1
        meter.touch("head_pos", counter_bits(pos))
    meter.touch("head_pos", 1)
    return 0


def _read_catalytic_bit(tape, meter, index):
    pos = 0
    meter.touch("head_pos", 1)
    while pos < index:
        pos += 1
        meter.touch("head_pos", counter_bits(pos))
    bit = tape.get_bit(pos)
    _move_head_to_zero(meter, pos)
    return bit


def _flip_catalytic_bit(tape, meter, index):
    pos = 0
    meter.touch("head_pos", 1)
    while pos < index:
        pos += 1
        meter.touch("head_pos", counter_bits(pos))
    tape.flip_bit(pos)
    _move_head_to_zero(meter, pos)


def _increment_counter(stream, tape, meter, b, count_carries):
    carries = 0
    if count_carries:
        meter.touch("y", 2)
    stream.rewind()
    while True:
        symbol = stream.read_symbol()
        if symbol == "END":
            break
        if symbol != "1":
            raise RuntimeError("unexpected unary stream symbol")
        pos = 0
        meter.touch("head_pos", 1)
        while True:
            bit = tape.get_bit(pos)
            if bit == 1:
                tape.set_bit(pos, 0)
                if pos == b:
                    if count_carries:
                        if carries < 2:
                            carries += 1
                        meter.touch("y", 2)
                    break
                pos += 1
                meter.touch("head_pos", counter_bits(pos))
            else:
                tape.set_bit(pos, 1)
                break
        _move_head_to_zero(meter, pos)
    return carries


def _decrement_counter(stream, tape, meter, b):
    stream.rewind()
    while True:
        symbol = stream.read_symbol()
        if symbol == "END":
            break
        if symbol != "1":
            raise RuntimeError("unexpected unary stream symbol")
        pos = 0
        meter.touch("head_pos", 1)
        while True:
            bit = tape.get_bit(pos)
            if bit == 0:
                tape.set_bit(pos, 1)
                if pos == b:
                    break
                pos += 1
                meter.touch("head_pos", counter_bits(pos))
            else:
                tape.set_bit(pos, 0)
                break
        _move_head_to_zero(meter, pos)


def decide_pow2(stream, tape, meter, mode="normal"):
    """Paper Theorem 3.1 controller; never receives n or a length accessor."""
    if mode not in ("normal", "omit_final_dec", "wrong_involution"):
        raise ValueError("unknown mode")

    b = 0
    meter.touch("b", counter_bits(b))
    while True:
        x = _read_catalytic_bit(tape, meter, b)
        meter.touch("x", 1)
        _increment_counter(stream, tape, meter, b, False)
        y = _read_catalytic_bit(tape, meter, b)
        meter.touch("y", 2)
        _decrement_counter(stream, tape, meter, b)
        if x != y:
            v = b
            meter.touch("v", counter_bits(v))
            break
        b += 1
        meter.touch("b", counter_bits(b))

    x = _read_catalytic_bit(tape, meter, v)
    meter.touch("x", 1)
    if mode == "wrong_involution":
        _flip_catalytic_bit(tape, meter, v)
    y = _increment_counter(stream, tape, meter, v, True)
    meter.touch("y", 2)
    if mode != "omit_final_dec":
        _decrement_counter(stream, tape, meter, v)
    if mode == "wrong_involution":
        _flip_catalytic_bit(tape, meter, v)
    return x == y


def live_truth_is_pow2(n):
    """Independent live oracle; not used by the controller."""
    return n >= 1 and (n & (n - 1)) == 0


def expected_nu2(n):
    n = int(n)
    if n < 1:
        raise ValueError("expected_nu2 requires n >= 1")
    v = 0
    while (n & 1) == 0:
        v += 1
        n >>= 1
    return v


def dirty_bytes_for(n, pattern):
    bits = max(1, n.bit_length())
    byte_len = (bits + 7) // 8
    if pattern == "zeros":
        return bytes(byte_len)
    if pattern == "ones":
        return bytes([0xFF]) * byte_len
    if pattern == "a5":
        return bytes([0xA5]) * byte_len
    if pattern == "seeded":
        seed = ("pow2-dirty:%d" % n).encode("ascii")
        return hashlib.sha256(seed).digest()[:byte_len]
    raise ValueError("unknown dirty pattern")


def run_case(n, pattern, mode):
    bits = max(1, n.bit_length())
    byte_len = (bits + 7) // 8
    dirty = dirty_bytes_for(n, pattern)
    pristine_sha = hashlib.sha256(dirty).hexdigest()
    stream = UnaryStream(n)
    tape = CatalyticTape(bits, dirty)
    meter = CleanMeter()
    accepted = decide_pow2(stream, tape, meter, mode=mode)
    restored = tape.snapshot_bytes()
    restored_sha = hashlib.sha256(restored).hexdigest()
    truth = live_truth_is_pow2(n)
    v_expected = expected_nu2(n)
    total_ops = stream.reads + tape.reads + tape.writes + meter.touches
    result = {
        "mode": mode,
        "n": n,
        "dirty_pattern": pattern,
        "dirty_sha256": pristine_sha,
        "restored_sha256": restored_sha,
        "exact_restore": (restored == dirty and restored_sha == pristine_sha),
        "accepted": bool(accepted),
        "expected_power_of_two": bool(truth),
        "live_answer_match": (bool(accepted) == bool(truth)),
        "catalytic_bits": bits,
        "catalytic_bytes": byte_len,
        "catalytic_cells_visited": tape.max_cell_plus_one,
        "catalytic_mutations": tape.mutations,
        "disturbed_during_compute": tape.mutations > 0,
        "clean_peak_bits": meter.peak_bits,
        "clean_register_widths": dict(meter.allocated),
        "clean_peak_formula_bound_bits": 3 * counter_bits(v_expected) + 3,
        "input_rewinds": stream.rewinds,
        "op_count": total_ops,
        "op_breakdown": {
            "input_reads": stream.reads,
            "catalytic_reads": tape.reads,
            "catalytic_writes": tape.writes,
            "clean_register_touches": meter.touches,
        },
    }
    if mode == "omit_final_dec":
        toggled = bytearray(dirty)
        toggled[v_expected >> 3] ^= 1 << (v_expected & 7)
        result["differs_only_by_toggle_of_bit_v"] = (restored == bytes(toggled))
        result["v_expected"] = v_expected
    if mode == "wrong_involution":
        result["involution_bit_v"] = tape.max_cell_plus_one - 1
    result["rewind_symbol_cost_excluded"] = n * stream.rewinds
    return result


def main():
    powers = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    nonpowers = [3, 5, 6, 7, 9, 12, 15, 18, 24, 31, 33, 63, 100, 127,
                 129, 255, 257, 511, 513, 1000]
    all_n = sorted(set(powers + nonpowers))
    patterns = ["zeros", "ones", "a5", "seeded"]

    positive_cases = []
    for n in all_n:
        for pattern in patterns:
            positive_cases.append(run_case(n, pattern, "normal"))

    omit_cases = []
    wrong_cases = []
    for n in all_n:
        for pattern in patterns:
            omit_cases.append(run_case(n, pattern, "omit_final_dec"))
            wrong_cases.append(run_case(n, pattern, "wrong_involution"))

    replay_specs = [(1, "seeded"), (2, "ones"), (4, "a5"), (6, "zeros"),
                    (18, "seeded"), (64, "ones"), (100, "a5"), (1024, "seeded")]
    replay_results = []
    replay_ok = True
    positive_index = {(c["n"], c["dirty_pattern"]): c for c in positive_cases}
    for n, pattern in replay_specs:
        rerun = run_case(n, pattern, "normal")
        original = positive_index[(n, pattern)]
        fields = ("accepted", "exact_restore", "dirty_sha256",
                  "restored_sha256", "clean_peak_bits", "op_count",
                  "catalytic_cells_visited", "catalytic_mutations")
        same = all(rerun[f] == original[f] for f in fields)
        replay_ok = replay_ok and same
        replay_results.append({
            "n": n, "dirty_pattern": pattern, "identical": same,
            "op_count": rerun["op_count"],
            "restored_sha256": rerun["restored_sha256"],
        })

    positive_all_restore = all(c["exact_restore"] for c in positive_cases)
    positive_all_answers = all(c["live_answer_match"] for c in positive_cases)
    positive_all_disturbed = all(c["disturbed_during_compute"] for c in positive_cases)
    positive_all_clean_bounded = all(
        c["clean_peak_bits"] <= c["clean_peak_formula_bound_bits"]
        for c in positive_cases
    )
    positive_clean_exact_model = all(
        c["clean_peak_bits"] == c["clean_peak_formula_bound_bits"]
        and sum(c["clean_register_widths"].values()) == c["clean_peak_bits"]
        for c in positive_cases
    )
    positive_all_cat_within = all(
        c["catalytic_cells_visited"] <= c["catalytic_bits"]
        and c["catalytic_cells_visited"] == expected_nu2(c["n"]) + 1
        for c in positive_cases
    )
    max_clean_peak = max(c["clean_peak_bits"] for c in positive_cases)
    max_catalytic_bits = max(c["catalytic_bits"] for c in positive_cases)
    total_positive_ops = sum(c["op_count"] for c in positive_cases)

    omit_all_restore_fail = all(
        (not c["exact_restore"]) and (c["restored_sha256"] != c["dirty_sha256"])
        for c in omit_cases
    )
    omit_all_answers_correct = all(c["live_answer_match"] for c in omit_cases)
    omit_all_single_toggle = all(c["differs_only_by_toggle_of_bit_v"] for c in omit_cases)

    wrong_all_restore = all(c["exact_restore"] for c in wrong_cases)
    wrong_mismatches = [c for c in wrong_cases if not c["live_answer_match"]]
    wrong_caught = len(wrong_mismatches) > 0
    wrong_power_cases = [c for c in wrong_cases if c["expected_power_of_two"]]
    wrong_all_powers_fail = (
        len(wrong_power_cases) > 0
        and all(not c["live_answer_match"] for c in wrong_power_cases)
    )
    wrong_all_sha_equal = all(
        c["restored_sha256"] == c["dirty_sha256"] for c in wrong_cases
    )

    controller_args = decide_pow2.__code__.co_varnames[
        :decide_pow2.__code__.co_argcount
    ]
    forbidden_attrs = {"_total", "_remaining", "_n_bits", "bit_length", "__len__"}
    controlled = [decide_pow2, _increment_counter, _decrement_counter,
                  _read_catalytic_bit, _flip_catalytic_bit]
    found_forbidden = set()
    for fn in controlled:
        tree = ast.parse(inspect.getsource(fn))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                found_forbidden.add(node.attr)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "len":
                found_forbidden.add("len()")
    interface_ok = (
        tuple(controller_args) == ("stream", "tape", "meter", "mode")
        and not hasattr(UnaryStream, "__len__")
        and not found_forbidden
    )

    assertion_specs = [
        ("controller_interface_hides_n", interface_ok,
         "controller args=%s; stream has no length accessor; controller AST forbidden=%s" % (controller_args, sorted(found_forbidden))),
        ("positive_all_exact_restore", positive_all_restore,
         "%d/%d cases restored bytes with matching SHA-256" % (
             sum(1 for c in positive_cases if c["exact_restore"]),
             len(positive_cases))),
        ("positive_all_live_answers", positive_all_answers,
         "%d/%d decisions match independent power-of-two oracle" % (
             sum(1 for c in positive_cases if c["live_answer_match"]),
             len(positive_cases))),
        ("positive_tape_disturbed", positive_all_disturbed,
         "all %d runs mutated catalytic bytes before restoring" % len(positive_cases)),
        ("positive_clean_peak_bounded", positive_all_clean_bounded and positive_clean_exact_model,
         "max clean peak=%d bits; all equal 3*max(1,bit_length(v))+3 (6..15 over these cases)" % max_clean_peak),
        ("positive_catalytic_visits_bounded", positive_all_cat_within,
         "max catalytic tape capacity=%d bits; every run visited exactly v+1 cells" % max_catalytic_bits),
        ("replay_determinism", replay_ok,
         "%d/%d sampled reruns identical in answer/hash/ops/space" % (
             sum(1 for r in replay_results if r["identical"]), len(replay_results))),
        ("omit_final_dec_fails_restore", omit_all_restore_fail,
         "%d/%d cases changed SHA-256 (expected restoration failure)" % (
             sum(1 for c in omit_cases if not c["exact_restore"]),
             len(omit_cases))),
        ("omit_final_dec_toggle_exactly_bit_v", omit_all_single_toggle,
         "all %d omitted-uncompute tapes differ by exactly one toggle of bit v" % len(omit_cases)),
        ("omit_final_dec_answers_still_correct", omit_all_answers_correct,
         "all %d answers remain correct while restoration fails" % len(omit_cases)),
        ("wrong_involution_passes_sha256", wrong_all_restore and wrong_all_sha_equal,
         "%d/%d cases restored exact bytes despite wrong involution" % (
             sum(1 for c in wrong_cases if c["exact_restore"]), len(wrong_cases))),
        ("wrong_involution_caught_by_live_answer", wrong_caught,
         "%d/%d answers mismatch independent oracle (all power cases wrong=%s)" % (
             len(wrong_mismatches), len(wrong_cases), wrong_all_powers_fail)),
        ("wrong_involution_all_powers_rejected", wrong_all_powers_fail,
         "%d/%d power-of-two cases wrongly rejected" % (
             sum(1 for c in wrong_power_cases if not c["live_answer_match"]),
             len(wrong_power_cases))),
    ]

    assertions = []
    for name, ok, detail in assertion_specs:
        status = "PASS" if ok else "FAIL"
        assertions.append({
            "name": name,
            "ok": bool(ok),
            "status": status,
            "text": "%s %s: %s" % (status, name, detail),
        })
    all_ok = all(a["ok"] for a in assertions)

    result = {
        "schema": "pow2_catalytic_control_v1",
        "paper": {
            "arxiv": "2610.15554",
            "title": "Unconditional Separation between LL and CLL",
            "author": "Shubham Bhardwaj",
            "upper_bound": "Theorem 3.1: O(log log n) clean, O(log n) catalytic bits for POW2",
            "lower_bound_note": "Section 4 lower bound is cited, not executed here",
        },
        "model": {
            "input": "1^n + END via read_symbol()/rewind(); no public length accessor or numeric n; private attrs not isolation",
            "catalytic_tape": "c(n)=max(1,n.bit_length()) packed dirty bits; SHA-256 over full byte buffer",
            "clean_meter": "monotonic bit-cell widths for b, v, head_pos, x(1), y(2); finite control not counted",
            "op_count": "input_reads + catalytic_reads + catalytic_writes + clean_register_touches; excludes O(n) rewind sweep reported separately",
            "scope": "finite executable control and restoration prototype over 31 n values x 4 patterns; not every n 1..1024 and not a proof of asymptotic separation",
        },
        "config": {
            "powers": powers,
            "nonpowers": nonpowers,
            "all_n": all_n,
            "dirty_patterns": patterns,
            "case_count_per_mode": len(all_n) * len(patterns),
            "note": "31 distinct n values (11 powers + 20 nonpowers), 4 patterns each = 124 cases per mode",
        },
        "summary": {
            "positive_case_count": len(positive_cases),
            "positive_all_exact_restore": positive_all_restore,
            "positive_all_live_answers": positive_all_answers,
            "max_clean_peak_bits": max_clean_peak,
            "max_catalytic_bits": max_catalytic_bits,
            "total_positive_ops": total_positive_ops,
            "negative_omit_case_count": len(omit_cases),
            "negative_wrong_involution_case_count": len(wrong_cases),
            "wrong_involution_live_mismatch_count": len(wrong_mismatches),
            "wrong_involution_power_cases": len(wrong_power_cases),
        },
        "positive_control": {
            "all_exact_restore": positive_all_restore,
            "all_answers_match_live_truth": positive_all_answers,
            "cases": positive_cases,
        },
        "negative_control_omit_uncompute": {
            "description": "Phase 2 omits final Dec(v); Inc(v) toggles bit v and SHA-256 restore must fail",
            "all_restorations_failed": omit_all_restore_fail,
            "all_answers_still_match_live_truth": omit_all_answers_correct,
            "all_differences_are_exact_toggle_of_bit_v": omit_all_single_toggle,
            "cases": omit_cases,
        },
        "negative_control_wrong_involution": {
            "description": "self-inverse toggle of bit v between x-read and Inc(v), applied again after Dec(v); 124/124 restore bytes but 51/124 live answers mismatch (44/44 powers wrongly rejected plus 7 non-power false accepts)",
            "all_exact_restore": wrong_all_restore and wrong_all_sha_equal,
            "live_answer_mismatch_count": len(wrong_mismatches),
            "caught_by_independent_live_answer_check": wrong_caught,
            "all_power_cases_wrongly_rejected": wrong_all_powers_fail,
            "cases": wrong_cases,
        },
        "replay_check": {
            "all_identical": replay_ok,
            "cases": replay_results,
        },
        "assertions": assertions,
        "printed_assertions": [a["text"] for a in assertions],
        "overall_status": "PASS" if all_ok else "FAIL",
    }
    print(json.dumps(result, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=True))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
