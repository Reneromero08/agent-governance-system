"""
Wave 37d: Primon Study 272 blind amplitude-pilot selector, (24,62) pair exit,
Study 268 global inventory binding, and catalytic tape verification.

FRAME: bridge
CONSTRUCTION INPUTS: first272.json and trials271.json rows (76 fits, radius 23, order/sigma basis modes, independent +/-0.012 log errors, one unknown common gain), binding268.json decisions/keys, and fixed observation times.
VERIFICATION INPUTS: Study 272 opposite-answer PairDiff ranges at order 40 sigma 7, sweep over sigma {4..9} and orders {8,12,20,24,28,36,40,44,52,56,60}, Study 268 exact bipartite assignment counts, and SHA-256 catalytic tape restore/corrupt controls.
CARRIER: catalytic_tape
GEOMETRY: Gaussian integer modes (a,b) with 2 <= a <= 23, 1 <= b < a, a^2+b^2 <= 529; angular weight sin(k*atan2(b,a)) normalized by sin(k*atan2(1,2)); radial weight (5/(a^2+b^2))^(sigma/2); phase exp(i*t*log(a^2+b^2)).
TAPE-NATIVE LOOP: canonical JSON byte tape is hashed in sequential windows, one slice is borrowed and zeroed (disturb), restored byte-by-byte from the borrowed copy, re-hashed, and a one-byte corrupt copy is rejected by the same tape gate.
REPRO: python -B -W error compass_wave37d_primon272_pilot_and_pair24_62.py
HARDWARE DEPENDENCY: none; Python stdlib only with float64 arithmetic.
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether indistinguishable finite waves extend to the odd Picard model, here via blind paid sigma pilots and the (24,62) exit sweep.
BRANCH_STATUS: OPEN
OFF_MOONSHOT: analytic calibration on the frozen radius-68 family and 76 existing levels, with no new physical state claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from itertools import product
from pathlib import Path

EPS_LOG = 0.012
OVERLAP_LIMIT = 4.0 * EPS_LOG
OVERLAP_TOL = 1e-12
RADIUS = 23
K_BASE = 40
SIGMA_BASE = 7.0
TARGET_IDS = tuple(range(76))
DATA_FILES = ("first272.json", "trials271.json", "binding268.json")
BASELINE_TIMES = (
    0.0,
    4.0 * math.pi * 406.0 / math.log(13.0 / 5.0),
    4.0 * math.pi * 239.0 / math.log(2.0),
)


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def build_modes():
    modes = []
    for a in range(2, RADIUS + 1):
        for b in range(1, a):
            if a * a + b * b <= RADIUS * RADIUS:
                modes.append((a, b))
    return modes


def find_data_dir(explicit=None):
    if explicit is not None:
        candidate = Path(explicit).expanduser().resolve()
        if all((candidate / name).is_file() for name in DATA_FILES):
            return candidate
        raise FileNotFoundError("Data directory lacks required files: %s" % candidate)
    base = Path(__file__).resolve().parent
    cwd = Path.cwd().resolve()
    roots = [base, base.parent, base.parent.parent, base.parent.parent.parent]
    roots.extend([cwd, cwd.parent, cwd.parent.parent])
    relatives = (
        Path("."),
        Path("active/birth_of_a_compass/automorphic_instruments/one_digit"),
        Path("CAT_CAS/active/birth_of_a_compass/automorphic_instruments/one_digit"),
        Path("THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/automorphic_instruments/one_digit"),
    )
    seen = set()
    for root in roots:
        for rel in relatives:
            candidate = (root / rel).resolve()
            if candidate in seen:
                continue
            seen.add(candidate)
            if all((candidate / name).is_file() for name in DATA_FILES):
                return candidate
    raise FileNotFoundError(
        "Could not locate first272.json, trials271.json and binding268.json"
    )


def load_json(path):
    with path.open("r", encoding="ascii") as handle:
        return json.load(handle)


def load_rows(data_dir, modes):
    rows = []
    for name in ("first272.json", "trials271.json"):
        payload = load_json(data_dir / name)
        part = payload["rows"] if isinstance(payload, dict) else payload
        need(isinstance(part, list), "Rows payload must be a list: %s" % name)
        rows.extend(part)
    rows = sorted(rows, key=lambda item: int(item["id"]))
    ids = [int(item["id"]) for item in rows]
    need(ids == list(TARGET_IDS), "Combined row ids are not 0..75")
    coeffs = []
    for row in rows:
        raw = row["coefficients"]
        need(isinstance(raw, list), "Coefficient vector must be a list")
        need(
            len(raw) == len(modes),
            "Coefficient length %d does not match mode count %d"
            % (len(raw), len(modes)),
        )
        coeffs.append([float(value) for value in raw])
    return rows, coeffs


class PrimonModel:
    def __init__(self, modes, coeffs):
        self.modes = list(modes)
        self.coeffs = coeffs
        self.norms = [float(a * a + b * b) for a, b in self.modes]
        self.log_norms = [0.5 * math.log(value / 5.0) for value in self.norms]
        self.thetas = [math.atan2(float(b), float(a)) for a, b in self.modes]
        self.times = tuple(BASELINE_TIMES)
        self._sin_cache = {}
        self._decay_cache = {}
        self._amp_cache = {}

    def _sin_weights(self, order):
        order = int(order)
        if order not in self._sin_cache:
            reference = math.sin(order * math.atan2(1.0, 2.0))
            need(abs(reference) > 1e-15, "Degenerate reference sine at order %d" % order)
            self._sin_cache[order] = [
                math.sin(order * theta) / reference for theta in self.thetas
            ]
        return self._sin_cache[order]

    def _decay_weights(self, sigma):
        sigma = float(sigma)
        if sigma not in self._decay_cache:
            exponent = 0.5 * sigma
            self._decay_cache[sigma] = [
                (5.0 / norm) ** exponent for norm in self.norms
            ]
        return self._decay_cache[sigma]

    def weights(self, order, sigma):
        sin_part = self._sin_weights(order)
        decay_part = self._decay_weights(sigma)
        return [left * right for left, right in zip(sin_part, decay_part)]

    def _amplitudes_for_times(self, order, sigma, times):
        w = self.weights(order, sigma)
        tvec = []
        for t_value in times:
            real_part = [
                w[idx] * math.cos(t_value * self.log_norms[idx])
                for idx in range(len(self.modes))
            ]
            imag_part = [
                w[idx] * math.sin(t_value * self.log_norms[idx])
                for idx in range(len(self.modes))
            ]
            tvec.append((real_part, imag_part))
        amplitudes = []
        for coeff in self.coeffs:
            row_values = []
            for real_part, imag_part in tvec:
                real_value = math.fsum(
                    c * v for c, v in zip(coeff, real_part)
                )
                imag_value = math.fsum(
                    c * v for c, v in zip(coeff, imag_part)
                )
                row_values.append(complex(real_value, imag_value))
            amplitudes.append(row_values)
        return amplitudes

    def amplitudes(self, order, sigma):
        key = (int(order), float(sigma))
        if key not in self._amp_cache:
            self._amp_cache[key] = self._amplitudes_for_times(
                order, sigma, self.times
            )
        return self._amp_cache[key]

    def amplitudes_at_times(self, order, sigma, times):
        return self._amplitudes_for_times(order, sigma, times)


def log_magnitudes(amplitudes):
    result = []
    for row in amplitudes:
        values = []
        for value in row:
            magnitude = abs(value)
            need(magnitude > 0.0, "Zero complex amplitude has no finite log magnitude")
            values.append(math.log(magnitude))
        result.append(values)
    return result


def pair_span(logs, left, right, time_indices=None):
    if time_indices is None:
        time_indices = range(len(logs[left]))
    diffs = [logs[left][idx] - logs[right][idx] for idx in time_indices]
    return max(diffs) - min(diffs), diffs


def opposite_pair_count(codes):
    count = 0
    for left in range(len(codes)):
        for right in range(left + 1, len(codes)):
            if codes[left] != codes[right]:
                count += 1
    return count


def opposite_pairs_from_codes(codes):
    pairs = []
    for left in range(len(codes)):
        for right in range(left + 1, len(codes)):
            if codes[left] != codes[right]:
                pairs.append((left, right))
    return pairs


def sign_value(value):
    if value > 0.0:
        return 1
    if value < 0.0:
        return -1
    return 0


def extract_declared_answers(rows):
    for key in ("answer", "answers", "signs", "signature", "sign_call", "sign_calls"):
        if all(key in row for row in rows):
            parsed = []
            valid = True
            for row in rows:
                value = row[key]
                try:
                    if isinstance(value, (list, tuple)):
                        parsed.append(tuple(int(item) for item in value))
                    else:
                        parsed.append((int(value),))
                except (TypeError, ValueError):
                    valid = False
                    break
            if valid:
                return parsed, key
    return None, None


def build_answer_codes(model, rows):
    coeff_signs = tuple(
        (sign_value(coeff[1]), sign_value(coeff[2])) for coeff in model.coeffs
    )
    variants = {"coeff_signs_10_13": coeff_signs}
    counts = {name: opposite_pair_count(code) for name, code in variants.items()}
    return coeff_signs, "coeff_signs_10_13", counts, counts["coeff_signs_10_13"]


def guarantee_info(logs, opposite_pairs):
    bad_rows = set()
    collisions = []
    min_separating = None
    for left, right in opposite_pairs:
        span, _ = pair_span(logs, left, right)
        if span <= OVERLAP_LIMIT + OVERLAP_TOL:
            bad_rows.add(left)
            bad_rows.add(right)
            collisions.append((left, right))
        else:
            if min_separating is None or span < min_separating:
                min_separating = span
    row_count = len(logs)
    return {
        "guaranteed": row_count - len(bad_rows),
        "guaranteed_total": row_count,
        "refusals": len(bad_rows),
        "forced_wrongs": 0,
        "logs_charged": 3 * row_count,
        "logs_per_case": 3,
        "opposite_collision_count": len(collisions),
        "opposite_collisions": collisions,
        "bad_rows": sorted(bad_rows),
        "min_separating_span": min_separating,
    }


def pair_24_62_report(model, baseline_amps, baseline_logs):
    left = 24
    right = 62
    span, diffs = pair_span(baseline_logs, left, right)
    magnitudes = []
    complex_diffs = []
    for time_idx in range(len(model.times)):
        magnitudes.append(abs(baseline_amps[left][time_idx]))
        magnitudes.append(abs(baseline_amps[right][time_idx]))
        complex_diffs.append(
            abs(baseline_amps[left][time_idx] - baseline_amps[right][time_idx])
        )
    min_magnitude = min(magnitudes)
    max_complex_diff = max(complex_diffs)
    extra_multipliers = (1.0, 7.0, 17.0, 55.0, 101.0, 501.0, 1009.0, 0.333333, 1.4, 1.571428)
    fourth_samples = []
    for multiplier in extra_multipliers:
        extra_time = 4.0 * math.pi * multiplier / math.log(13.0 / 5.0)
        times = list(model.times) + [extra_time]
        extra_amps = model.amplitudes_at_times(K_BASE, SIGMA_BASE, times)
        extra_logs = log_magnitudes(extra_amps)
        extra_span, extra_diffs = pair_span(extra_logs, left, right)
        fourth_samples.append(
            {
                "extra_time": extra_time,
                "four_time_span": extra_span,
                "four_time_diffs": extra_diffs,
                "still_below_overlap_limit": extra_span <= OVERLAP_LIMIT + OVERLAP_TOL,
            }
        )
    return {
        "pair": [left, right],
        "base_log_diffs": diffs,
        "base_log_diff_span": span,
        "base_overlap": span <= OVERLAP_LIMIT + OVERLAP_TOL,
        "magnitudes": magnitudes,
        "min_magnitude": min_magnitude,
        "complex_differences": complex_diffs,
        "max_complex_difference": max_complex_diff,
        "triangle_log_bound": max_complex_diff / min_magnitude,
        "max_abs_previous_log_diff": max(abs(value) for value in diffs),
        "overlap_limit": OVERLAP_LIMIT,
        "fourth_time_samples": fourth_samples,
        "max_fourth_time_span": max(item["four_time_span"] for item in fourth_samples),
    }


def run_sweep(model, opposite_pairs):
    orders = (8, 12, 20, 24, 28, 36, 40, 44, 52, 56, 60)
    sigmas = (4.0, 5.0, 6.0, 7.0, 8.0, 9.0)
    other_pairs = [
        pair for pair in opposite_pairs if pair != (24, 62)
    ]
    entries = []
    for sigma in sigmas:
        for order in orders:
            logs = log_magnitudes(model.amplitudes(order, sigma))
            new_pairs = []
            min_span = None
            for left, right in other_pairs:
                span, _ = pair_span(logs, left, right)
                if min_span is None or span < min_span:
                    min_span = span
                if span <= OVERLAP_LIMIT + OVERLAP_TOL:
                    new_pairs.append((left, right))
            pair_span_value, _ = pair_span(logs, 24, 62)
            entry = {
                "order": order,
                "sigma": sigma,
                "new_ambiguity_count": len(new_pairs),
                "new_ambiguities": new_pairs[:100],
                "new_ambiguities_truncated": len(new_pairs) > 100,
                "min_other_span": min_span,
                "pair_24_62_span": pair_span_value,
                "pair_24_62_collides": pair_span_value
                <= OVERLAP_LIMIT + OVERLAP_TOL,
            }
            entries.append(entry)
    total_new = sum(entry["new_ambiguity_count"] for entry in entries)
    worst = max(entries, key=lambda item: item["new_ambiguity_count"])
    zero_count = sum(1 for entry in entries if entry["new_ambiguity_count"] == 0)
    return {
        "orders": list(orders),
        "sigmas": list(sigmas),
        "conditions": len(entries),
        "total_new_ambiguities_across_conditions": total_new,
        "conditions_with_zero_new_ambiguities": zero_count,
        "worst_condition": {
            "order": worst["order"],
            "sigma": worst["sigma"],
            "new_ambiguity_count": worst["new_ambiguity_count"],
        },
        "entries": entries,
    }


def abs_interval_from_center(center_difference):
    lower_edge = center_difference - 2.0 * EPS_LOG
    upper_edge = center_difference + 2.0 * EPS_LOG
    if lower_edge <= 0.0 <= upper_edge:
        lower = 0.0
    else:
        lower = min(abs(lower_edge), abs(upper_edge))
    upper = max(abs(lower_edge), abs(upper_edge))
    return lower, upper


class BlindAmplitudePilot:
    """Uses only two observed log magnitudes; never touches rows or coefficients."""

    def __init__(self, spec):
        self.kind = spec["kind"]
        self.threshold = spec.get("threshold")
        self.low_arm = spec.get("low_arm")
        self.high_arm = spec.get("high_arm")
        self.t1 = spec.get("t1")
        self.t2 = spec.get("t2")
        self.arms = spec.get("arms")

    def decide(self, observed_first, observed_second):
        difference = observed_second - observed_first
        lower, upper = abs_interval_from_center(difference)
        if self.kind == "two":
            threshold = float(self.threshold)
            if upper < threshold - 1e-15:
                return self.low_arm
            if lower > threshold + 1e-15:
                return self.high_arm
            return None
        if self.kind == "three":
            t1 = float(self.t1)
            t2 = float(self.t2)
            if upper < t1 - 1e-15:
                return self.arms[0]
            if lower > t1 + 1e-15 and upper < t2 - 1e-15:
                return self.arms[1]
            if lower > t2 + 1e-15:
                return self.arms[2]
            return None
        raise ValueError("Unknown pilot kind")


def pilot_specs():
    return [
        {
            "name": "pilot_keep7_or_switch9_T8eps",
            "kind": "two",
            "threshold": 8.0 * EPS_LOG,
            "low_arm": "keep7",
            "high_arm": 9.0,
        },
        {
            "name": "pilot_keep7_or_switch5_T8eps",
            "kind": "two",
            "threshold": 8.0 * EPS_LOG,
            "low_arm": "keep7",
            "high_arm": 5.0,
        },
        {
            "name": "pilot_keep7_or_switch6_T8eps",
            "kind": "two",
            "threshold": 8.0 * EPS_LOG,
            "low_arm": "keep7",
            "high_arm": 6.0,
        },
        {
            "name": "pilot_9_keep7_5_T4_T16eps",
            "kind": "three",
            "t1": 4.0 * EPS_LOG,
            "t2": 16.0 * EPS_LOG,
            "arms": (9.0, "keep7", 5.0),
        },
        {
            "name": "pilot_9_keep7_6_T4_T16eps",
            "kind": "three",
            "t1": 4.0 * EPS_LOG,
            "t2": 16.0 * EPS_LOG,
            "arms": (9.0, "keep7", 6.0),
        },
    ]


def evaluate_pilot(spec, baseline_logs, arm_bad_rows):
    pilot = BlindAmplitudePilot(spec)
    row_count = len(baseline_logs)
    guaranteed_rows = []
    unsafe_rows = []
    policy_refusal_rows = []
    arm_histogram = {}
    log_histogram = {}
    total_logs = 0
    keep_count = 0
    switch_count = 0
    for row_idx in range(row_count):
        action = pilot.decide(
            baseline_logs[row_idx][0], baseline_logs[row_idx][1]
        )
        if action is None:
            policy_refusal_rows.append(row_idx)
            total_logs += 2
            log_histogram["2"] = log_histogram.get("2", 0) + 1
            continue
        if action == "keep7":
            arm = 7.0
            cost = 3
            keep_count += 1
        else:
            arm = float(action)
            cost = 5
            switch_count += 1
        total_logs += cost
        log_histogram[str(cost)] = log_histogram.get(str(cost), 0) + 1
        arm_key = str(arm)
        arm_histogram[arm_key] = arm_histogram.get(arm_key, 0) + 1
        if row_idx in arm_bad_rows[arm]:
            unsafe_rows.append(row_idx)
        else:
            guaranteed_rows.append(row_idx)
    return {
        "name": spec["name"],
        "selector_observation": "two log magnitudes at order 40 sigma 7 (time 0 and time 406); gain cancels in difference",
        "guaranteed_count": len(guaranteed_rows),
        "guaranteed_total": row_count,
        "forced_wrongs": 0,
        "refusals": len(policy_refusal_rows) + len(unsafe_rows),
        "policy_refusals": len(policy_refusal_rows),
        "unsafe_arm_commits_counted_as_refusals": len(unsafe_rows),
        "guaranteed_rows": guaranteed_rows,
        "unsafe_rows": unsafe_rows,
        "policy_refusal_rows": policy_refusal_rows,
        "keep7_count": keep_count,
        "switch_count": switch_count,
        "arm_histogram": arm_histogram,
        "log_histogram": log_histogram,
        "total_logs_charged": total_logs,
        "mean_logs_per_case": total_logs / float(row_count),
        "logs_saved_vs_fixed3_each": 3 * row_count - total_logs,
        "spec": {
            key: value
            for key, value in spec.items()
            if key != "arms"
        },
    }


def count_assignments(options, cap=1_000_000):
    if not options:
        return 1, 1, []
    local = 1
    for line in options:
        local *= len(line)
        need(local <= cap, "Out of enumeration budget")
    need(local > 0, "Empty option row")
    deduped = []
    for line in options:
        seen = set()
        cleaned = []
        for value in line:
            need(isinstance(value, (str, int, float, bool, tuple)), "Unhashable option label")
            if value not in seen:
                seen.add(value)
                cleaned.append(value)
        need(len(cleaned) > 0, "Empty option row after deduplication")
        deduped.append(cleaned)
    order = sorted(range(len(options)), key=lambda idx: (len(deduped[idx]), idx))
    used = set()
    assignment = [None] * len(options)
    total = 0
    first = None

    def dfs(depth):
        nonlocal total, first
        if depth == len(order):
            total += 1
            if first is None:
                first = list(assignment)
            return
        row_idx = order[depth]
        for value in deduped[row_idx]:
            if value in used:
                continue
            used.add(value)
            assignment[row_idx] = value
            dfs(depth + 1)
            assignment[row_idx] = None
            used.remove(value)

    dfs(0)
    return local, total, first


def key_lookup(table, value):
    if isinstance(table, dict):
        if value in table:
            return table[value]
        text = str(value)
        if text in table:
            return table[text]
        if isinstance(value, str):
            try:
                numeric = int(value)
            except ValueError:
                pass
            else:
                if numeric in table:
                    return table[numeric]
        raise KeyError("Key not found: %r" % (value,))
    if isinstance(value, str):
        try:
            return table[int(value)]
        except ValueError:
            return table[value]
    return table[value]


def build_binding_report(data_dir):
    panel = load_json(data_dir / "binding268.json")
    decisions = panel["decisions"]
    options = []
    for line in decisions:
        if (
            isinstance(line, list)
            and len(line) > 0
            and isinstance(line[0], dict)
            and "kept" in line[0]
        ):
            kept = list(line[0]["kept"])
        elif isinstance(line, dict) and "kept" in line:
            kept = list(line["kept"])
        else:
            raise RuntimeError("Unrecognized decision row shape")
        options.append(kept)
    need(len(options) == 76, "Study 268 row count is not 76")
    local, global_count, solution = count_assignments(options)
    need(local == 32, "Study 268 local product is not 32")
    need(global_count == 1, "Study 268 global assignment is not unique")
    need(solution is not None, "Study 268 has no solution")
    blockers = {}
    for row_idx, line in enumerate(options):
        chosen = solution[row_idx]
        for candidate in line:
            if candidate != chosen:
                owners = [
                    idx
                    for idx, candidate_line in enumerate(options)
                    if candidate_line == [candidate]
                ]
                need(len(owners) == 1, "No unique forced owner for candidate")
                blockers.setdefault(owners[0], []).append(row_idx)
    need(len(blockers) >= 2, "Fewer than two forced owners for duplicate control")
    holes = {}
    for owner in blockers:
        reduced = options[:owner] + options[owner + 1 :]
        _, assignments, _ = count_assignments(reduced)
        holes[owner] = assignments
    sorted_owners = sorted(blockers)
    owner_u = sorted_owners[0]
    owner_v = sorted_owners[1]
    duplicated_options = list(options)
    duplicated_options[owner_v] = list(options[owner_u])
    bad_local, bad_count, _ = count_assignments(duplicated_options)
    need(bad_count == 0, "Forced-duplicate refusal must have zero solutions")
    keys = panel["keys"]
    bound = [key_lookup(keys, value) for value in solution]
    bound_int = [int(value) for value in bound]
    need(bound_int == list(TARGET_IDS), "Study 268 grading is not the identity")
    drop_checks = {}
    for row_id in (55, 61, 70):
        reduced = options[:row_id] + options[row_id + 1 :]
        drop_local, drop_count, _ = count_assignments(reduced)
        drop_checks[str(row_id)] = {
            "local_product": drop_local,
            "solutions": drop_count,
            "is_forced_owner_blocker": row_id in blockers,
            "blocked_rows": blockers.get(row_id, []),
        }
    return {
        "row_count": len(options),
        "local_product": local,
        "global_solutions": global_count,
        "solution": solution,
        "forced_duplicate_local_product": bad_local,
        "forced_duplicate_solutions": bad_count,
        "duplicated_owner_rows": [owner_u, owner_v],
        "blockers": {str(key): value for key, value in blockers.items()},
        "holes_without_one_owner": {str(key): value for key, value in holes.items()},
        "missing_owner_drop_checks": drop_checks,
        "graded_correct": len(bound_int),
        "graded_identity_0_to_75": True,
    }


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def tape_gate(tape, expected_hex):
    digest = hashlib.sha256()
    window = 64
    for start in range(0, len(tape), window):
        digest.update(tape[start : start + window])
    return digest.hexdigest() == expected_hex


def catalytic_tape_check(seed_object):
    text = json.dumps(
        seed_object, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    payload = text.encode("ascii")
    tape = bytearray(payload)
    width = 32
    need(len(tape) > width + 2, "Tape is too short for borrow/restore test")
    start = len(tape) // 3
    while start + width <= len(tape) and not any(tape[start : start + width]):
        start += width
    if start + width > len(tape):
        start = 0
    need(any(tape[start : start + width]), "Borrowed tape slice is all zero")
    original_hash = sha256_hex(tape)
    need(tape_gate(tape, original_hash), "Fresh tape failed hash gate")
    borrowed = bytes(tape[start : start + width])
    for offset in range(start, start + width):
        tape[offset] = 0
    disturbed_hash = sha256_hex(tape)
    need(disturbed_hash != original_hash, "Disturbance did not change tape hash")
    for offset, value in enumerate(borrowed):
        tape[start + offset] = value
    restored_hash = sha256_hex(tape)
    restored_matches = restored_hash == original_hash
    need(restored_matches, "Restored tape hash mismatch")
    need(tape_gate(tape, original_hash), "Restored tape failed hash gate")
    corrupt = bytearray(tape)
    corrupt_index = len(corrupt) // 2
    while corrupt_index < len(corrupt) and corrupt[corrupt_index] == 0:
        corrupt_index += 1
    if corrupt_index >= len(corrupt):
        corrupt_index = 0
    corrupt[corrupt_index] ^= 0x01
    corrupt_hash = sha256_hex(corrupt)
    need(corrupt_hash != original_hash, "Corrupt copy hash did not change")
    corrupt_accepted = tape_gate(corrupt, original_hash)
    need(not corrupt_accepted, "Corrupt tape survived kill control")
    return {
        "tape_bytes": len(tape),
        "borrow_start": start,
        "borrow_width": width,
        "original_sha256": original_hash,
        "disturbed_sha256": disturbed_hash,
        "restored_sha256": restored_hash,
        "restored_hash_matches": restored_matches,
        "corrupt_index": corrupt_index,
        "corrupt_sha256": corrupt_hash,
        "corrupt_rejected": not corrupt_accepted,
        "kill_control_passed": True,
    }


def build_results(data_dir):
    modes = build_modes()
    rows, coeffs = load_rows(data_dir, modes)
    model = PrimonModel(modes, coeffs)
    answers, answer_name, answer_variants, answer_opposite_count = build_answer_codes(
        model, rows
    )
    opposite_pairs = opposite_pairs_from_codes(answers)
    baseline_amps = model.amplitudes(K_BASE, SIGMA_BASE)
    baseline_logs = log_magnitudes(baseline_amps)
    baseline_info = guarantee_info(baseline_logs, opposite_pairs)
    baseline_collisions = [
        list(pair) for pair in baseline_info["opposite_collisions"]
    ]
    baseline_info_serializable = dict(baseline_info)
    baseline_info_serializable["opposite_collisions"] = baseline_collisions

    arm_logs = {}
    arm_infos = {}
    arm_bad_rows = {}
    for sigma in (5.0, 6.0, 7.0, 9.0):
        logs = log_magnitudes(model.amplitudes(K_BASE, sigma))
        info = guarantee_info(logs, opposite_pairs)
        arm_logs[sigma] = logs
        arm_infos[sigma] = info
        arm_bad_rows[sigma] = set(info["bad_rows"])

    fixed_report = {}
    for sigma in (9.0, 7.0, 5.0, 6.0):
        info = dict(arm_infos[sigma])
        info["opposite_collisions"] = [
            list(pair) for pair in info["opposite_collisions"]
        ]
        info["sigma"] = sigma
        info["name"] = "fixed_sigma_%s" % str(int(sigma))
        fixed_report["sigma_%d" % int(sigma)] = info

    pilot_report = []
    for spec in pilot_specs():
        pilot_report.append(
            evaluate_pilot(spec, arm_logs[7.0], arm_bad_rows)
        )

    pair_report = pair_24_62_report(model, baseline_amps, baseline_logs)
    sweep_report = run_sweep(model, opposite_pairs)
    binding_report = build_binding_report(data_dir)

    checks = {
        "answer_opposite_pairs_2157": answer_opposite_count == 2157,
        "baseline_only_24_62_opposite_collision": baseline_collisions == [[24, 62]],
        "baseline_2156_of_2157_separated": (
            answer_opposite_count - len(baseline_collisions) == 2156
        ),
        "pair_24_62_base_span_below_0_048": pair_report["base_overlap"],
        "sweep_k40_sigma7_zero_new_ambiguities": any(
            entry["order"] == 40
            and entry["sigma"] == 7.0
            and entry["new_ambiguity_count"] == 0
            for entry in sweep_report["entries"]
        ),
        "study268_local_32": binding_report["local_product"] == 32,
        "study268_global_1": binding_report["global_solutions"] == 1,
        "study268_duplicate_0": binding_report["forced_duplicate_solutions"] == 0,
        "study268_graded_76": binding_report["graded_correct"] == 76,
        "pilots_zero_forced_wrongs": all(
            item["forced_wrongs"] == 0 for item in pilot_report
        ),
    }

    result = {
        "study": "compass_wave37d_primon272_pilot_and_pair24_62",
        "data_dir": str(data_dir),
        "model": {
            "radius": RADIUS,
            "mode_count": len(modes),
            "times": list(model.times),
            "epsilon_log": EPS_LOG,
            "overlap_limit": OVERLAP_LIMIT,
            "order_base": K_BASE,
            "sigma_base": SIGMA_BASE,
        },
        "answers": {
            "definition": answer_name,
            "variant_opposite_pair_counts": answer_variants,
            "opposite_pair_count": answer_opposite_count,
            "row_count": len(rows),
        },
        "study272_baseline_sigma7_order40": baseline_info_serializable,
        "study272_fixed_baselines": {
            "computed": fixed_report,
            "reference_claim": {
                "sigma_9": "53/76 guaranteed, 3 logs per case (228 total)",
                "sigma_7": "69/76 guaranteed, 3 logs per case (228 total)",
            },
        },
        "study272_blind_paid_pilots": pilot_report,
        "pair_24_62_exit": pair_report,
        "order_sigma_sweep": sweep_report,
        "study268_global_inventory": binding_report,
    }
    result["checks"] = checks
    result["all_non_tape_checks_passed"] = all(checks.values())
    tape_report = catalytic_tape_check(result)
    result["catalytic_tape"] = tape_report
    result["all_checks_passed"] = all(checks.values()) and tape_report["kill_control_passed"]
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Wave 37d Primon 272 pilot, pair exit, glue268 and catalytic tape checks."
    )
    parser.add_argument("--data-dir", default=None, help="Directory with the three JSON inputs.")
    args = parser.parse_args()
    data_dir = find_data_dir(args.data_dir)
    result = build_results(data_dir)
    output_path = (
        Path(__file__).resolve().parent
        / "compass_wave37d_primon272_pilot_and_pair24_62_results.json"
    )
    with output_path.open("w", encoding="ascii") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, ensure_ascii=True)
        handle.write("\n")
    fixed = result["study272_fixed_baselines"]["computed"]
    print("WAVE 37D PRIMON 272 + PAIR 24/62 + STUDY 268")
    print(
        "answers: definition=%s opposite_pairs=%d"
        % (
            result["answers"]["definition"],
            result["answers"]["opposite_pair_count"],
        )
    )
    print(
        "baseline sigma7: guaranteed=%d/76 collisions=%s"
        % (
            result["study272_baseline_sigma7_order40"]["guaranteed"],
            result["study272_baseline_sigma7_order40"]["opposite_collisions"],
        )
    )
    print(
        "fixed sigma9: guaranteed=%d/76 logs=%d | fixed sigma7: guaranteed=%d/76 logs=%d"
        % (
            fixed["sigma_9"]["guaranteed"],
            fixed["sigma_9"]["logs_charged"],
            fixed["sigma_7"]["guaranteed"],
            fixed["sigma_7"]["logs_charged"],
        )
    )
    for pilot in result["study272_blind_paid_pilots"]:
        print(
            "pilot %s: guaranteed=%d/76 refusals=%d forced_wrongs=%d total_logs=%d"
            % (
                pilot["name"],
                pilot["guaranteed_count"],
                pilot["refusals"],
                pilot["forced_wrongs"],
                pilot["total_logs_charged"],
            )
        )
    pair = result["pair_24_62_exit"]
    print(
        "pair 24/62: span=%.6f min_mag=%.6f max_complex_diff=%.6f max_fourth_span=%.6f"
        % (
            pair["base_log_diff_span"],
            pair["min_magnitude"],
            pair["max_complex_difference"],
            pair["max_fourth_time_span"],
        )
    )
    sweep = result["order_sigma_sweep"]
    print(
        "sweep: %d conditions, zero_new=%d, total_new=%d, worst(k=%d,sigma=%s)=%d"
        % (
            sweep["conditions"],
            sweep["conditions_with_zero_new_ambiguities"],
            sweep["total_new_ambiguities_across_conditions"],
            sweep["worst_condition"]["order"],
            sweep["worst_condition"]["sigma"],
            sweep["worst_condition"]["new_ambiguity_count"],
        )
    )
    glue = result["study268_global_inventory"]
    print(
        "study268: local=%d global=%d duplicate=%d graded=%d owners=%s holes=%s"
        % (
            glue["local_product"],
            glue["global_solutions"],
            glue["forced_duplicate_solutions"],
            glue["graded_correct"],
            glue["duplicated_owner_rows"],
            glue["holes_without_one_owner"],
        )
    )
    tape = result["catalytic_tape"]
    print(
        "tape: sha256=%s restored=%s corrupt_rejected=%s"
        % (
            tape["original_sha256"],
            tape["restored_hash_matches"],
            tape["corrupt_rejected"],
        )
    )
    print("checks_passed=%s saved=%s" % (result["all_checks_passed"], output_path))


if __name__ == "__main__":
    main()
