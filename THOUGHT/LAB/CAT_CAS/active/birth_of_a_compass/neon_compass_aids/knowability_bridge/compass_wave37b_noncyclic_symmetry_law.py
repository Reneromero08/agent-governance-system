"""
Compass Wave 37b: exact non-cyclic symmetry law and replacement invariant.

FRAME: bridge
CONSTRUCTION INPUTS: finite clock groups Z2xZ2, Z2xZ4, D4, S3 and a 5-symbol nonlinear Z2xZ2-to-Z5 rate action, with fixed rate profiles, base intercepts, and all intercept permutations
VERIFICATION INPUTS: exhaustive intercept-permutation checks, scalar H(i,j) equality before and after edits, explicit collision witnesses, pair-indexed stabilizer/coset invariant, subgroup checks, catalytic tape SHA-256 restore, and corruption/omission negative controls
CARRIER: catalytic_tape
GEOMETRY: phase-symbol tables A_i(g) over finite non-cyclic clocks with pair-indexed coincidence sets and difference orbits
TAPE-NATIVE LOOP: borrow -> disturb -> extract -> restore -> verify
REPRO: python3 -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave37b_noncyclic_symmetry_law.py
HARDWARE DEPENDENCY: none
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Compass Reader 73 non-cyclic symmetry law and exact replacement invariant replacing scalar agreement counts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic instruments with an opaque calibration channel and a reversible neural register
"""

from hashlib import sha256
from itertools import permutations
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
RESULT_PATH = HERE / "compass_wave37b_noncyclic_symmetry_law_results.json"


class FiniteGroup:
    def __init__(self, name, elements, op, identity, label, chi=None):
        self.name = name
        self.elements = list(elements)
        self.op = op
        self.identity = identity
        self.label = label
        self.chi = chi
        self.element_set = set(self.elements)
        self.index = {g: i for i, g in enumerate(self.elements)}
        assert len(self.element_set) == len(self.elements)

    def order(self):
        return len(self.elements)

    def verify_axioms(self):
        elems = self.elements
        elemset = self.element_set
        identity = self.identity
        if identity not in elemset:
            return False
        for a in elems:
            if self.op(identity, a) != a or self.op(a, identity) != a:
                return False
        for a in elems:
            for b in elems:
                if self.op(a, b) not in elemset:
                    return False
        for a in elems:
            found = False
            for b in elems:
                if self.op(a, b) == identity and self.op(b, a) == identity:
                    found = True
                    break
            if not found:
                return False
        for a in elems:
            for b in elems:
                ab = self.op(a, b)
                for c in elems:
                    if self.op(ab, c) != self.op(a, self.op(b, c)):
                        return False
        return True

    def element_order(self, g):
        seen = set()
        x = self.identity
        while x not in seen:
            seen.add(x)
            x = self.op(x, g)
        return len(seen)

    def is_cyclic(self):
        n = self.order()
        return any(self.element_order(g) == n for g in self.elements)

    def is_subgroup(self, subset):
        s = set(subset)
        if not s or self.identity not in s:
            return False
        if not s.issubset(self.element_set):
            return False
        for a in s:
            for b in s:
                if self.op(a, b) not in s:
                    return False
        return True

    def is_coset(self, subset, subgroup):
        s = set(subset)
        kset = set(subgroup)
        if not s:
            return True
        if not self.is_subgroup(kset):
            return False
        base = next(iter(s))
        left = {self.op(base, k) for k in kset}
        right = {self.op(k, base) for k in kset}
        return s == left or s == right


def make_z2xz2():
    elements = [(x, y) for x in range(2) for y in range(2)]

    def op(a, b):
        return ((a[0] + b[0]) % 2, (a[1] + b[1]) % 2)

    def label(g):
        return "({},{})".format(g[0], g[1])

    def chi(g):
        return g[0] % 2

    return FiniteGroup("Z2xZ2", elements, op, (0, 0), label, chi)


def make_z2xz4():
    elements = [(x, y) for x in range(2) for y in range(4)]

    def op(a, b):
        return ((a[0] + b[0]) % 2, (a[1] + b[1]) % 4)

    def label(g):
        return "({},{})".format(g[0], g[1])

    def chi(g):
        return g[0] % 2

    return FiniteGroup("Z2xZ4", elements, op, (0, 0), label, chi)


def make_d4():
    elements = [(k, eps) for k in range(4) for eps in range(2)]

    def op(a, b):
        k1, e1 = a
        k2, e2 = b
        sign = 1 if e1 == 0 else -1
        return ((k1 + sign * k2) % 4, (e1 + e2) % 2)

    def label(g):
        return "r{}s{}".format(g[0], g[1])

    def chi(g):
        return g[1] % 2

    return FiniteGroup("D4", elements, op, (0, 0), label, chi)


def make_s3():
    elements = list(permutations((0, 1, 2)))

    def op(a, b):
        return tuple(a[b[i]] for i in range(3))

    def label(g):
        return "".join(str(x) for x in g)

    def chi(g):
        inversions = 0
        for i in range(3):
            for j in range(i + 1, 3):
                if g[i] > g[j]:
                    inversions += 1
        return inversions % 2

    return FiniteGroup("S3", elements, op, (0, 1, 2), label, chi)


class AffineTable:
    def __init__(self, name, group, symbols, rates, base, add, sub,
                 homomorphic, note, bad_tau):
        self.name = name
        self.group = group
        self.symbols = tuple(symbols)
        self.rates = [list(row) for row in rates]
        self.base = tuple(base)
        self.add = add
        self.sub = sub
        self.homomorphic = bool(homomorphic)
        self.note = note
        self.n = len(self.base)
        self.zero = 0
        self.bad_tau = tuple(bad_tau)
        assert len(self.symbols) == len(set(self.symbols))
        assert self.zero in self.symbols
        assert self.n == len(self.symbols)
        assert len(self.rates) == self.n
        assert all(len(row) == group.order() for row in self.rates)
        assert len(set(self.base)) == self.n
        assert set(self.base) == set(self.symbols)
        assert len(self.bad_tau) == self.n
        assert tuple(sorted(self.bad_tau)) == tuple(range(self.n))

    def table(self, intercepts):
        m = self.group.order()
        return [
            [self.add(intercepts[i], self.rates[i][gi]) for i in range(self.n)]
            for gi in range(m)
        ]

    def valid(self, intercepts):
        target = len(self.symbols)
        for row in self.table(intercepts):
            if len(set(row)) != target:
                return False
        return True

    def collision_witness(self, intercepts):
        m = self.group.order()
        for gi in range(m):
            row = [
                self.add(intercepts[i], self.rates[i][gi])
                for i in range(self.n)
            ]
            for i in range(self.n):
                for j in range(i + 1, self.n):
                    if row[i] == row[j]:
                        return {
                            "phase": self.group.label(self.group.elements[gi]),
                            "phase_index": gi,
                            "i": i,
                            "j": j,
                            "value": row[i],
                        }
        return None

    def rate_is_homomorphism(self, i):
        elems = self.group.elements
        m = len(elems)
        for ai in range(m):
            for bi in range(m):
                ga = elems[ai]
                gb = elems[bi]
                gab = self.group.op(ga, gb)
                gi_ab = self.group.index[gab]
                lhs = self.add(self.rates[i][ai], self.rates[i][bi])
                rhs = self.rates[i][gi_ab]
                if lhs != rhs:
                    return False
        return True

    def symbol_subgroup(self, subset):
        s = set(subset)
        if self.zero not in s:
            return False
        if not s.issubset(set(self.symbols)):
            return False
        for a in s:
            for b in s:
                if self.add(a, b) not in s:
                    return False
        return True

    def H_matrix(self):
        m = self.group.order()
        matrix = []
        for i in range(self.n):
            row = []
            for j in range(self.n):
                count = 0
                for gi in range(m):
                    if self.rates[i][gi] == self.rates[j][gi]:
                        count += 1
                row.append(count)
            matrix.append(row)
        return matrix

    def H_signature(self):
        return tuple(tuple(row) for row in self.H_matrix())

    def pair_invariant(self):
        elems = self.group.elements
        m = len(elems)
        inv = {}
        for i in range(self.n):
            for j in range(i + 1, self.n):
                kset = frozenset(
                    elems[gi] for gi in range(m)
                    if self.rates[i][gi] == self.rates[j][gi]
                )
                dset = frozenset(
                    self.sub(self.rates[i][gi], self.rates[j][gi])
                    for gi in range(m)
                )
                inv[(i, j)] = {"K": kset, "D": dset}
        return inv

    def accept_by_pair_invariant(self, intercepts, inv=None):
        if inv is None:
            inv = self.pair_invariant()
        for (i, j), datum in inv.items():
            target = self.sub(intercepts[j], intercepts[i])
            if target in datum["D"]:
                return False
        return True

    def agreement_sets(self, intercepts):
        elems = self.group.elements
        m = len(elems)
        out = {}
        for i in range(self.n):
            for j in range(i + 1, self.n):
                aset = frozenset(
                    elems[gi] for gi in range(m)
                    if self.add(intercepts[i], self.rates[i][gi])
                    == self.add(intercepts[j], self.rates[j][gi])
                )
                out[(i, j)] = aset
        return out

    def accept_by_agreement_sets(self, intercepts):
        return all(
            len(aset) == 0
            for aset in self.agreement_sets(intercepts).values()
        )


def make_four_symbol_model(name, group, note):
    symbols = (0, 1, 2, 3)
    u = (0, 1, 2, 3)
    rates = []
    for i in range(4):
        row = []
        for g in group.elements:
            c = group.chi(g)
            row.append(0 if c == 0 else u[i])
        rates.append(row)
    base = (0, 2, 3, 1)
    return AffineTable(
        name, group, symbols, rates, base,
        lambda a, b: a ^ b,
        lambda a, b: a ^ b,
        True, note, (1, 0, 2, 3)
    )


def make_five_symbol_model():
    group = make_z2xz2()
    symbols = (0, 1, 2, 3, 4)
    special = (1, 0)
    rates = []
    for i in range(5):
        row = []
        for g in group.elements:
            row.append(i if g == special else 0)
        rates.append(row)
    base = (0, 1, 2, 3, 4)

    def add(a, b):
        return (a + b) % 5

    def sub(a, b):
        return (a - b) % 5

    note = (
        "Non-cyclic Z2xZ2 clock with non-homomorphic rate profiles "
        "into 5-symbol Z5 translations; scalar H has full S5 symmetry."
    )
    return AffineTable(
        "Z2xZ2_5symbol_nonlinear", group, symbols, rates, base,
        add, sub, False, note, (1, 0, 2, 3, 4)
    )


def build_models():
    four_note = (
        "Non-cyclic clock with homomorphic rates rho_i(g)=chi(g)*u_i "
        "into F2^2; every off-diagonal H(i,j) equals |ker chi|."
    )
    return [
        make_four_symbol_model("Z2xZ2_order4", make_z2xz2(), four_note),
        make_four_symbol_model("Z2xZ4_order8", make_z2xz4(), four_note),
        make_four_symbol_model("D4_order8", make_d4(), four_note),
        make_four_symbol_model("S3_order6", make_s3(), four_note),
        make_five_symbol_model(),
    ]


def analyze_model(model):
    group = model.group
    n = model.n
    m = group.order()

    group_axioms = group.verify_axioms()
    assert group_axioms, "group axioms failed for " + model.name
    is_cyclic = group.is_cyclic()
    assert not is_cyclic, "clock group must be non-cyclic: " + model.name

    hom_flags = [model.rate_is_homomorphism(i) for i in range(n)]
    if model.homomorphic:
        assert all(hom_flags), "expected homomorphic rates: " + model.name
        chi = group.chi
        assert chi is not None
        assert {chi(g) for g in group.elements} == {0, 1}
        for a in group.elements:
            for b in group.elements:
                assert chi(group.op(a, b)) == (chi(a) + chi(b)) % 2
    else:
        assert not all(hom_flags), "expected nonlinear rates: " + model.name
        assert any(not flag for flag in hom_flags)

    base = model.base
    base_valid = model.valid(base)
    assert base_valid, "base table is invalid: " + model.name

    h_matrix = model.H_matrix()
    h_sig = model.H_signature()
    diag_vals = {h_matrix[i][i] for i in range(n)}
    off_vals = {
        h_matrix[i][j]
        for i in range(n)
        for j in range(n)
        if i != j
    }
    assert diag_vals == {m}
    assert len(off_vals) == 1
    off_value = next(iter(off_vals))
    if model.homomorphic:
        assert off_value == m // 2
    else:
        assert m == 4 and n == 5 and off_value == 3

    inv = model.pair_invariant()
    pair_signature = {}
    for i, j in sorted(inv):
        kset = inv[(i, j)]["K"]
        dset = inv[(i, j)]["D"]
        k_sub = group.is_subgroup(kset)
        d_sub = model.symbol_subgroup(dset)
        if model.homomorphic:
            assert k_sub
            assert d_sub
            assert len(kset) * len(dset) == m
        else:
            assert not k_sub
            assert not d_sub
        key = "{},{}".format(i, j)
        pair_signature[key] = {
            "K_size": len(kset),
            "K_is_subgroup": k_sub,
            "K_elements": sorted(group.label(g) for g in kset),
            "D_size": len(dset),
            "D_is_symbol_subgroup": d_sub,
            "D_elements": sorted(dset),
        }

    total = 0
    brute_accepted = 0
    brute_rejected = 0
    pair_accepted = 0
    agreement_accepted = 0
    accepted_with_collision = 0
    agreement_accepted_with_collision = 0
    false_positives = 0
    false_negatives = 0
    agreement_false_positives = 0
    agreement_false_negatives = 0
    h_preserved_all = True

    for tau in permutations(range(n)):
        total += 1
        new_a = tuple(base[tau[i]] for i in range(n))
        assert len(set(new_a)) == n

        h_now_sig = model.H_signature()
        if h_now_sig != h_sig:
            h_preserved_all = False

        brute_valid = model.valid(new_a)
        witness_now = model.collision_witness(new_a)
        assert (witness_now is None) == brute_valid
        by_pair = model.accept_by_pair_invariant(new_a, inv)
        by_agreement = model.accept_by_agreement_sets(new_a)

        if brute_valid:
            brute_accepted += 1
        else:
            brute_rejected += 1

        if by_pair:
            pair_accepted += 1
            if witness_now is not None:
                accepted_with_collision += 1

        if by_agreement:
            agreement_accepted += 1
            if witness_now is not None:
                agreement_accepted_with_collision += 1

        if by_pair and not brute_valid:
            false_positives += 1
        if brute_valid and not by_pair:
            false_negatives += 1
        if by_agreement and not brute_valid:
            agreement_false_positives += 1
        if brute_valid and not by_agreement:
            agreement_false_negatives += 1

        assert by_pair == brute_valid
        assert by_agreement == brute_valid

    assert h_preserved_all
    assert false_positives == 0
    assert false_negatives == 0
    assert agreement_false_positives == 0
    assert agreement_false_negatives == 0
    assert accepted_with_collision == 0
    assert agreement_accepted_with_collision == 0
    assert pair_accepted == brute_accepted
    assert agreement_accepted == brute_accepted
    assert brute_accepted > 0
    assert brute_rejected > 0

    pair_precision = (
        1.0 - (accepted_with_collision / pair_accepted)
        if pair_accepted else 0.0
    )
    pair_recall = (
        pair_accepted / brute_accepted if brute_accepted else 0.0
    )
    agreement_precision = (
        1.0 - (agreement_accepted_with_collision / agreement_accepted)
        if agreement_accepted else 0.0
    )
    agreement_recall = (
        agreement_accepted / brute_accepted if brute_accepted else 0.0
    )
    assert pair_precision == 1.0
    assert pair_recall == 1.0
    assert agreement_precision == 1.0
    assert agreement_recall == 1.0

    bad_tau = model.bad_tau
    assert bad_tau != tuple(range(n))
    bad_a = tuple(base[bad_tau[i]] for i in range(n))
    bad_valid = model.valid(bad_a)
    bad_witness = model.collision_witness(bad_a)
    assert not bad_valid
    assert bad_witness is not None
    assert model.H_signature() == h_sig
    bad_pair_accept = model.accept_by_pair_invariant(bad_a, inv)
    bad_agreement_accept = model.accept_by_agreement_sets(bad_a)
    assert not bad_pair_accept
    assert not bad_agreement_accept

    bad_agreement_sets = model.agreement_sets(bad_a)
    nonempty_agreements = []
    for i, j in sorted(bad_agreement_sets):
        aset = bad_agreement_sets[(i, j)]
        if not aset:
            continue
        row = {
            "pair": [i, j],
            "size": len(aset),
            "phases": sorted(group.label(g) for g in aset),
        }
        if model.homomorphic:
            kset = inv[(i, j)]["K"]
            coset_ok = group.is_coset(aset, kset)
            assert coset_ok
            row["coset_of_K"] = True
        else:
            row["coset_of_K"] = False
        nonempty_agreements.append(row)
    assert len(nonempty_agreements) > 0

    return {
        "model": model.name,
        "note": model.note,
        "clock_group": group.name,
        "group_order": m,
        "group_axioms_verified": group_axioms,
        "group_is_cyclic": is_cyclic,
        "symbols": list(model.symbols),
        "symbol_count": n,
        "base_intercepts": list(base),
        "base_valid": base_valid,
        "rate_homomorphism_flags": hom_flags,
        "rates_homomorphic": all(hom_flags),
        "scalar_H_matrix": h_matrix,
        "scalar_H_diagonal": m,
        "scalar_H_offdiag_uniform": off_value,
        "pair_invariant": pair_signature,
        "exhaustive_permutations": {
            "total": total,
            "valid_bruteforce": brute_accepted,
            "invalid_bruteforce": brute_rejected,
            "accepted_by_pair_invariant": pair_accepted,
            "accepted_by_agreement_signature": agreement_accepted,
            "accepted_with_collision": accepted_with_collision,
            "agreement_accepted_with_collision": agreement_accepted_with_collision,
            "false_positives": false_positives,
            "false_negatives": false_negatives,
            "agreement_false_positives": agreement_false_positives,
            "agreement_false_negatives": agreement_false_negatives,
            "all_candidates_preserve_scalar_H": h_preserved_all,
            "precision": pair_precision,
            "recall": pair_recall,
            "agreement_precision": agreement_precision,
            "agreement_recall": agreement_recall,
            "pair_invariant_exact": True,
            "agreement_signature_exact": True,
        },
        "explicit_counterexample": {
            "tau": list(bad_tau),
            "base_intercepts": list(base),
            "edited_intercepts": list(bad_a),
            "scalar_H_preserved_every_pair": model.H_signature() == h_sig,
            "scalar_H_after_edit": model.H_matrix(),
            "table_valid_after_edit": bad_valid,
            "collision_witness": bad_witness,
            "pair_invariant_rejects": not bad_pair_accept,
            "agreement_signature_rejects": not bad_agreement_accept,
            "nonempty_agreement_sets": nonempty_agreements,
        },
    }


def _mask_for_length(length):
    return bytes(((i * 131 + 17) % 255) + 1 for i in range(length))


def _disturb(tape, mask):
    assert len(tape) == len(mask)
    for i in range(len(tape)):
        tape[i] ^= mask[i]


def _restore(tape, mask):
    assert len(tape) == len(mask)
    for i in range(len(tape) - 1, -1, -1):
        tape[i] ^= mask[i]


def run_tape_cycle(payload):
    original = bytes(payload)
    assert len(original) > 0
    tape = bytearray(original)
    original_sha = sha256(tape).hexdigest()

    # Borrow: snapshot the catalyst and begin with a mutable tape copy.
    borrowed = bytes(tape)
    borrowed_sha = sha256(borrowed).hexdigest()
    assert borrowed == original
    assert borrowed_sha == original_sha

    # Disturb: reversible nonzero bytewise mask over the tape.
    mask = _mask_for_length(len(tape))
    _disturb(tape, mask)
    disturbed_bytes = bytes(tape)
    disturbed_sha = sha256(tape).hexdigest()
    assert disturbed_bytes != original
    assert disturbed_sha != original_sha

    # Extract: read a deterministic probe from the disturbed tape.
    extract_prefix_len = min(16, len(disturbed_bytes))
    extract_prefix = disturbed_bytes[:extract_prefix_len]
    extract_digest = sha256(b"EXTRACT:" + disturbed_bytes).hexdigest()

    # Restore: apply the inverse disturbance in reverse order.
    _restore(tape, mask)
    restored_bytes = bytes(tape)
    restored_sha = sha256(tape).hexdigest()
    restored_ok = (
        restored_bytes == borrowed
        and restored_bytes == original
        and restored_sha == original_sha
    )
    assert restored_ok

    return {
        "tape_len": len(original),
        "original_sha256": original_sha,
        "borrow": {
            "borrowed_sha256": borrowed_sha,
            "matches_original": borrowed == original,
        },
        "disturb": {
            "changed_bytes": disturbed_bytes != original,
            "disturbed_sha256": disturbed_sha,
            "differs_from_original": disturbed_bytes != original,
        },
        "extract": {
            "prefix_hex": extract_prefix.hex(),
            "sha256": extract_digest,
        },
        "restore": {
            "restored_sha256": restored_sha,
            "bytes_equal_original": restored_bytes == original,
            "sha256_equal_original": restored_sha == original_sha,
        },
        "verify": {
            "restored": restored_ok,
            "sha256_match": restored_sha == original_sha,
        },
        "restored": restored_ok,
        "restored_sha256": restored_sha,
    }


def run_tape_negative_controls(payload):
    original = bytes(payload)
    assert len(original) > 0
    original_sha = sha256(original).hexdigest()
    mask = _mask_for_length(len(original))

    # Omission negative control: disturb, then omit restore.
    tape_omit = bytearray(original)
    _disturb(tape_omit, mask)
    omit_bytes = bytes(tape_omit)
    omit_sha = sha256(tape_omit).hexdigest()
    omit_verified = (omit_bytes == original and omit_sha == original_sha)
    assert not omit_verified

    # Corruption negative control: restore, then flip one byte.
    tape_corrupt = bytearray(original)
    _disturb(tape_corrupt, mask)
    _restore(tape_corrupt, mask)
    tape_corrupt[-1] ^= 1
    corrupt_bytes = bytes(tape_corrupt)
    corrupt_sha = sha256(tape_corrupt).hexdigest()
    corrupt_verified = (
        corrupt_bytes == original and corrupt_sha == original_sha
    )
    assert not corrupt_verified

    omission_detected = not omit_verified
    corruption_detected = not corrupt_verified
    return {
        "omission": {
            "detected": omission_detected,
            "bytes_equal_original": omit_bytes == original,
            "sha256_equal_original": omit_sha == original_sha,
            "observed_sha256": omit_sha,
            "expected_sha256": original_sha,
        },
        "corruption": {
            "detected": corruption_detected,
            "bytes_equal_original": corrupt_bytes == original,
            "sha256_equal_original": corrupt_sha == original_sha,
            "observed_sha256": corrupt_sha,
            "expected_sha256": original_sha,
        },
        "both_detected": omission_detected and corruption_detected,
    }


def main():
    models = build_models()
    model_results = [analyze_model(model) for model in models]

    totals = {
        "models": len(model_results),
        "clock_groups_all_noncyclic": all(
            not r["group_is_cyclic"] for r in model_results
        ),
        "base_tables_all_valid": all(
            r["base_valid"] for r in model_results
        ),
        "candidate_permutations": sum(
            r["exhaustive_permutations"]["total"] for r in model_results
        ),
        "valid_bruteforce": sum(
            r["exhaustive_permutations"]["valid_bruteforce"]
            for r in model_results
        ),
        "invalid_bruteforce": sum(
            r["exhaustive_permutations"]["invalid_bruteforce"]
            for r in model_results
        ),
        "accepted_by_pair_invariant": sum(
            r["exhaustive_permutations"]["accepted_by_pair_invariant"]
            for r in model_results
        ),
        "accepted_by_agreement_signature": sum(
            r["exhaustive_permutations"]["accepted_by_agreement_signature"]
            for r in model_results
        ),
        "accepted_with_collision": sum(
            r["exhaustive_permutations"]["accepted_with_collision"]
            for r in model_results
        ),
        "agreement_accepted_with_collision": sum(
            r["exhaustive_permutations"]["agreement_accepted_with_collision"]
            for r in model_results
        ),
        "false_positives": sum(
            r["exhaustive_permutations"]["false_positives"]
            for r in model_results
        ),
        "false_negatives": sum(
            r["exhaustive_permutations"]["false_negatives"]
            for r in model_results
        ),
        "explicit_counterexamples": sum(
            1
            for r in model_results
            if (not r["explicit_counterexample"]["table_valid_after_edit"])
            and r["explicit_counterexample"]["scalar_H_preserved_every_pair"]
        ),
    }

    accepted_total = totals["accepted_by_pair_invariant"]
    agreement_accepted_total = totals["accepted_by_agreement_signature"]
    totals["precision"] = (
        1.0 - (totals["accepted_with_collision"] / accepted_total)
        if accepted_total else 0.0
    )
    totals["recall"] = (
        totals["accepted_by_pair_invariant"] / totals["valid_bruteforce"]
        if totals["valid_bruteforce"] else 0.0
    )
    totals["agreement_precision"] = (
        1.0 - (
            totals["agreement_accepted_with_collision"]
            / agreement_accepted_total
        )
        if agreement_accepted_total else 0.0
    )
    totals["agreement_recall"] = (
        totals["accepted_by_agreement_signature"] / totals["valid_bruteforce"]
        if totals["valid_bruteforce"] else 0.0
    )

    assert totals["models"] == 5
    assert totals["clock_groups_all_noncyclic"]
    assert totals["base_tables_all_valid"]
    assert totals["candidate_permutations"] == 216
    assert totals["explicit_counterexamples"] == 5
    assert totals["accepted_with_collision"] == 0
    assert totals["agreement_accepted_with_collision"] == 0
    assert totals["false_positives"] == 0
    assert totals["false_negatives"] == 0
    assert totals["accepted_by_pair_invariant"] == totals["valid_bruteforce"]
    assert (
        totals["accepted_by_agreement_signature"]
        == totals["valid_bruteforce"]
    )
    assert totals["precision"] == 1.0
    assert totals["recall"] == 1.0
    assert totals["agreement_precision"] == 1.0
    assert totals["agreement_recall"] == 1.0

    core_payload = json.dumps(
        {"models": model_results, "totals": totals},
        sort_keys=True,
        separators=(",", ":")
    ).encode("ascii")
    tape_cycle = run_tape_cycle(core_payload)
    negative_controls = run_tape_negative_controls(core_payload)

    checks = {
        "five_models_present": totals["models"] == 5,
        "all_group_axioms_verified": all(
            r["group_axioms_verified"] for r in model_results
        ),
        "all_clock_groups_noncyclic": totals["clock_groups_all_noncyclic"],
        "all_base_tables_valid": totals["base_tables_all_valid"],
        "all_explicit_counterexamples_verified": (
            totals["explicit_counterexamples"] == 5
        ),
        "scalar_H_refuted_on_all_models": all(
            not r["explicit_counterexample"]["table_valid_after_edit"]
            and r["explicit_counterexample"]["scalar_H_preserved_every_pair"]
            for r in model_results
        ),
        "pair_invariant_zero_collisions": (
            totals["accepted_with_collision"] == 0
        ),
        "pair_invariant_zero_false_positives": (
            totals["false_positives"] == 0
        ),
        "pair_invariant_zero_false_negatives": (
            totals["false_negatives"] == 0
        ),
        "pair_invariant_precision_one": totals["precision"] == 1.0,
        "pair_invariant_recall_one": totals["recall"] == 1.0,
        "agreement_signature_zero_collisions": (
            totals["agreement_accepted_with_collision"] == 0
        ),
        "agreement_signature_exact": (
            totals["accepted_by_agreement_signature"]
            == totals["valid_bruteforce"]
        ),
        "tape_restored_and_sha256_matched": (
            tape_cycle["restored"]
            and tape_cycle["verify"]["sha256_match"]
        ),
        "tape_negative_omission_detected": (
            negative_controls["omission"]["detected"]
        ),
        "tape_negative_corruption_detected": (
            negative_controls["corruption"]["detected"]
        ),
    }
    all_passed = all(checks.values())
    assert all_passed
    checks["all_passed"] = all_passed

    receipt = {
        "module": "compass_wave37b_noncyclic_symmetry_law",
        "result_file": RESULT_PATH.name,
        "contract": {
            "scalar_H_definition": (
                "H(i,j)=|{g in G: rho_i(g)=rho_j(g)}|"
            ),
            "scalar_H_verdict": (
                "Insufficient on non-cyclic clocks and nonlinear rate "
                "actions; full scalar-H symmetry can hide collisions."
            ),
            "replacement_pair_invariant": (
                "Index pairs by (K_ij, D_ij), where "
                "K_ij={g: rho_i(g)=rho_j(g)} and "
                "D_ij={rho_i(g)-rho_j(g): g in G}; accept iff "
                "a_j-a_i is not in D_ij for every i<j."
            ),
            "replacement_agreement_signature": (
                "For every i<j, the full phase agreement set "
                "{g: A_i(g)=A_j(g)} must be empty."
            ),
            "qualification": (
                "For homomorphic rates, K_ij is the stabilizer subgroup, "
                "D_ij is the image subgroup, and any nonempty agreement "
                "set is a coset of K_ij. For nonlinear rates, K_ij and "
                "D_ij are the corresponding coincidence and difference "
                "orbit sets."
            ),
        },
        "models": model_results,
        "totals": totals,
        "tape_cycle": tape_cycle,
        "negative_controls": negative_controls,
        "checks": checks,
    }

    receipt_text = json.dumps(receipt, sort_keys=True, indent=2) + "\n"
    RESULT_PATH.write_text(receipt_text, encoding="ascii")

    summary = {
        "receipt": RESULT_PATH.name,
        "models": totals["models"],
        "candidate_permutations": totals["candidate_permutations"],
        "valid_bruteforce": totals["valid_bruteforce"],
        "accepted_by_pair_invariant": totals["accepted_by_pair_invariant"],
        "accepted_with_collision": totals["accepted_with_collision"],
        "precision": totals["precision"],
        "recall": totals["recall"],
        "explicit_counterexamples": totals["explicit_counterexamples"],
        "tape_restored": tape_cycle["restored"],
        "negative_controls_detected": negative_controls["both_detected"],
        "all_passed": checks["all_passed"],
    }
    print(json.dumps(summary, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
