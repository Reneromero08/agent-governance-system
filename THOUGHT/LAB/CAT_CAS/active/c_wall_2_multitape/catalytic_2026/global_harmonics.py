"""Independent small phase and interface tests using the current QCAT_HOLO evidence.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_harmonics
CORE_TARGET: general multitape and the immutable coupled two-head source
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sums and interface tests, no hardware or workspace benchmark
Research-Gate: diagnostic phase projection and read-only receipt audit
CONSTRUCTION INPUTS: public input, transition table, trial reads, phase masks
VERIFICATION INPUTS: immutable oracle and six existing Wave receipts
REPRO: python3 -B -W error global_harmonics.py --check
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
LAB = ROOT.parents[3]
PLAN = "8d1b03205ab67e2fb19d5957416d2a71221cd5a8f43a22760a6723f393513a05"
sys.path.insert(0, str(ROOT.parent/"moonshot_core"))
import core_wall2_harness as core


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def peer_audit():
    evidence, waves = [], {}
    for i, stamp in enumerate(("020417", "023602", "024848", "030530", "033513", "040150"), 1):
        root = LAB/"QCAT_HOLO"/f"wave{i}"
        card = LAB/"_refactor"/"handoffs"/f"CATOS-20261226{stamp}.md"
        doc = card.read_text(encoding="utf8")
        lean, = root.glob("qcat_v*.lean")
        script, = root.glob("qcat_v*_suite.py")
        file, = root.glob("qcat_v*_results.json")
        for p in (file, lean, script):
            assert str(p.relative_to(LAB)) in doc
        data = json.loads(file.read_text("utf8"))
        check, = (v for k, v in data.items() if "lean_4371" in k)
        assert check["lean_sha256"] == digest(lean) and digest(lean) in doc
        assert check["theorem_count"] == 10 and not check["has_sorryAx"]
        assert check["exit_code"] == 0 and not check["has_warnings_or_errors"]
        waves[i] = {int(k[4]): v for k, v in data.items() if k.startswith("part")}
        evidence.append(dict(card=card.stem, card_sha=digest(card), lean=digest(lean),
                             source=digest(script), receipt=digest(file)))
    pauli = waves[1][1]["pauli_symplectic_r3_c0_live"]
    assert sum(p["trials"] for p in pauli) == 203 and not any(p["errors"] for p in pauli)
    cuts = waves[2][1]["tile2_8_2_featured_4q_cuts"].values()
    for cut in cuts:
        assert cut["C_cross"] == cut["rank_sA"]-cut["g_A"] == 2*cut["S_A"]-cut["I_A_R"]
    assert sorted(c["C_cross"] for c in cuts) == [2, 6]
    assert all(not v["max_restore_l2_err"] for v in waves[3][4]["o2d_classical_catalytic_benchmarks"])
    for item in waves[4][2]["uni_helix_d4_benchmarks"]:
        n = 8**(item["sweeps_b"]-1)
        assert item["dqc1_exact_trace"] == n-2
        assert abs(item["dqc1_exact_signal_2_over_N"]-2/n) < 1e-6
    m = waves[5][2]
    assert m["internal_bond_growth"] == 0 and m["symplectic_catalytic_bits"] == 1024
    n, q, chi = (m[k] for k in ("stacked_holo_plates_N", "local_plate_dim_q", "internal_bond_dim_chi"))
    assert (n, q, chi) == (128, 16, 8)
    assert n//2*q*q*chi+(n//2-1)*chi**3 == waves[5][1]["tensor_params_512vq_chi8"]
    seam = waves[6][1]
    ratio = seam["middle_seam_halfcut_S1_mera"]/seam["middle_seam_halfcut_S1_tree"]
    assert abs(ratio-seam["middle_seam_lift_factor"]) < .001
    real = waves[6][2]["real_trained_neural_weights"]
    noise = waves[6][2]["adversarial_white_noise_control"]
    assert real["baseline_disk_bytes"] - real["hyperbolic_disk_bytes"] == 5760
    half, = (e for e in real["deletion_sweep"] if e["deleted_pct"] == 50)
    assert 258 < half["baseline_Y_mse"]/half["hyperbolic_Y_mse"] < 259
    assert noise["deletion_sweep"][-1]["mse_improvement_x"] < 1
    assert all(not rec["sha256_verified_rollback_err"] for rec in waves[6][3]["configs"])
    return evidence


def weyl(q, a, b, c, d, start):
    # X^a Z^b acts on a basis index. Keep an integer phase modulo q.
    j, p = start, 0
    for x, y in ((a, b), (c, d)):
        p += y*j
        j = (j+x) % q
    for x, y in ((a, b), (c, d)):
        j = (j-x) % q
        p -= y*j
    assert j == start and p % q == (a*d-b*c) % q
    return p % q


def local_checks():
    checks = Counter()
    for q in (2, 3, 4, 8):
        for a, b, c, d, j in product(range(q), repeat=5):
            p = weyl(q, a, b, c, d, j)
            assert (p+weyl(q, c, d, a, b, j)) % q == 0
            checks["basis_with_inverse"] += 1
    for x, y, a, b in product((0, 1), (0, 1), range(-2, 3), range(-2, 3)):
        u, v = a, -b if x else b
        if y:
            u, v = -v, u
        if x:
            v = -v
        if y:
            u, v = v, -u
        sign = 1-2*x*y
        assert (u, v) == (sign*a, sign*b)
        checks["orthogonal_planes"] += 1
        checks["zero_vector_invisible"] += int(x*y and a == b == 0)
    # Product state |+>|0> has matrix rank 1. CNOT produces |00>+|11> of rank 2.
    def entangled(a, b, c, d):
        return a*d != b*c
    assert not entangled(1, 0, 1, 0) and entangled(1, 0, 0, 1)
    for m, n in product((1, -1), repeat=2):
        assert not entangled(m, 0, n, 0) and entangled(m, 0, 0, n)
    # Independent orthogonality check of the exact equality decomposition.
    for b in range(1, 8):
        for v in range(1 << b):
            assert sum(phase(v, u) for u in range(1 << b)) == (1 << b)*int(v == 0)
            checks["equality_differences"] += 1
    return dict(checks, crossing_rank=[1, 2])


def phase(bits, mask):
    return 1-2*((mask & bits).bit_count() & 1)


def half(width, state, start, trial):
    """Two steps without an initial tape. The only seam index is the controller."""
    q, i, j, a, b, rev = state
    loc, sign = [i, j], [a, b]
    first = seen = delta = 0
    internal = True
    for t in (start, start+1):
        pair = trial & 3
        trial >>= 2
        rd = (pair & 1, pair >> 1)
        q, u = core.S5.step_lr(q, rd[0] ^ rd[1])
        q, v = core.S5.step_rl(q, rd[1] ^ u)
        for h, bit in enumerate((u, v)):
            m = 1 << (h*width+loc[h])
            if m & seen:
                internal &= bool((first ^ delta) & m) == bool(rd[h])
            else:
                seen |= m
                first |= m*rd[h]
            delta ^= m*(rd[h] ^ bit)
            turn = (q & 7) == 3 if h == 0 else ((q >> 2) & 7) == 5
            if turn and t % max(2, width//2) == h:
                sign[h] *= -1
                rev += 1
            if bit == (q >> h & 1):
                if not 0 <= loc[h]+sign[h] < width:
                    sign[h] *= -1
                    rev += 1
                loc[h] += sign[h]
    return (q, *loc, *sign, rev), seen, first, delta, internal


def contract(row, count):
    """Contract across the controller. Sum the first mask before the second."""
    w = len(row)//2
    dim = 1 << (2*w)
    init = sum(bit << i for i, bit in enumerate(row))
    q, a, b, rev = core.oracle_coupled_2tape_nonoblivious(row[:w], row[w:], 4)
    want = (q, rev, sum(bit << i for i, bit in enumerate(a+b)))
    start = (core.S5.id_elem, 0, w-1, 1, -1, 0)
    left = defaultdict(list)
    for trial in range(16):
        ctl, f, r, delta, ok = half(w, start, 0, trial)
        if ok:
            left[ctl].append((r ^ (init & f), init ^ delta))
        for other in range(16):
            out, mask, read, change, valid = half(w, ctl, 2, other)
            count["complete_proposals"] += 1
            if ok and valid and (init & f) == r and ((init ^ delta) & mask) == read:
                assert (out[0], out[-1], init ^ delta ^ change) == want
                count["valid"] += 1

    # Exact local characters via four Pauli actions on either incoming bit.
    # Cache for the audit only. No amplitudes or phase estimates supplied.
    def chi(word, mask):
        value = 1
        for j in range(2*w):
            x, z = word >> j & 1, mask >> j & 1
            p = weyl(2, x, 0, 0, z, 0)
            assert p == weyl(2, x, 0, 0, z, 1)
            value *= 1-2*p
        assert value == phase(word, mask)
        return value

    table = [[chi(i, j) for j in range(dim)] for i in range(dim)]
    total = [0]*(3+2*w)
    dropped = reused = unsigned = 0
    no_link_head = no_link_bit = no_link_rev = 0
    no_link_tape = [0]*(2*w)
    for ctl, entries in left.items():
        right = defaultdict(list)
        for trial in range(16):
            end, f, first, change, ok = half(w, ctl, 2, trial)
            if ok:
                right[f].append((first, change, end[0], end[-1]))
        for f, rhs in right.items():
            # Each summand has an unchanged controller index. The range and
            # frequency loops are outside the tensor contraction and cost time.
            for u in range(dim):
                l = [0]*(3+2*w)
                r = [0]*(3+2*w)
                no_link = same_mask = 0
                for residual, head in entries:
                    v = table[head & f][u]
                    first_sum = sum(table[residual])
                    val = first_sum*v
                    no_link += first_sum*table[init & f][u]
                    same_mask += table[residual][u]*v
                    l[0] += val
                    l[1] += val
                    l[2] += val
                    for j in range(2*w):
                        l[j+3] += val*phase(head, 1 << j)
                for first, change, endq, endrev in rhs:
                    val = table[first][u]
                    r[0] += val
                    r[1] += val*endq
                    r[2] += val*endrev
                    for j in range(2*w):
                        r[3+j] += val*phase(change, 1 << j)
                for k in range(len(total)):
                    total[k] += l[k]*r[k]
                dropped += no_link*r[0]
                no_link_head += no_link*r[1]
                no_link_bit += no_link*sum(table[rd][u]*(eq & 1) for rd, _, eq, _ in rhs)
                no_link_rev += no_link*r[2]
                for j in range(2*w):
                    no_link_tape[j] += no_link*phase(init, 1 << j)*r[3+j]
                reused += same_mask*r[0]
                unsigned += dim*len(entries)*len(rhs)
                count["mode_groups"] += 1
    norm = dim*dim
    assert total == [norm, norm*want[0], norm*want[1]] + [
        norm*phase(want[2], 1 << j) for j in range(2*w)]
    count["reused_mask_bad_count"] += int(reused != dim)
    count["dropped_past_bad_count"] += int(dropped != norm)
    count["dropped_past_bad_control"] += int(no_link_head != norm*q)
    count["dropped_past_bad_bit"] += int(no_link_bit != norm*(q & 1))
    count["dropped_past_bad_output"] += int(
        [dropped, no_link_head, no_link_rev]+no_link_tape != total)
    count["unsigned_bad_count"] += int(unsigned != norm)
    count["max_live_controller_names_in_audit"] = max(count["max_live_controller_names_in_audit"], len(left))
    count["exact_inputs"] += 1
    count["yes"] += q & 1


def main():
    if not __debug__:
        raise SystemExit("assertions required")
    raw = (ROOT/"GLOBAL_HARMONICS.md").read_bytes()
    assert sha256(raw.split(b"\n## Result\n")[0].rstrip()+b"\n").hexdigest() == PLAN
    small, fresh = Counter(), Counter()
    for row in product((0, 1), repeat=4):
        contract(row, small)
    for word in ("000111", "101100", "011010"):
        contract(tuple(map(int, word)), fresh)
    assert small["valid"] == small["exact_inputs"] == 16
    assert fresh["valid"] == fresh["exact_inputs"] == 3
    assert small["unsigned_bad_count"] and small["reused_mask_bad_count"]
    receipt = dict(plan=PLAN, source=digest(Path(__file__)), oracle=digest(Path(core.__file__)),
                   peer=peer_audit(), local=local_checks(), width2=dict(small), width3=dict(fresh))
    text = json.dumps(receipt, sort_keys=True, indent=2)+"\n"
    file = ROOT/"global_harmonics.json"
    if sys.argv[1:] == ["--check"]:
        assert file.read_text("ascii") == text
    elif sys.argv[1:] == ["--write"]:
        with file.open("x", encoding="ascii") as out:
            out.write(text)
    else:
        raise SystemExit("choose --check or --write")
    print("Wave 1-6 hashes, exact phases and full-output contraction:", dict(small), dict(fresh))


if __name__ == "__main__":
    main()
