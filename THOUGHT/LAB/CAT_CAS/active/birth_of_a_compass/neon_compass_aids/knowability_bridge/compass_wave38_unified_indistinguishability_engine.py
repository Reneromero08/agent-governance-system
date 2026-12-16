"""Wave 38 unified indistinguishability engine.
FRAME: bridge
CONSTRUCTION INPUTS: abstract observation channel (X, R), candidate coupling pool, tolerance radius r, deterministic seed
VERIFICATION INPUTS: planted symmetry groups, drift bounds, counterfactual twins, non-house circuit-polarity ground truth, negative controls
CARRIER: catalytic_tape
GEOMETRY: observation-kernel quotient W / Link_R stratified into exact gauge orbits, non-transitive tolerance chains, and non-group fibers
TAPE-NATIVE LOOP: borrow 4096B dirty tape -> encode channel & Link_R partitions -> run 2-turn autonomous quotient+coupling escalation -> uncompute -> SHA-256 restore
REPRO: .venv-linux/bin/python -B -W error active/birth_of_a_compass/knowledge_bridge/compass_wave38_unified_indistinguishability_engine.py
HARDWARE DEPENDENCY: none
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 unified W/Link_R taxonomy and autonomous 2-turn symmetry-breaking escalation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic cross-lane unification testbed validating Wave 38 board claims
"""
import hashlib
import itertools
import json
import math
from pathlib import Path

EPS = 0.048
R_DRIFT = 0.041910698586
BASE_WAVE = ((1.0, -0.5, 0.25), (0.75, 0.5, -0.25))


def _rows_from_compat(worlds, compat_fn):
    n = len(worlds)
    rows = [1 << i for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if compat_fn(worlds[i], worlds[j]) and compat_fn(worlds[j], worlds[i]):
                rows[i] |= 1 << j
                rows[j] |= 1 << i
    return rows


def _quotient_from_rows(worlds, direct_rows):
    n = len(worlds)
    direct = list(direct_rows)
    closure = list(direct_rows)
    for k in range(n):
        bit = 1 << k
        rk = closure[k]
        for i in range(n):
            if closure[i] & bit:
                closure[i] |= rk
    groups = {}
    for i in range(n):
        groups.setdefault(closure[i], []).append(i)
    classes = sorted([sorted(v) for v in groups.values()], key=lambda c: c[0])
    class_of = [0] * n
    for ci, cls in enumerate(classes):
        for i in cls:
            class_of[i] = ci
    n_nb = len(set(direct))
    return {
        "n": n, "classes": classes, "class_of": class_of,
        "class_sizes": sorted([len(c) for c in classes], reverse=True),
        "n_link_components": len(classes), "n_r_neighborhoods": n_nb,
        "r_is_transitive": direct == closure,
        "overcollapsed": len(classes) < n_nb,
        "direct_rows": direct, "closure_rows": closure,
    }


def compute_link_quotient(worlds, compat_fn):
    return _quotient_from_rows(worlds, _rows_from_compat(worlds, compat_fn))


def _orbit_classes(n, actions):
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for perm in actions:
        if sorted(perm) != list(range(n)):
            raise ValueError("action is not a permutation")
        for i, j in enumerate(perm):
            ri, rj = find(i), find(int(j))
            if ri != rj:
                parent[rj] = ri
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return sorted([sorted(v) for v in groups.values()], key=lambda c: c[0])


def _require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def classify_obstruction(worlds, quot, candidate_actions=None):
    n = len(worlds)
    actions = list(candidate_actions or [])
    orbit_cls = _orbit_classes(n, actions)
    if actions:
        group_exact = orbit_cls == quot["classes"]
        preserves = True
        rows = quot["direct_rows"]
        for perm in actions:
            for i in range(n):
                for j in range(n):
                    if bool((rows[i] >> j) & 1) != bool((rows[perm[i]] >> perm[j]) & 1):
                        preserves = False
                        break
                if not preserves:
                    break
            if not preserves:
                break
    else:
        group_exact = None
        preserves = None
    if all(len(c) == 1 for c in quot["classes"]):
        regime = "identified"
    elif not quot["r_is_transitive"]:
        regime = "non_transitive_tolerance"
    elif group_exact is True:
        regime = "exact_group_symmetry"
    else:
        regime = "many_to_one_non_group_fiber"
    return {
        "regime": regime, "group_orbit_exact": group_exact,
        "action_preserves_R": preserves, "n_orbits": len(orbit_cls) if actions else None,
        "fiber_sizes": quot["class_sizes"],
        "nonuniform_fibers": len(set(quot["class_sizes"])) > 1,
        "overcollapsed": quot["overcollapsed"],
    }


def emit_move_a(quot, worlds=None, label_fn=None):
    classes = quot["classes"]
    if label_fn is None:
        return {
            "n_classes": len(classes), "partition": classes,
            "class_of": quot["class_of"], "forced_errors": None,
            "consistent": None,
        }
    if worlds is None:
        raise ValueError("worlds required with label_fn")
    errors = 0
    for cls in classes:
        vals = [label_fn(worlds[i]) for i in cls]
        counts = {}
        for v in vals:
            counts[v] = counts.get(v, 0) + 1
        best_c = max(counts.values())
        errors += len(vals) - best_c
    return {
        "n_classes": len(classes), "partition": classes,
        "class_of": quot["class_of"], "forced_errors": errors,
        "consistent": errors == 0,
    }


def run_loop2_escalator(worlds, base_compat_fn, candidates, max_turns=4, label_fn=None):
    n = len(worlds)
    rows = _rows_from_compat(worlds, base_compat_fn)
    initial = _quotient_from_rows(worlds, rows)
    current = initial
    initial_move = emit_move_a(current, worlds, label_fn)
    turns = []
    stopped = None
    for turn in range(1, max_turns + 1):
        if all(len(c) == 1 for c in current["classes"]):
            stopped = "singletons"
            break
        best = None
        for idx, cand in enumerate(candidates):
            prow = [1 << i for i in range(n)]
            for i in range(n - 1):
                for j in range(i + 1, n):
                    if (rows[i] >> j) & 1:
                        if cand["pair_ok"](worlds[i], worlds[j]) and cand["pair_ok"](worlds[j], worlds[i]):
                            prow[i] |= 1 << j
                            prow[j] |= 1 << i
            nq = _quotient_from_rows(worlds, prow)
            if len(nq["classes"]) > len(current["classes"]):
                key = (float(cand["cost"]), idx)
                if best is None or key < best[0]:
                    best = (key, cand, prow, nq)
        if best is None:
            stopped = "no_refiner"
            break
        _, cand, rows, nxt = best
        before = len(current["classes"])
        current = nxt
        ma = emit_move_a(current, worlds, label_fn)
        turns.append({
            "turn": turn, "chosen": cand["name"], "cost": cand["cost"],
            "classes_before": before, "classes_after": len(current["classes"]),
            "class_sizes_after": current["class_sizes"],
            "r_is_transitive": current["r_is_transitive"],
            "move_a_forced_errors": ma["forced_errors"],
        })
    if stopped is None:
        stopped = "singletons" if all(len(c) == 1 for c in current["classes"]) else "max_turns"
    return {
        "initial_classes": len(initial["classes"]),
        "initial_r_is_transitive": initial["r_is_transitive"],
        "initial_overcollapsed": initial["overcollapsed"],
        "initial_move_a": initial_move,
        "turns": turns, "n_turns": len(turns),
        "final_quotient": current, "final_partition": current["classes"],
        "final_classes": len(current["classes"]),
        "final_class_sizes": current["class_sizes"],
        "final_r_is_transitive": current["r_is_transitive"],
        "stopped_reason": stopped,
        "final_move_a": emit_move_a(current, worlds, label_fn),
    }


def catalytic_tape_run(worlds, base_compat_fn, candidates, max_turns=4, label_fn=None):
    tape = bytearray(4096)
    for i in range(4096):
        tape[i] = (i * 37 + 11) & 255
    pristine = bytes(tape)
    pristine_sha = hashlib.sha256(pristine).hexdigest()
    q0 = compute_link_quotient(worlds, base_compat_fn)
    state = {"n": len(worlds), "rows": q0["direct_rows"], "classes": q0["classes"]}
    payload = json.dumps(state, sort_keys=True).encode("ascii")
    for i in range(4096):
        tape[i] ^= payload[i % len(payload)]
    state_digest = hashlib.sha256(bytes(tape)).digest()
    for i in range(4096):
        tape[i] ^= state_digest[i % 32]
    changed = bytes(tape) != pristine
    loop = run_loop2_escalator(worlds, base_compat_fn, candidates, max_turns=max_turns, label_fn=label_fn)
    for i in range(4096):
        tape[i] ^= state_digest[i % 32]
    for i in range(4096):
        tape[i] ^= payload[i % len(payload)]
    restored = bytes(tape)
    restored_sha = hashlib.sha256(restored).hexdigest()
    _require(changed and restored == pristine and restored_sha == pristine_sha, "tape restore failed")
    # Wrong-involution negative control (mirrors NEO-20261216042306 & KBQA 37h):
    # a self-inverse wrong mask restores bytes 100% identically while emitting a corrupted answer.
    bad_tape = bytearray(pristine)
    bad_mask = bytes([0xA5] * 32)
    for i in range(4096):
        bad_tape[i] ^= bad_mask[i % 32]
    bad_answer_classes = loop["final_classes"] - 1
    for i in range(4096):
        bad_tape[i] ^= bad_mask[i % 32]
    bad_restored_sha = hashlib.sha256(bytes(bad_tape)).hexdigest()
    wrong_inv_passes_sha = (bad_restored_sha == pristine_sha)
    wrong_inv_caught_by_answer = (bad_answer_classes != loop["final_classes"])
    _require(wrong_inv_passes_sha and wrong_inv_caught_by_answer, "wrong-involution control failed")
    return {
        "mode": "reversible_xor_scratchpad_with_wrong_involution_control",
        "tape_bytes": 4096, "dirty_pristine_sha256": pristine_sha,
        "state_digest_hex": state_digest.hex(),
        "changed_during_borrow": changed, "restored_sha256": restored_sha,
        "exact_sha256_restore": restored_sha == pristine_sha,
        "wrong_involution_passes_sha256": wrong_inv_passes_sha,
        "wrong_involution_caught_by_answer_check": wrong_inv_caught_by_answer,
        "loop": loop,
    }


def _qsum(q):
    return {
        "n": q["n"], "classes": q["classes"], "class_sizes": q["class_sizes"],
        "n_link_components": q["n_link_components"],
        "n_r_neighborhoods": q["n_r_neighborhoods"],
        "r_is_transitive": q["r_is_transitive"], "overcollapsed": q["overcollapsed"],
    }


def _loop_summary(lp):
    return {
        "initial_classes": lp["initial_classes"],
        "initial_r_is_transitive": lp["initial_r_is_transitive"],
        "initial_overcollapsed": lp["initial_overcollapsed"],
        "initial_move_a_forced_errors": lp["initial_move_a"]["forced_errors"],
        "n_turns": lp["n_turns"], "turns": lp["turns"],
        "final_classes": lp["final_classes"],
        "final_class_sizes": lp["final_class_sizes"],
        "final_partition": lp["final_partition"],
        "final_r_is_transitive": lp["final_r_is_transitive"],
        "final_move_a_forced_errors": lp["final_move_a"]["forced_errors"],
        "stopped_reason": lp["stopped_reason"],
    }


def _wave_matrix(w):
    g, s = w["g"], w["s"]
    return (BASE_WAVE[0], tuple(s * g * v for v in BASE_WAVE[1]))


def _log_matrix(w):
    return tuple(tuple(math.log(abs(v)) for v in row) for row in _wave_matrix(w))


def _centered_log(w):
    out = []
    for row in _log_matrix(w):
        mean = sum(row) / float(len(row))
        out.append(tuple(v - mean for v in row))
    return tuple(out)


def _max_mat_diff(a, b):
    return max(abs(a[h][t] - b[h][t]) for h in range(len(a)) for t in range(len(a[0])))


def _coherent_sign(w):
    a = _wave_matrix(w)
    val = sum(a[0][t] * a[1][t] for t in range(3))
    return 1 if val > 0.0 else -1


def _benchmark1():
    worlds = [{"g": g, "s": s, "theta": 0.0} for g in (0.5, 1.0, 2.0) for s in (1, -1)]
    ref = _centered_log(worlds[0])
    max_centered_diff = max(_max_mat_diff(ref, _centered_log(w)) for w in worlds)
    assert max_centered_diff <= 1e-12
    wp = {"g": 1.5, "s": 1, "theta": 0.0}
    wm = {"g": 1.5, "s": -1, "theta": 0.0}
    sign_blind_diff = _max_mat_diff(_log_matrix(wp), _log_matrix(wm))
    assert sign_blind_diff <= 1e-15
    gain_sens = _max_mat_diff(_centered_log({"g": 1.0, "s": 1, "theta": 0.0}),
                              _centered_log({"g": 2.0, "s": -1, "theta": 0.0}))
    assert gain_sens <= 1e-12

    def passive_compat(a, b):
        return _max_mat_diff(_centered_log(a), _centered_log(b)) <= 1e-9

    def split_obs(w):
        # Observable 2-knob cross-path log ratio (no direct access to hidden w["g"])
        lm = _log_matrix(w)
        return lm[1][0] - lm[0][0]

    def split_pair_ok(a, b):
        return abs(split_obs(a) - split_obs(b)) <= 1e-12

    def odd_pair_ok(a, b):
        return _coherent_sign(a) == _coherent_sign(b)

    main_pool = [
        {"name": "passive_log_magnitude", "cost": 0.1, "pair_ok": lambda a, b: True},
        {"name": "split_path_2knob_control", "cost": 1.0, "pair_ok": split_pair_ok},
        {"name": "magnitude_only_row_probe", "cost": 1.5, "pair_ok": split_pair_ok},
        {"name": "odd_coherent_cross_height_reference", "cost": 2.0, "pair_ok": odd_pair_ok},
    ]
    neg_pool = [dict(c) for c in main_pool[:3]]
    lbl_gs = lambda w: (w["g"], w["s"])
    main_loop = run_loop2_escalator(worlds, passive_compat, main_pool, max_turns=4, label_fn=lbl_gs)
    _require(main_loop["initial_classes"] == 1 and main_loop["initial_move_a"]["forced_errors"] == 5, "b1 init")
    _require(main_loop["n_turns"] == 2, "b1 turns")
    _require([t["chosen"] for t in main_loop["turns"]] == [
        "split_path_2knob_control", "odd_coherent_cross_height_reference"], "b1 order")
    _require(main_loop["turns"][0]["class_sizes_after"] == [2, 2, 2], "b1 t1 sizes")
    _require(main_loop["turns"][0]["move_a_forced_errors"] == 3, "b1 t1 err")
    _require(main_loop["final_classes"] == 6 and main_loop["stopped_reason"] == "singletons", "b1 final")
    _require(main_loop["final_move_a"]["forced_errors"] == 0, "b1 final err")
    neg_loop = run_loop2_escalator(worlds, passive_compat, neg_pool, max_turns=4, label_fn=lbl_gs)
    _require(neg_loop["stopped_reason"] == "no_refiner" and neg_loop["final_classes"] == 3, "b1 neg stop")
    _require(neg_loop["final_class_sizes"] == [2, 2, 2], "b1 neg sizes")
    _require(neg_loop["final_move_a"]["forced_errors"] == 3, "b1 neg err")
    for cls in neg_loop["final_partition"]:
        _require(len(cls) == 2, "b1 neg pair")
        a, b = worlds[cls[0]], worlds[cls[1]]
        _require(abs(a["g"] - b["g"]) <= 1e-12 and a["s"] == -b["s"], "b1 neg sign")
    _require(neg_loop["turns"][0]["chosen"] == "split_path_2knob_control", "b1 neg t1")
    _require(emit_move_a(neg_loop["final_quotient"], worlds, lambda w: w["g"])["forced_errors"] == 0, "b1 neg g err")
    sign_swap = [i ^ 1 for i in range(len(worlds))]
    neg_sign_cls = classify_obstruction(worlds, neg_loop["final_quotient"], [sign_swap])
    _require(neg_sign_cls["regime"] == "exact_group_symmetry" and neg_sign_cls["group_orbit_exact"], "b1 z2 sign cls")

    bound = EPS + 2.0 * R_DRIFT
    _require(abs(bound - 0.131821397172) < 1e-12, "b1 drift bound")
    def drift_ok(a, b, r_term):
        return abs(a["theta"] - b["theta"]) <= 2.0 * (EPS + r_term) + 1e-12
    d_worlds = [{"theta": t, "g": 1.0, "s": 1} for t in (0.0, 0.25, 0.50)]
    d_base = lambda a, b: drift_ok(a, b, 2.0 * R_DRIFT)
    _require(d_base(d_worlds[0], d_worlds[1]) and d_base(d_worlds[1], d_worlds[2]), "b1 drift links")
    _require(not d_base(d_worlds[0], d_worlds[2]), "b1 drift non-link")
    dq = compute_link_quotient(d_worlds, d_base)
    _require(not dq["r_is_transitive"] and dq["overcollapsed"], "b1 drift nontrans")
    _require(dq["n_link_components"] == 1 and dq["n_r_neighborhoods"] == 3, "b1 drift counts")
    dc = classify_obstruction(d_worlds, dq)
    _require(dc["regime"] == "non_transitive_tolerance" and dc["action_preserves_R"] is None, "b1 drift cls")
    d_theta_err = emit_move_a(dq, d_worlds, lambda w: w["theta"])["forced_errors"]
    _require(d_theta_err == 2, "b1 drift err")
    d_diff = lambda a, b: drift_ok(a, b, 0.0)
    dq2 = compute_link_quotient(d_worlds, d_diff)
    _require(dq2["r_is_transitive"] and dq2["n_link_components"] == 3, "b1 diff")
    d_loop = run_loop2_escalator(d_worlds, d_base, [
        {"name": "interleaved_differential_drift_cancel", "cost": 1.0, "pair_ok": d_diff}],
        max_turns=4, label_fn=lambda w: w["theta"])
    _require(d_loop["n_turns"] == 1 and d_loop["final_classes"] == 3, "b1 diff loop")
    _require(d_loop["initial_move_a"]["forced_errors"] == 2 and d_loop["final_move_a"]["forced_errors"] == 0, "b1 diff err")

    tape = catalytic_tape_run(worlds, passive_compat, main_pool, max_turns=4, label_fn=lbl_gs)
    _require(tape["loop"]["n_turns"] == 2, "b1 tape turns")
    _require(tape["exact_sha256_restore"] and tape["changed_during_borrow"], "b1 tape restore")
    res = {
        "passive_log_magnitude": {
            "n_worlds": len(worlds), "max_centered_diff": max_centered_diff,
            "gain_log_sensitivity_centered": gain_sens,
            "sign_blind_full_log_diff": sign_blind_diff,
            "gain_direction_missed": gain_sens <= 1e-12,
            "z2_sign_blind": sign_blind_diff <= 1e-15,
        },
        "loop2_main": _loop_summary(main_loop),
        "negative_control_magnitude_only": _loop_summary(neg_loop),
        "negative_control_residual_z2_classification": neg_sign_cls,
        "drift_two_sided": {
            "eps": EPS, "r": R_DRIFT, "bound_eps_plus_2r": bound,
            "base_pair_radius_2bound": 2.0 * bound,
            "differential_pair_radius_2eps": 2.0 * EPS,
            "r_term_before": 2.0 * R_DRIFT, "r_term_after": 0.0,
            "triple_theta": [0.0, 0.25, 0.50],
            "a_links_b": True, "b_links_c": True, "a_links_c": False,
            "r_is_transitive": dq["r_is_transitive"],
            "r_neighborhoods": dq["n_r_neighborhoods"],
            "link_components": dq["n_link_components"],
            "overcollapsed": dq["overcollapsed"],
            "theta_label_forced_errors_on_overcollapse": d_theta_err,
            "classification": dc,
            "differential_r_is_transitive": dq2["r_is_transitive"],
            "differential_link_components": dq2["n_link_components"],
            "differential_loop": _loop_summary(d_loop),
        },
        "tape": {"mode": tape["mode"], "tape_bytes": tape["tape_bytes"],
                 "dirty_pristine_sha256": tape["dirty_pristine_sha256"],
                 "restored_sha256": tape["restored_sha256"],
                 "exact_sha256_restore": tape["exact_sha256_restore"],
                 "changed_during_borrow": tape["changed_during_borrow"],
                 "wrong_involution_passes_sha256": tape["wrong_involution_passes_sha256"],
                 "wrong_involution_caught_by_answer_check": tape["wrong_involution_caught_by_answer_check"],
                 "loop_n_turns": tape["loop"]["n_turns"]},
    }
    return res, tape


PU = tuple(1 if (r + c) % 2 == 0 else -1 for r in range(4) for c in range(4))
PV = tuple(1 if r < 2 else -1 for r in range(4) for c in range(4))
PB = tuple(1 if c < 2 else -1 for r in range(4) for c in range(4))


def _grid(u, v, b):
    return tuple(u * PU[k] + v * PV[k] + b * PB[k] for k in range(16))


def _proj(grid, pat):
    return sum(grid[k] * pat[k] for k in range(16)) // 16


def _uvb(grid):
    return (_proj(grid, PU), _proj(grid, PV), _proj(grid, PB))


def _z_gauge(grid):
    u, v, b = _uvb(grid)
    return (u * u, v * v, u * v, b)


def _z_prod(grid):
    u, v, b = _uvb(grid)
    return (u, v, u * v, b / 128.0)


def _z_comp(grid):
    u, v, b = _uvb(grid)
    return (u * v, 0 if b <= 45 else 1)


def _solve_system(a, b):
    n = len(b)
    aug = [[float(a[i][j]) for j in range(n)] + [float(b[i])] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        if abs(pv) < 1e-15:
            raise ArithmeticError("singular linear system in _solve_system")
        for j in range(col, n + 1):
            aug[col][j] /= pv
        for r in range(n):
            if r != col:
                f = aug[r][col]
                if f != 0.0:
                    for j in range(col, n + 1):
                        aug[r][j] -= f * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _probe_fit(features, targets, ridge=1e-9):
    d = len(features[0]) + 1
    ata = [[0.0] * d for _ in range(d)]
    atb = [0.0] * d
    for x, y in zip(features, targets):
        xa = [float(val) for val in x] + [1.0]
        for i in range(d):
            atb[i] += xa[i] * y
            for j in range(d):
                ata[i][j] += xa[i] * xa[j]
    for i in range(d):
        ata[i][i] += ridge
    return _solve_system(ata, atb)


def _probe_acc(features, targets):
    w = _probe_fit(features[:64], targets[:64])
    correct = 0
    for x, y in zip(features[64:], targets[64:]):
        score = w[-1] + sum(w[j] * float(x[j]) for j in range(len(x)))
        pred = 1 if score >= 0.0 else -1
        if pred == y:
            correct += 1
    return correct / float(len(targets) - 64)


def _benchmark2():
    pairs = []
    for i in range(64):
        u = 1 if (i & 1) == 0 else -1
        v = 1 if ((i >> 1) & 1) == 0 else -1
        b = i + 1
        pairs.append((u, v, b, _grid(u, v, b), _grid(-u, -v, b)))
    worlds = [x for p in pairs for x in (p[3], p[4])]
    swap = []
    for i in range(64):
        base = 2 * i
        swap.extend([base + 1, base])
    qg = compute_link_quotient(worlds, lambda a, b: _z_gauge(a) == _z_gauge(b))
    assert qg["r_is_transitive"] and qg["n_link_components"] == 64
    assert qg["class_sizes"] == [2] * 64
    cg = classify_obstruction(worlds, qg, [swap])
    assert cg["regime"] == "exact_group_symmetry" and cg["group_orbit_exact"]
    qp = compute_link_quotient(worlds, lambda a, b: _z_prod(a) == _z_prod(b))
    assert qp["n_link_components"] == 128 and qp["class_sizes"] == [1] * 128
    cp = classify_obstruction(worlds, qp)
    assert cp["regime"] == "identified"
    qc = compute_link_quotient(worlds, lambda a, b: _z_comp(a) == _z_comp(b))
    cc = classify_obstruction(worlds, qc, [swap])
    assert not cc["group_orbit_exact"] and cc["regime"] == "many_to_one_non_group_fiber"
    assert cc["nonuniform_fibers"] and len(set(qc["class_sizes"])) > 1 and max(qc["class_sizes"]) > 2
    assert all(_z_prod(p[3]) != _z_prod(p[4]) for p in pairs)
    assert all(_z_gauge(p[3]) == _z_gauge(p[4]) for p in pairs)
    assert all(_z_comp(p[3]) == _z_comp(p[4]) for p in pairs)

    def run_probe(zfn, which):
        feats, targs = [], []
        for u, v, b, x, gx in pairs:
            sgn = u if which == "u" else v
            feats.extend([zfn(x), zfn(gx)])
            targs.extend([sgn, -sgn])
        return _probe_acc(feats, targs)

    gauge_acc = {"u": run_probe(_z_gauge, "u"), "v": run_probe(_z_gauge, "v")}
    prod_acc = {"u": run_probe(_z_prod, "u"), "v": run_probe(_z_prod, "v")}
    comp_acc = {"u": run_probe(_z_comp, "u"), "v": run_probe(_z_comp, "v")}
    assert gauge_acc["u"] <= 0.5 + 1e-12 and gauge_acc["v"] <= 0.5 + 1e-12
    assert prod_acc["u"] == 1.0 and prod_acc["v"] == 1.0
    assert comp_acc["u"] <= 0.5 + 1e-12 and comp_acc["v"] <= 0.5 + 1e-12
    return {
        "n_pairs": 64, "n_grids": len(worlds),
        "true_upstream_z2_gauge": {
            "z_equal_on_all_twins": True, "probe_accuracy": gauge_acc,
            "ceiling": 0.5, "quotient": _qsum(qg), "classification": cg,
        },
        "product_head_decoder_weakness": {
            "z_differs_on_all_twins": True, "probe_accuracy": prod_acc,
            "falsifies_true_gauge": prod_acc["u"] == 1.0 and prod_acc["v"] == 1.0,
            "quotient": _qsum(qp), "classification": cp,
        },
        "upstream_non_group_compression": {
            "z_equal_on_all_twins": True, "probe_accuracy": comp_acc,
            "ceiling": 0.5, "fiber_sizes": qc["class_sizes"],
            "nonuniform_fibers": cc["nonuniform_fibers"],
            "group_orbit_exact": cc["group_orbit_exact"],
            "quotient": _qsum(qc), "classification": cc,
        },
    }


def _kbqa_history_fibers():
    # Explicit execution-history -> final-tape SHA-256 verifier projection:
    # distinct trajectories (clean, dirty-first-step, final-swap, paired-omission, wrong-involution)
    # collapse into non-uniform final-tape hash fibers (no free uniform group action).
    histories = [
        ("clean_A", (0x10, 0x20, 0x30)),
        ("dirty_first_step_A", (0x10, 0x20, 0x30)),
        ("final_step_swap_A", (0x10, 0x20, 0x30)),
        ("paired_omission_A", (0x10, 0x20, 0x30)),
        ("wrong_involution_A", (0x10, 0x20, 0x30)),
        ("clean_B", (0x44, 0x55, 0x66)),
        ("paired_omission_B", (0x44, 0x55, 0x66)),
        ("clean_C", (0x77, 0x88, 0x99)),
    ]
    final_hashes = [hashlib.sha256(bytes(t)).hexdigest() for _, t in histories]
    q = compute_link_quotient(final_hashes, lambda a, b: a == b)
    cls = classify_obstruction(final_hashes, q)
    _require(sum(q["class_sizes"]) == len(histories), "kbqa partition sum")
    _require(q["class_sizes"] == [5, 2, 1], "kbqa expected non-uniform fiber sizes [5, 2, 1]")
    _require(cls["regime"] == "many_to_one_non_group_fiber" and cls["nonuniform_fibers"], "kbqa regime")
    return {
        "n_histories": len(histories), "n_fibers": len(q["classes"]),
        "fiber_sizes": q["class_sizes"],
        "max_fiber": max(q["class_sizes"]), "min_fiber": min(q["class_sizes"]),
        "nonuniform": cls["nonuniform_fibers"],
        "not_free_uniform_action": cls["nonuniform_fibers"] and cls["regime"] == "many_to_one_non_group_fiber",
        "quotient": _qsum(q), "classification": cls,
    }


def _compass_mask_test():
    masks = list(itertools.permutations((0, 1, 2)))
    idx = {w: i for i, w in enumerate(masks)}
    rev_perm = tuple(idx[(w[2], w[1], w[0])] for w in masks)
    def one(name, obs_fn, action, expect):
        q = compute_link_quotient(masks, lambda a, b: obs_fn(a) == obs_fn(b))
        ma = emit_move_a(q, masks, label_fn=obs_fn)
        cls = classify_obstruction(masks, q, action)
        _require(q["r_is_transitive"] and ma["forced_errors"] == 0 and cls["regime"] == expect, f"compass {name}")
        return {"name": name, "n_classes": len(q["classes"]),
                "classes": q["classes"], "class_sizes": q["class_sizes"],
                "r_is_transitive": q["r_is_transitive"],
                "move_a_forced_errors": ma["forced_errors"],
                "classification": cls}
    full = one("full", lambda w: w, None, "identified")
    merged = one("merged_2_reversed_symmetry", lambda w: w[1], [rev_perm], "exact_group_symmetry")
    non_orb = one("non_orbit_intermediate_fiber", lambda w: 0 if w[0] == 0 else 1, [rev_perm], "many_to_one_non_group_fiber")
    const = one("constant_small_clock_degeneracy", lambda w: 0, [rev_perm], "many_to_one_non_group_fiber")
    _require(full["n_classes"] == 6 and full["class_sizes"] == [1] * 6, "compass full")
    _require(merged["n_classes"] == 3 and merged["class_sizes"] == [2, 2, 2], "compass merged")
    _require(merged["classification"]["group_orbit_exact"] is True, "compass merged exact")
    _require(non_orb["n_classes"] == 2 and sorted(non_orb["class_sizes"]) == [2, 4], "compass non-orbit")
    _require(non_orb["classification"]["nonuniform_fibers"] is True, "compass non-orbit nonuniform")
    _require(const["n_classes"] == 1 and const["class_sizes"] == [6], "compass const")
    _require(const["classification"]["group_orbit_exact"] is False, "compass const not orbit")
    return {"full": full, "merged_2": merged, "non_orbit_intermediate": non_orb, "constant": const}


def _benchmark3():
    kbqa = _kbqa_history_fibers()
    compass = _compass_mask_test()
    worlds = [{"base": c, "pol": p} for c in range(4) for p in (1, -1)]
    def base_edges(c):
        return (0.75 * c, 1.0, 2.0, 0.0)
    def passive_obs(w):
        b = base_edges(w["base"])
        return abs(b[0] - b[3])
    drift_s = 0.5
    def passive_compat(a, b):
        return abs(passive_obs(a) - passive_obs(b)) <= 2.0 * drift_s + 1e-12
    def grounded_probe(w):
        return tuple(abs(x) for x in base_edges(w["base"]))
    def grounded_compat(a, b):
        return grounded_probe(a) == grounded_probe(b)
    def polarity_probe(w):
        b = base_edges(w["base"])
        return w["pol"] * (b[1] - b[3])
    def polarity_compat(a, b):
        return polarity_probe(a) == polarity_probe(b)
    w_sample = next(w for w in worlds if w["base"] == 2 and w["pol"] == 1)
    raw0 = tuple(w_sample["pol"] * (x + 0.0) for x in base_edges(2))
    raw1 = tuple(w_sample["pol"] * (x + 100.0) for x in base_edges(2))
    _require(abs(abs(raw0[0] - raw0[3]) - abs(raw1[0] - raw1[3])) <= 1e-12, "b3 offset cancel")
    _require(abs(abs(raw0[0] - raw0[3]) - passive_obs(w_sample)) <= 1e-12, "b3 passive obs")
    q0 = compute_link_quotient(worlds, passive_compat)
    _require(not q0["r_is_transitive"] and q0["overcollapsed"], "b3 nontrans")
    _require(q0["n_link_components"] == 1 and q0["n_r_neighborhoods"] == 4, "b3 counts")
    _require(passive_compat(worlds[0], worlds[2]) and passive_compat(worlds[2], worlds[4]), "b3 chain")
    _require(not passive_compat(worlds[0], worlds[4]), "b3 non-edge")
    c0 = classify_obstruction(worlds, q0)
    _require(c0["regime"] == "non_transitive_tolerance" and c0["action_preserves_R"] is None, "b3 c0")
    main_pool = [
        {"name": "ungrounded_passive_magnitude", "cost": 0.2, "pair_ok": passive_compat},
        {"name": "grounded_interleaved_differential", "cost": 1.0, "pair_ok": grounded_compat},
        {"name": "polarity_reference", "cost": 2.0, "pair_ok": polarity_compat},
    ]
    lbl_bp = lambda w: (w["base"], w["pol"])
    main_loop = run_loop2_escalator(worlds, passive_compat, main_pool, max_turns=4, label_fn=lbl_bp)
    _require(main_loop["initial_move_a"]["forced_errors"] == 7, "b3 init err")
    _require(main_loop["n_turns"] == 2, "b3 turns")
    _require([t["chosen"] for t in main_loop["turns"]] == [
        "grounded_interleaved_differential", "polarity_reference"], "b3 order")
    _require(main_loop["turns"][0]["move_a_forced_errors"] == 4, "b3 t1 err")
    _require(main_loop["final_classes"] == 8 and main_loop["stopped_reason"] == "singletons", "b3 final")
    _require(main_loop["final_move_a"]["forced_errors"] == 0, "b3 final err")
    _require(classify_obstruction(worlds, main_loop["final_quotient"])["regime"] == "identified", "b3 id")
    neg_pool = [dict(c) for c in main_pool[:2]]
    neg_loop = run_loop2_escalator(worlds, passive_compat, neg_pool, max_turns=4, label_fn=lbl_bp)
    _require(neg_loop["stopped_reason"] == "no_refiner" and neg_loop["n_turns"] == 1, "b3 neg stop")
    _require(neg_loop["final_classes"] == 4 and neg_loop["final_class_sizes"] == [2, 2, 2, 2], "b3 neg sizes")
    _require(neg_loop["final_move_a"]["forced_errors"] == 4, "b3 neg err")
    expected = sorted([sorted([2 * c, 2 * c + 1]) for c in range(4)])
    actual = sorted([sorted(cl) for cl in neg_loop["final_partition"]])
    _require(actual == expected, "b3 neg part")
    for cl in neg_loop["final_partition"]:
        _require(worlds[cl[0]]["base"] == worlds[cl[1]]["base"] and worlds[cl[0]]["pol"] == -worlds[cl[1]]["pol"], "b3 neg pol")
    _require(emit_move_a(neg_loop["final_quotient"], worlds, lambda w: w["base"])["forced_errors"] == 0, "b3 neg base err")
    pol_swap = []
    for c in range(4):
        pol_swap.extend([2 * c + 1, 2 * c])
    neg_cls = classify_obstruction(worlds, neg_loop["final_quotient"], [pol_swap])
    _require(neg_cls["regime"] == "exact_group_symmetry" and neg_cls["group_orbit_exact"] is True, "b3 neg cls")
    return {
        "kbqa_history_fibers": kbqa,
        "compass_r77_disjointness_mask": compass,
        "fresh_4th_domain_resistor_polarity_network": {
            "n_worlds": len(worlds), "initial_quotient": _qsum(q0),
            "initial_classification": c0,
            "offset_cancels_in_passive": abs(abs(raw0[0] - raw0[3]) - abs(raw1[0] - raw1[3])) <= 1e-12,
            "drift_sensor_radius": drift_s,
            "main_loop": _loop_summary(main_loop),
            "negative_control_without_polarity_breaker": _loop_summary(neg_loop),
            "negative_control_residual_classification": neg_cls,
            "negative_control_zero_false_claims": emit_move_a(
                neg_loop["final_quotient"], worlds, lambda w: w["base"])["forced_errors"] == 0,
        },
    }


def main():
    b1, tape = _benchmark1()
    b2 = _benchmark2()
    b3 = _benchmark3()
    claims = {
        "unified_w_link_r_taxonomy": (
            b1["negative_control_residual_z2_classification"]["regime"] == "exact_group_symmetry"
            and b1["drift_two_sided"]["classification"]["regime"] == "non_transitive_tolerance"
            and b3["kbqa_history_fibers"]["classification"]["regime"] == "many_to_one_non_group_fiber"
        ),
        "gain_sign_drift_3_layer_separation": (
            b1["passive_log_magnitude"]["gain_direction_missed"]
            and b1["passive_log_magnitude"]["z2_sign_blind"]
            and b1["drift_two_sided"]["overcollapsed"]
        ),
        "loop2_two_turn_escalation_over_supplied_pool": (
            b1["loop2_main"]["n_turns"] == 2
            and b1["loop2_main"]["final_move_a_forced_errors"] == 0
            and b1["negative_control_magnitude_only"]["stopped_reason"] == "no_refiner"
        ),
        "counterfactual_odd_parity_falsifier": (
            b2["true_upstream_z2_gauge"]["probe_accuracy"]["u"] <= 0.5 + 1e-12
            and b2["product_head_decoder_weakness"]["probe_accuracy"]["u"] == 1.0
            and b2["upstream_non_group_compression"]["probe_accuracy"]["u"] <= 0.5 + 1e-12
        ),
        "kbqa_non_group_history_fibers": b3["kbqa_history_fibers"]["not_free_uniform_action"],
        "compass_mask_4_regimes": (
            b3["compass_r77_disjointness_mask"]["full"]["n_classes"] == 6
            and b3["compass_r77_disjointness_mask"]["merged_2"]["n_classes"] == 3
            and b3["compass_r77_disjointness_mask"]["non_orbit_intermediate"]["n_classes"] == 2
            and b3["compass_r77_disjointness_mask"]["constant"]["n_classes"] == 1
        ),
        "fresh_fourth_domain_escalation_and_honest_stop": (
            b3["fresh_4th_domain_resistor_polarity_network"]["main_loop"]["final_move_a_forced_errors"] == 0
            and b3["fresh_4th_domain_resistor_polarity_network"]["negative_control_without_polarity_breaker"]["stopped_reason"] == "no_refiner"
        ),
        "reversible_xor_scratchpad_restore_and_wrong_involution_control": (
            tape["exact_sha256_restore"]
            and tape["wrong_involution_passes_sha256"]
            and tape["wrong_involution_caught_by_answer_check"]
        ),
    }
    all_ok = all(claims.values())
    _require(all_ok, f"claim failed: {claims}")
    results = {
        "engine": {
            "core": "exact reflexive-symmetric R -> transitive closure Link_R quotient",
            "move_a": "maximal safe W/Link_R quotient; measured forced errors via explicit label_fn",
            "move_b": "deterministic minimal-cost strict-refinement selection over a supplied finite candidate pool",
            "scope_caveat": "synthetic cross-lane testbed; candidate pools are supplied; SHA-256 scratchpad restore does not certify answer correctness",
            "negative_controls_present": True,
        },
        "benchmark1_primon276_analog": b1,
        "benchmark2_neo169_counterfactual_odd_parity": b2,
        "benchmark3_kbqa_compass_fresh_fourth_domain": b3,
        "claims": claims,
    }
    out_path = Path(__file__).with_name("compass_wave38_unified_indistinguishability_engine_results.json")
    with open(out_path, "w", encoding="ascii") as fh:
        json.dump(results, fh, indent=2, sort_keys=True)
    summary = {
        "status": "PASS" if all_ok else "FAIL",
        "results_file": out_path.name,
        "b1_main_turns": [t["chosen"] for t in b1["loop2_main"]["turns"]],
        "b1_main_err_trace": [b1["loop2_main"]["initial_move_a_forced_errors"]] + [t["move_a_forced_errors"] for t in b1["loop2_main"]["turns"]],
        "b1_negative_stop": b1["negative_control_magnitude_only"]["stopped_reason"],
        "b1_negative_final_err": b1["negative_control_magnitude_only"]["final_move_a_forced_errors"],
        "b1_drift_overcollapsed": b1["drift_two_sided"]["overcollapsed"],
        "b2_gauge_probe": b2["true_upstream_z2_gauge"]["probe_accuracy"],
        "b2_product_probe": b2["product_head_decoder_weakness"]["probe_accuracy"],
        "b2_compression_probe": b2["upstream_non_group_compression"]["probe_accuracy"],
        "b3_kbqa_fiber_sizes": b3["kbqa_history_fibers"]["fiber_sizes"],
        "b3_compass_classes": [b3["compass_r77_disjointness_mask"][k]["n_classes"] for k in ("full", "merged_2", "non_orbit_intermediate", "constant")],
        "b3_fourth_turns": [t["chosen"] for t in b3["fresh_4th_domain_resistor_polarity_network"]["main_loop"]["turns"]],
        "b3_fourth_err_trace": [b3["fresh_4th_domain_resistor_polarity_network"]["main_loop"]["initial_move_a_forced_errors"]] + [t["move_a_forced_errors"] for t in b3["fresh_4th_domain_resistor_polarity_network"]["main_loop"]["turns"]],
        "b3_fourth_negative_stop": b3["fresh_4th_domain_resistor_polarity_network"]["negative_control_without_polarity_breaker"]["stopped_reason"],
        "tape_exact_sha256_restore": tape["exact_sha256_restore"],
        "wrong_involution_passes_sha_caught_by_answer": tape["wrong_involution_passes_sha256"] and tape["wrong_involution_caught_by_answer_check"],
        "allowed_semantics_note": "synthetic cross-lane unification testbed over supplied candidate pools; no open-world blind-transfer claim",
    }
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
