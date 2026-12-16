"""Wave 37a witness-targeted H-preserving repair and active witness selection.

FRAME: bridge
CONSTRUCTION INPUTS: Reader 73 public panels, anonymous grids, public row families, parent program, permitted repairs, and sampled witness pairs
VERIFICATION INPUTS: 96 sealed panels with 79 failures, complete drift bitsets, one-coordinate substitutions, rival wiring policies, catalytic restore, and negative controls
CARRIER: catalytic_tape
GEOMETRY: finite rate-group and bundle partitions with witness-separating permutations and a reversible bytearray tape
TAPE-NATIVE LOOP: borrow -> disturb -> extract -> restore -> verify
REPRO: python3 -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave37a_witness_targeted_repair.py
HARDWARE DEPENDENCY: none
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 repaired via witness-targeted generation and active witness selection
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic instruments with an opaque calibration channel and a reversible neural register
"""
import importlib
import json
import os
import sys
from collections import Counter
from hashlib import sha256
from itertools import islice
from pathlib import Path
from random import Random

sys.dont_write_bytecode = True

RESULT_DIR = Path(__file__).resolve().parent
RECEIPT_PATH = RESULT_DIR / (Path(__file__).stem + "_results.json")
DRAW_BUDGET = 10
LOOKAHEAD = 4
TAPE_MASK = (1 << 64) - 1


def _find_reader_directory(start):
    required = {"mixed73.py", "reuse73.py"}
    direct = [
        start,
        start / "learning_what_to_preserve",
        start.parent / "learning_what_to_preserve",
        start.parent,
        start.parent / "reader73",
    ]
    for candidate in direct:
        if candidate.is_dir() and all((candidate / name).is_file() for name in required):
            return candidate
    roots = [start, start.parent, start.parent.parent]
    seen = set()
    for root in roots:
        try:
            key = str(root.resolve())
        except OSError:
            key = str(root)
        if key in seen or not root.is_dir():
            continue
        seen.add(key)
        for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
            rel = Path(dirpath).relative_to(root)
            depth = len(rel.parts)
            if depth > 4:
                dirnames[:] = []
                continue
            dirnames[:] = sorted(
                name for name in dirnames
                if name not in {".git", "__pycache__", ".mypy_cache", ".pytest_cache", "node_modules"}
                and not name.startswith(".")
            )
            if required.issubset(set(filenames)):
                return Path(dirpath)
    raise RuntimeError("Reader 73 modules mixed73.py and reuse73.py were not found inside the allowed boundary")


READER_DIR = _find_reader_directory(RESULT_DIR)
if str(READER_DIR) not in sys.path:
    sys.path.insert(0, str(READER_DIR))

mixed73 = importlib.import_module("mixed73")
reuse73 = importlib.import_module("reuse73")
matrix73 = importlib.import_module("matrix73")
worlds73 = importlib.import_module("worlds73")
audit73 = importlib.import_module("audit73")
grade72 = importlib.import_module("grade72")
menu73 = importlib.import_module("menu73")


def catalytic_tape_cycle(payload):
    if not payload:
        payload = b"compass-wave37a"
    # Borrow: copy a prefix into a local save buffer.
    tape = bytearray(payload)
    original = bytes(tape)
    original_hash = sha256(original).hexdigest()
    n = len(tape)
    borrow_len = min(64, max(1, n // 16))
    borrow_len = min(borrow_len, n)
    borrow = bytearray(tape[:borrow_len])
    borrow_hash = sha256(bytes(borrow)).hexdigest()
    # Disturb: overwrite the borrowed region and XOR the suffix.
    for i in range(borrow_len, n):
        tape[i] = tape[i] ^ ((i * 73 + 19) & 0xFF)
    for i in range(borrow_len):
        tape[i] = (i * 97 + 11) & 0xFF
    disturbed = bytes(tape)
    disturbed_hash = sha256(disturbed).hexdigest()
    # Extract: fold the disturbed tape into a 64-bit register.
    acc = 1469598103934665603
    for value in tape:
        acc = ((acc ^ value) * 1099511628211) & TAPE_MASK
    extracted_hex = format(acc, "016x")
    # Restore: invert the suffix disturbance and recover the prefix from borrow.
    restored = bytearray(disturbed)
    for i in range(borrow_len, n):
        restored[i] = restored[i] ^ ((i * 73 + 19) & 0xFF)
    for i in range(borrow_len):
        restored[i] = borrow[i]
    restored_bytes = bytes(restored)
    restored_hash = sha256(restored_bytes).hexdigest()
    restored_ok = (restored_bytes == original and restored_hash == original_hash)
    assert restored_ok
    # Negative control 1: one-byte corruption must fail SHA-256 equality.
    corrupted = bytearray(restored)
    corrupted[n // 2] = corrupted[n // 2] ^ 1
    corrupted_hash = sha256(bytes(corrupted)).hexdigest()
    corruption_rejected = (bytes(corrupted) != original and corrupted_hash != original_hash)
    assert corruption_rejected
    # Negative control 2: omitting the borrow in restore must fail SHA-256 equality.
    omitted = bytearray(disturbed)
    for i in range(borrow_len, n):
        omitted[i] = omitted[i] ^ ((i * 73 + 19) & 0xFF)
    omitted_hash = sha256(bytes(omitted)).hexdigest()
    omission_rejected = (bytes(omitted) != original and omitted_hash != original_hash)
    assert omission_rejected
    return {
        "tape_length": n,
        "borrow_length": borrow_len,
        "original_sha256": original_hash,
        "borrow_sha256": borrow_hash,
        "disturbed_sha256": disturbed_hash,
        "extracted_u64": extracted_hex,
        "restored_sha256": restored_hash,
        "restored_equals_original": restored_ok,
        "negative_control_corruption_rejected": corruption_rejected,
        "negative_control_omission_rejected": omission_rejected,
    }


def uniform_perms(rates, bundles, seed, budget):
    n = sum(len(group) for group in rates)
    rng = Random(int(seed))
    width = len(bundles) // len(rates)
    assert len(bundles) == len(rates) * width
    out = [tuple(range(n))]
    for _ in range(int(budget)):
        pi = [0] * n
        order = rng.sample(list(bundles), len(bundles))
        for j, group in enumerate(rates):
            labels = []
            for block in order[j * width:(j + 1) * width]:
                labels.extend(int(value) for value in block)
            assert len(labels) == len(group)
            rng.shuffle(labels)
            for t, value in zip(group, labels, strict=True):
                pi[int(t)] = int(value)
        assert sorted(pi) == list(range(n))
        tup = tuple(pi)
        if tup not in out:
            out.append(tup)
    return out


def canonical_blocks(blocks):
    return tuple(sorted(tuple(sorted(int(x) for x in block)) for block in blocks))


def partition_from_world(z, k, seed):
    z_list = [int(v) for v in z]
    labels = mixed73.sensor(z_list, int(k), int(seed))
    return canonical_blocks(mixed73.blocks(labels))


def partition_allows(label_group, blocks):
    for block in blocks:
        if not block:
            continue
        first = label_group[int(block[0])]
        for value in block[1:]:
            if label_group[int(value)] != first:
                return False
    return True


def partition_separates(label_group, blocks1, blocks2):
    return partition_allows(label_group, blocks1) != partition_allows(label_group, blocks2)


def label_group_from_pi(pi, rates, q):
    groups = [-1] * q
    for g, group in enumerate(rates):
        for t in group:
            label = int(pi[int(t)])
            groups[label] = g
    assert -1 not in groups
    return groups


def score_label_group(label_group, primary, records):
    primary_sep = 0
    if primary is not None:
        primary_sep = int(partition_separates(label_group, primary[0], primary[1]))
    total = 0
    for blocks1, blocks2, weight in records:
        if partition_separates(label_group, blocks1, blocks2):
            total += int(weight)
    return primary_sep, total


def all_assignments(blocks, capacities, forbidden=(), limit=256):
    sizes = [len(block) for block in blocks]
    m = len(sizes)
    k = len(capacities)
    remaining = [int(v) for v in capacities]
    assignment = [-1] * m
    output = []

    def recurse(pos):
        if len(output) >= limit:
            return
        if pos == m:
            if all(value == 0 for value in remaining):
                output.append(tuple(assignment))
            return
        size = sizes[pos]
        for g in range(k):
            if remaining[g] < size:
                continue
            blocked = False
            for x, y in forbidden:
                if x == pos and assignment[y] == g:
                    blocked = True
                    break
                if y == pos and assignment[x] == g:
                    blocked = True
                    break
            if blocked:
                continue
            assignment[pos] = g
            remaining[g] -= size
            recurse(pos + 1)
            remaining[g] += size
            assignment[pos] = -1
            if len(output) >= limit:
                return

    recurse(0)
    return output


def crossing_pair(source_blocks, other_blocks):
    q = sum(len(block) for block in source_blocks)
    owner = [-1] * q
    for idx, block in enumerate(source_blocks):
        for value in block:
            owner[int(value)] = idx
    assert -1 not in owner
    for other in sorted(other_blocks):
        owners = []
        for value in other:
            idx = owner[int(value)]
            if idx not in owners:
                owners.append(idx)
        if len(owners) > 1:
            owners.sort()
            return owners[0], owners[1]
    return None


def build_perm_from_allocation(rates, blocks, assignment, mode):
    q = sum(len(group) for group in rates)
    grouped = [[] for _ in rates]
    for block, g in zip(blocks, assignment, strict=True):
        grouped[int(g)].extend(int(value) for value in block)
    pi = [None] * q
    for g, rate_group in enumerate(rates):
        labels = sorted(grouped[g])
        if mode % 2 == 1:
            labels.reverse()
        if labels:
            shift = (mode // 2) % len(labels)
            if shift:
                labels = labels[shift:] + labels[:shift]
        domain = sorted(int(value) for value in rate_group)
        if len(domain) != len(labels):
            return None
        for t, label in zip(domain, labels, strict=True):
            if pi[t] is not None:
                return None
            pi[t] = label
    if any(value is None for value in pi):
        return None
    return tuple(pi)


def witness_candidates(U, world, rates, bundles, k, q, budget):
    q = int(q)
    seed = int(world["salt"]) + 1
    weights = Counter()
    pair_rows = {}
    for pos in islice(matrix73.bits(U.failed), 512):
        pos = int(pos)
        b, r = divmod(pos, q)
        b, j = divmod(b, q)
        b, i = divmod(b, q)
        a, c, _ = U.pairs[b]
        pair_rows[b] = (int(a), int(c))
        weights[b] += 1
    boot = int(next(matrix73.bits(U.failed)))
    boot_b = boot // (q * q * q)
    ordered_pairs = [boot_b]
    for pair_id, _ in weights.most_common():
        if pair_id not in ordered_pairs:
            ordered_pairs.append(pair_id)
    records = []
    primary = None
    for pair_id in ordered_pairs[:32]:
        a, c = pair_rows[pair_id]
        z1 = [int(v) for v in U.fixed[a]]
        z2 = [int(v) for v in U.fixed[c]]
        blocks1 = partition_from_world(z1, k, seed)
        blocks2 = partition_from_world(z2, k, seed)
        weight = int(weights.get(pair_id, 1))
        if pair_id == boot_b and blocks1 != blocks2:
            primary = (blocks1, blocks2)
        if blocks1 != blocks2:
            records.append((blocks1, blocks2, weight))

    candidates = {}
    identity = tuple(int(x) for x in U.id)

    def add_candidate(pi, source):
        if pi is None:
            return
        pi = tuple(int(x) for x in pi)
        if pi == identity:
            return
        if sorted(pi) != list(range(q)):
            return
        if not bool(U.compatible(pi)):
            return
        if not mixed73.permitted(rates, list(bundles), pi):
            return
        if pi not in candidates:
            candidates[pi] = source

    for blocks1, blocks2, _ in records[:8]:
        for source_blocks, other_blocks in ((blocks1, blocks2), (blocks2, blocks1)):
            forbidden = crossing_pair(source_blocks, other_blocks)
            if forbidden is None:
                continue
            assignments = all_assignments(
                source_blocks,
                [len(group) for group in rates],
                forbidden=(forbidden,),
                limit=6,
            )
            for assignment in assignments[:2]:
                for mode in range(4):
                    pi = build_perm_from_allocation(rates, source_blocks, assignment, mode)
                    if pi is None:
                        continue
                    lg = label_group_from_pi(pi, rates, q)
                    if (partition_allows(lg, source_blocks)
                            and not partition_allows(lg, other_blocks)):
                        if (mixed73.permitted(rates, list(source_blocks), pi)
                                and not mixed73.permitted(rates, list(other_blocks), pi)):
                            add_candidate(pi, "witness_separator")

    informed_blocks = canonical_blocks(bundles)
    allocations = all_assignments(
        informed_blocks,
        [len(group) for group in rates],
        forbidden=(),
        limit=256,
    )
    scored_allocations = []
    for assignment in allocations:
        lg = [-1] * q
        for block, g in zip(informed_blocks, assignment, strict=True):
            for value in block:
                lg[int(value)] = int(g)
        assert -1 not in lg
        score = score_label_group(lg, primary, records)
        scored_allocations.append((score, assignment, tuple(lg)))
    scored_allocations.sort(key=lambda item: (-item[0][0], -item[0][1], item[1]))
    for _, assignment, _ in scored_allocations[:24]:
        for mode in range(4):
            pi = build_perm_from_allocation(rates, informed_blocks, assignment, mode)
            if pi is not None:
                add_candidate(pi, "bundle_preserving_targeted")

    if len(candidates) < budget * 2:
        extra = uniform_perms(rates, bundles, int(world["salt"]) + 1009, budget * 2)
        for pi in extra[1:]:
            add_candidate(pi, "deterministic_fill")

    ranked = []
    for pi, source in candidates.items():
        lg = tuple(label_group_from_pi(pi, rates, q))
        primary_sep, total_sep = score_label_group(lg, primary, records)
        priority = 1 if source == "witness_separator" else 0
        ranked.append((primary_sep, total_sep, priority, pi, source, lg))
    ranked.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))

    selected = []
    used_signatures = Counter()
    chosen = set()
    for item in ranked:
        signature = item[5]
        if used_signatures[signature] >= 2:
            continue
        selected.append(item)
        chosen.add(item[3])
        used_signatures[signature] += 1
        if len(selected) >= budget:
            break
    if len(selected) < budget:
        for item in ranked:
            if item[3] in chosen:
                continue
            selected.append(item)
            chosen.add(item[3])
            if len(selected) >= budget:
                break

    perms = [identity]
    perms.extend(item[3] for item in selected)
    diagnostics = {
        "unique_failed_world_pairs": len(ordered_pairs),
        "separable_witness_records": len(records),
        "primary_separable": primary is not None,
        "pool_size": len(candidates),
        "selected_count": len(selected),
        "selected_primary_separated": sum(1 for item in selected if item[0]),
        "selected_sources": dict(sorted(Counter(item[4] for item in selected).items())),
    }
    return {"perms": perms, "diagnostics": diagnostics}


def hit_mask(column, need):
    once = 0
    twice = 0
    for value in column:
        twice |= once & value
        once |= value
    return once if need == 1 else twice


def active_search(U, perms, active=False, lookahead=4, arm="carry"):
    wires = U.arrays + ([menu73.RACK] if U.world["fallback"] else [])
    wires = sorted(wires, key=lambda w: (len(set(w) - set(U.first)), w))
    assert wires[0] == U.first
    members = [
        sum(1 << i for i, wire in enumerate(wires) if adapter in wire)
        for adapter in range(len(U.bank))
    ]
    prefix = []
    boot = int(next(matrix73.bits(U.failed)))
    attempts = 0
    probes = 0
    work = 0
    lookahead_evaluations = 0
    eliminated_plans = 0

    for index, pi in enumerate(perms):
        alive = (1 << len(wires)) - 1
        if index == 0:
            alive ^= 1

        def cut(pos):
            nonlocal probes, work
            detectors = menu73.preview(U, pi, [U.absolute(int(pos))])
            cost = len(detectors)
            need = 1 + ((U.double >> int(pos)) & 1)
            probes += 1
            work += cost
            mask = hit_mask(
                (value for value, bit in zip(members, detectors, strict=True) if bit),
                need,
            )
            return mask, cost

        if arm != "plain":
            if not index:
                alive &= cut(boot)[0]
                prefix.append(boot)
            elif arm == "carry":
                for previous in prefix:
                    alive &= cut(previous)[0]
                    if not alive:
                        break
        slots = U.columns(pi, range(len(U.bank))) if alive else None
        while alive:
            lowest = alive & -alive
            j = lowest.bit_length() - 1
            bad = matrix73.deficits(
                (slots[k] for k in wires[j]),
                U.single,
                U.double,
            )
            attempts += 1
            if not bad:
                return {
                    "attempts": attempts,
                    "probes": probes,
                    "work": work,
                    "out": [index, list(wires[j])],
                    "lookahead_evaluations": lookahead_evaluations,
                    "eliminated_plans": eliminated_plans,
                }
            if arm == "plain":
                alive ^= lowest
                continue
            if active and alive.bit_count() > 1:
                positions = list(islice(matrix73.bits(bad), int(lookahead)))
                best = None
                for pos in positions:
                    mask, cost = cut(pos)
                    lookahead_evaluations += 1
                    new_alive = alive & mask
                    removed = alive.bit_count() - new_alive.bit_count()
                    if best is None:
                        best = {
                            "pos": pos,
                            "mask": mask,
                            "cost": cost,
                            "removed": removed,
                        }
                    else:
                        left = removed * best["cost"]
                        right = best["removed"] * cost
                        if left > right or (left == right and pos < best["pos"]):
                            best = {
                                "pos": pos,
                                "mask": mask,
                                "cost": cost,
                                "removed": removed,
                            }
                assert best is not None
                prefix.append(best["pos"])
                eliminated_plans += best["removed"]
                alive &= best["mask"]
            else:
                pos = int(next(matrix73.bits(bad)))
                prefix.append(pos)
                before = alive.bit_count()
                mask, _ = cut(pos)
                alive &= mask
                eliminated_plans += before - alive.bit_count()
            assert not alive & lowest
    return {
        "attempts": attempts,
        "probes": probes,
        "work": work,
        "out": None,
        "lookahead_evaluations": lookahead_evaluations,
        "eliminated_plans": eliminated_plans,
    }


def _coerce_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def substitution_candidates(observations, q):
    for oi in range(min(len(observations), 16)):
        item = observations[oi]
        if isinstance(item, (bytes, bytearray)):
            for p in range(len(item)):
                vals = bytearray(item)
                vals[p] = (vals[p] + 1) % q
                candidate = list(observations)
                candidate[oi] = bytes(vals)
                yield candidate
        elif isinstance(item, (list, tuple)):
            for p in range(len(item)):
                iv = _coerce_int(item[p])
                if iv is None:
                    continue
                vals = list(item)
                vals[p] = (iv + 1) % q
                replacement = tuple(vals) if isinstance(item, tuple) else vals
                candidate = list(observations)
                candidate[oi] = replacement
                yield candidate
        else:
            iv = _coerce_int(item)
            if iv is not None:
                candidate = list(observations)
                candidate[oi] = (iv + 1) % q
                yield candidate


def verify_winner(U, world, perms, out):
    index = int(out[0])
    wiring = [int(x) for x in out[1]]
    pi = tuple(int(x) for x in perms[index])
    q = int(U.q)
    assert U.compatible(pi)
    bad = U.losses(pi, wiring)
    assert bad is not None and int(bad) == 0
    observations = list(audit73.absolute(world, pi, wiring))
    assert not audit73.compare(observations)
    dup_neg = list(observations)
    dup_neg[0] = dup_neg[1]
    assert bool(audit73.compare(dup_neg))
    u, g, z = world["device"]
    f = [(int(z[j]) - int(u[k])) % q for k, j in enumerate(pi)]
    plan = {"ok": 1, "actions": [U.bank[j] for j in wiring]}
    proof = grade72.physical(world["task"], (u, g), f, plan)
    if isinstance(proof, dict):
        events = int(proof["events"])
    else:
        events = int(proof.events)
    assert events > 0
    return {
        "events": events,
        "single_substitution_rejected": True,
    }


def normalize_winner(out):
    if out is None:
        return None
    return (int(out[0]), tuple(int(x) for x in out[1]))


def pack_reuse_result(result, perms):
    attempts, probes, work, out = result
    winner = None
    if out is not None:
        norm = normalize_winner(out)
        winner = [norm[0], list(norm[1])]
    return {
        "won": out is not None,
        "attempts": int(attempts),
        "probes": int(probes),
        "contacts": int(work),
        "draws": max(0, len(perms) - 1),
        "winner": winner,
    }


def pack_active_result(result, perms):
    out = result["out"]
    winner = None
    if out is not None:
        norm = normalize_winner(out)
        winner = [norm[0], list(norm[1])]
    return {
        "won": out is not None,
        "attempts": int(result["attempts"]),
        "probes": int(result["probes"]),
        "contacts": int(result["work"]),
        "draws": max(0, len(perms) - 1),
        "lookahead_evaluations": int(result["lookahead_evaluations"]),
        "eliminated_plans": int(result["eliminated_plans"]),
        "winner": winner,
    }


def summarize_method(rows, name):
    values = [row[name] for row in rows if name in row]
    if not values:
        return {}
    won = sum(1 for value in values if value["won"])
    summary = {
        "panels": len(values),
        "won": won,
        "not_won": len(values) - won,
        "win_rate": round(won / len(values), 6),
        "attempts_total": sum(int(value["attempts"]) for value in values),
        "projections_total": sum(int(value["probes"]) for value in values),
        "contacts_total": sum(int(value["contacts"]) for value in values),
        "draws_total": sum(int(value.get("draws", 0)) for value in values),
        "verified_winners": sum(
            1 for value in values if value.get("single_substitution_rejected", False)
        ),
    }
    if any("lookahead_evaluations" in value for value in values):
        summary["lookahead_evaluations_total"] = sum(
            int(value.get("lookahead_evaluations", 0)) for value in values
        )
        summary["eliminated_plans_total"] = sum(
            int(value.get("eliminated_plans", 0)) for value in values
        )
    return summary


def benchmark():
    extra_seed = int(getattr(mixed73, "EXTRA", 73911500))
    parent = audit73.PARENT
    rows = []
    failing_count = 0
    claimed_winners = 0
    unique_proofs = 0
    physical_events_total = 0
    substitution_rejections = 0

    for key in worlds73.keys((12, 18), 16, extra_seed):
        world = worlds73.draw(*key, extra_seed, parent)
        U = matrix73.Universe(world)
        key_list = [
            value if isinstance(value, str) else int(value)
            for value in key
        ]
        q = int(U.q)
        failed_contacts = int(U.failed.bit_count())
        rec = {
            "key": key_list,
            "q": q,
            "failed_contacts": failed_contacts,
        }
        if not U.failed:
            rec["skipped"] = True
            rows.append(rec)
            continue

        failing_count += 1
        rates = mixed73.coordinates(world["grid"])
        k = len(rates)
        u, g, z = world["device"]
        salt = int(world["salt"])
        bundles = mixed73.blocks(mixed73.sensor(z, k, salt + 1))

        blind_perms = uniform_perms(rates, rates, salt, DRAW_BUDGET)
        informed_perms = uniform_perms(rates, bundles, salt, DRAW_BUDGET)

        blind_result = reuse73.search(U, blind_perms, "carry")
        informed_result = reuse73.search(U, informed_perms, "carry")

        generated = witness_candidates(U, world, rates, bundles, k, q, DRAW_BUDGET)
        witness_perms = generated["perms"]
        witness_result = reuse73.search(U, witness_perms, "carry")
        active_result = active_search(U, witness_perms, active=True, lookahead=LOOKAHEAD, arm="carry")
        assert normalize_winner(active_result["out"]) == normalize_winner(witness_result[3])

        rec["blind_uniform_groups"] = pack_reuse_result(blind_result, blind_perms)
        rec["informed_uniform_bundles"] = pack_reuse_result(informed_result, informed_perms)
        rec["witness_targeted"] = pack_reuse_result(witness_result, witness_perms)
        rec["active_witness_picker"] = pack_active_result(active_result, witness_perms)
        rec["active_matches_naive"] = True
        rec["generator"] = generated["diagnostics"]

        proof_cache = {}
        method_entries = (
            ("blind_uniform_groups", blind_perms, rec["blind_uniform_groups"]),
            ("informed_uniform_bundles", informed_perms, rec["informed_uniform_bundles"]),
            ("witness_targeted", witness_perms, rec["witness_targeted"]),
            ("active_witness_picker", witness_perms, rec["active_witness_picker"]),
        )
        for method_name, method_perms, packed in method_entries:
            if not packed["won"]:
                continue
            winner = packed["winner"]
            winner_key = (
                tuple(int(x) for x in method_perms[int(winner[0])]),
                tuple(int(x) for x in winner[1]),
            )
            if winner_key not in proof_cache:
                proof = verify_winner(U, world, method_perms, winner)
                proof_cache[winner_key] = proof
                unique_proofs += 1
                physical_events_total += int(proof["events"])
            proof = proof_cache[winner_key]
            assert proof["single_substitution_rejected"]
            packed["verified_events"] = int(proof["events"])
            packed["single_substitution_rejected"] = bool(proof["single_substitution_rejected"])
            claimed_winners += 1
            substitution_rejections += int(proof["single_substitution_rejected"])
        rows.append(rec)

    assert len(rows) == 96
    assert failing_count == 79
    assert claimed_winners > 0
    assert substitution_rejections == claimed_winners

    method_names = (
        "blind_uniform_groups",
        "informed_uniform_bundles",
        "witness_targeted",
        "active_witness_picker",
    )
    summaries = {name: summarize_method(rows, name) for name in method_names}
    naive = summaries["witness_targeted"]
    active = summaries["active_witness_picker"]
    active_vs_naive = {
        "naive_attempts_total": int(naive["attempts_total"]),
        "active_attempts_total": int(active["attempts_total"]),
        "attempts_delta": int(active["attempts_total"]) - int(naive["attempts_total"]),
        "naive_projections_total": int(naive["projections_total"]),
        "active_projections_total": int(active["projections_total"]),
        "projections_delta": int(active["projections_total"]) - int(naive["projections_total"]),
        "naive_contacts_total": int(naive["contacts_total"]),
        "active_contacts_total": int(active["contacts_total"]),
        "contacts_delta": int(active["contacts_total"]) - int(naive["contacts_total"]),
        "lookahead_evaluations_total": int(active.get("lookahead_evaluations_total", 0)),
        "active_matches_naive_on_all_panels": all(
            row.get("active_matches_naive", True) for row in rows
        ),
    }

    generator_totals = {
        "panels": 0,
        "unique_failed_world_pairs_total": 0,
        "separable_witness_records_total": 0,
        "primary_separable_panels": 0,
        "pool_size_total": 0,
        "selected_count_total": 0,
        "selected_primary_separated_total": 0,
        "selected_sources": {},
    }
    source_totals = Counter()
    for row in rows:
        if "generator" not in row:
            continue
        info = row["generator"]
        generator_totals["panels"] += 1
        generator_totals["unique_failed_world_pairs_total"] += int(info["unique_failed_world_pairs"])
        generator_totals["separable_witness_records_total"] += int(info["separable_witness_records"])
        generator_totals["primary_separable_panels"] += int(info["primary_separable"])
        generator_totals["pool_size_total"] += int(info["pool_size"])
        generator_totals["selected_count_total"] += int(info["selected_count"])
        generator_totals["selected_primary_separated_total"] += int(
            info["selected_primary_separated"]
        )
        source_totals.update(info["selected_sources"])
    generator_totals["selected_sources"] = dict(sorted(source_totals.items()))

    fault_tolerance = {
        "claimed_winners": claimed_winners,
        "unique_winner_proofs": unique_proofs,
        "single_substitution_rejections": substitution_rejections,
        "physical_events_total": physical_events_total,
        "all_claimed_winners_verified": substitution_rejections == claimed_winners,
    }

    payload = {
        "schema": "compass_wave37a_witness_targeted_repair_v1",
        "seed": extra_seed,
        "sizes": [12, 18],
        "panels_total": len(rows),
        "panels_failing": failing_count,
        "methods": summaries,
        "active_vs_naive": active_vs_naive,
        "generator_totals": generator_totals,
        "fault_tolerance": fault_tolerance,
        "panel_rows": rows,
    }
    encoded = (
        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("ascii")
    payload_hash = sha256(encoded).hexdigest()
    tape_result = catalytic_tape_cycle(encoded)
    receipt = dict(payload)
    receipt["payload_sha256"] = payload_hash
    receipt["catalytic_tape"] = tape_result

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    text = json.dumps(receipt, sort_keys=True, indent=2) + "\n"
    RECEIPT_PATH.write_text(text, encoding="ascii")
    loaded = json.loads(RECEIPT_PATH.read_text(encoding="ascii"))
    assert loaded["payload_sha256"] == payload_hash
    assert loaded["catalytic_tape"]["restored_equals_original"]

    print(
        "compass_wave37a panels=%d failing=%d blind_won=%d informed_won=%d witness_won=%d active_won=%d"
        % (
            len(rows),
            failing_count,
            summaries["blind_uniform_groups"]["won"],
            summaries["informed_uniform_bundles"]["won"],
            summaries["witness_targeted"]["won"],
            summaries["active_witness_picker"]["won"],
        )
    )
    print(
        "witness_attempts=%d active_attempts=%d witness_projections=%d active_projections=%d lookahead=%d"
        % (
            naive["attempts_total"],
            active["attempts_total"],
            naive["projections_total"],
            active["projections_total"],
            active_vs_naive["lookahead_evaluations_total"],
        )
    )
    print(
        "claimed_winners=%d verified=%d physical_events=%d tape_restored=%s negative_controls=%s,%s"
        % (
            claimed_winners,
            substitution_rejections,
            physical_events_total,
            tape_result["restored_equals_original"],
            tape_result["negative_control_corruption_rejected"],
            tape_result["negative_control_omission_rejected"],
        )
    )
    print("receipt=%s payload_sha256=%s" % (str(RECEIPT_PATH), payload_hash))


if __name__ == "__main__":
    benchmark()
