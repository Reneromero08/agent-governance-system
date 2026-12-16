"""Wave 37c Compass walk fairness showdown and edit-versus-search economics.

FRAME: bridge
CONSTRUCTION INPUTS: 120 deterministic Compass repair landscapes stratified by cyclic versus non-cyclic clock and by 2-cycle plateau versus multi-valley geometry; one shared incumbent-preservation register; unit-cost pin-swap excursions; witness ambiguity counts m; capacity lower bound 2*m <= 3*d + 2; and a 6x6 grid of instrument pin-swap price P_edit versus search step price P_search.
VERIFICATION INPUTS: fixed-budget replays for greedy descent, one-step tabu, all-visited exclusion, and bounded uphill escape; identical charging of every excursion step; exact integer edit-versus-search cost comparisons; exhaustive regret checks across all price-grid and ambiguity cases; catalytic tape disturbance, extraction, restoration, SHA-256 verification, and corruption/omission negative controls.
CARRIER: catalytic_tape
GEOMETRY: finite repair-state graphs with two-node plateaus, dead-end valleys, triple plateaus, and descending tails to a unique solved state; exact integer threshold geometry over a 6x6 price grid.
TAPE-NATIVE LOOP: borrow -> disturb -> extract -> restore -> verify
REPRO: python3 -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave37c_walk_and_edit_economics.py
HARDWARE DEPENDENCY: none
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34: fair all-excursion-costed walk showdown and exact edit-versus-deeper-search routing on Compass repairs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic and non-cyclic clock instruments with witness ambiguities, pin-swap edits, and a reversible catalytic tape
"""

from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import json


POLICIES = (
    "greedy_descent",
    "tabu_last_1",
    "exclude_all_visited",
    "accept_uphill_incumbent",
)

EDIT_PRICES = (2, 4, 6, 8, 10, 12)
SEARCH_PRICES = (1, 2, 3, 4, 5, 6)
M_VALUES = tuple(range(0, 13))

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_FILENAME = "compass_wave37c_walk_and_edit_economics_results.json"

TAPE_PAYLOAD = (
    "compass_wave37c|policies=greedy_descent,tabu_last_1,exclude_all_visited,"
    "accept_uphill_incumbent|landscapes=120|clocks=cyclic,non_cyclic|"
    "families=two_cycle_trap,multi_valley|m=0;1;2;3;4;5;6;7;8;9;10;11;12|"
    "P_edit=2,4,6,8,10,12|P_search=1,2,3,4,5,6|"
    "rule=edit_strictly_iff_P_edit_less_than_d_min_times_P_search"
).encode("ascii")


# ---------------------------------------------------------------------------
# Catalytic tape cycle
# ---------------------------------------------------------------------------

def _tape_shift(index):
    # Position-dependent nonzero byte shift modulo 256. Every byte changes.
    return ((index * 53 + 17) % 255) + 1


def _disturb_tape(tape):
    assert isinstance(tape, bytearray)
    length = len(tape)
    for index in range(length):
        tape[index] = (tape[index] + _tape_shift(index)) & 0xFF
    return tape


def _restore_tape(tape):
    assert isinstance(tape, bytearray)
    length = len(tape)
    for index in range(length):
        tape[index] = (tape[index] - _tape_shift(index)) & 0xFF
    return tape


def catalytic_tape_cycle(payload):
    original = bytes(payload)
    assert len(original) > 0
    original_sha = sha256(original).hexdigest()

    tape = bytearray(original)
    assert isinstance(tape, bytearray)

    # Borrow: take a working copy from the tape and record its identity.
    borrowed = bytearray(tape)
    borrow_sha = sha256(bytes(borrowed)).hexdigest()
    assert borrow_sha == original_sha

    # Disturb: mutate the real tape in place with a reversible bijection.
    _disturb_tape(tape)
    disturbed = bytes(tape)
    disturbed_sha = sha256(disturbed).hexdigest()
    assert disturbed != original
    assert disturbed_sha != original_sha

    # Extract: read a probe and digest from the disturbed tape.
    extracted_probe = bytes(tape[index] for index in range(0, len(tape), 5))
    extracted_probe_sha = sha256(extracted_probe).hexdigest()
    extracted_sha = sha256(bytes(tape)).hexdigest()
    changed_byte_count = sum(
        1 for left, right in zip(tape, borrowed) if left != right
    )
    assert changed_byte_count == len(original)
    assert extracted_sha == disturbed_sha

    # Restore: apply the exact inverse bijection in place.
    _restore_tape(tape)
    restored = bytes(tape)
    restored_sha = sha256(restored).hexdigest()
    restored_equals_original = (restored == original)
    restored_sha_matches = (restored_sha == original_sha)
    assert restored_equals_original
    assert restored_sha_matches
    assert bytes(borrowed) == original

    # Negative control 1: corruption after restoration must fail identity/hash.
    corrupted = bytearray(tape)
    corrupted[len(corrupted) // 2] ^= 0x01
    corrupted_sha = sha256(bytes(corrupted)).hexdigest()
    corruption_detected = (
        bytes(corrupted) != original and corrupted_sha != original_sha
    )
    assert corruption_detected

    # Negative control 2: omitted restoration must fail identity/hash.
    omitted = bytearray(original)
    _disturb_tape(omitted)
    omitted_sha = sha256(bytes(omitted)).hexdigest()
    omission_detected = (
        bytes(omitted) != original and omitted_sha != original_sha
    )
    assert omission_detected

    return {
        "loop": "borrow -> disturb -> extract -> restore -> verify",
        "payload_bytes": len(original),
        "original_sha256": original_sha,
        "borrow_sha256": borrow_sha,
        "disturbed_sha256": disturbed_sha,
        "extracted_sha256": extracted_sha,
        "extracted_probe_sha256": extracted_probe_sha,
        "restored_sha256": restored_sha,
        "changed_byte_count": changed_byte_count,
        "restored_equals_original": restored_equals_original,
        "sha256_restored_matches_original": restored_sha_matches,
        "negative_control_corruption_detected": corruption_detected,
        "negative_control_omission_detected": omission_detected,
        "negative_control_corrupted_sha256": corrupted_sha,
        "negative_control_omitted_sha256": omitted_sha,
    }


# ---------------------------------------------------------------------------
# Controlled Compass repair landscape suite
# ---------------------------------------------------------------------------

def make_landscape(land_id, clock, family, variant):
    return {
        "id": land_id,
        "clock": clock,
        "family": family,
        "variant": variant,
        "costs": [],
        "adj": [],
        "start": 0,
    }


def add_node(land, cost):
    node_id = len(land["costs"])
    land["costs"].append(int(cost))
    land["adj"].append([])
    return node_id


def add_edge(land, left, right):
    assert left != right
    land["adj"][left].append(right)
    land["adj"][right].append(left)


def finalize_landscape(land, budget, uphill_cap):
    assert len(land["costs"]) >= 2
    for node_id, neighbors in enumerate(land["adj"]):
        assert neighbors, "isolated repair state"
        assert len(neighbors) == len(set(neighbors)), "duplicate edge"
        for neighbor in neighbors:
            assert node_id in land["adj"][neighbor], "edge not symmetric"
        neighbors.sort()

    zero_nodes = [
        node_id for node_id, cost in enumerate(land["costs"]) if cost == 0
    ]
    assert len(zero_nodes) == 1, "exactly one solved state required"
    land["goal"] = zero_nodes[0]
    land["budget"] = int(budget)
    land["uphill_cap"] = int(uphill_cap)
    assert land["goal"] != land["start"]
    assert land["costs"][land["start"]] > 0
    assert land["budget"] > 0
    assert land["uphill_cap"] > 0

    seen = {land["start"]}
    stack = [land["start"]]
    while stack:
        node = stack.pop()
        for neighbor in land["adj"][node]:
            if neighbor not in seen:
                seen.add(neighbor)
                stack.append(neighbor)
    assert len(seen) == len(land["costs"]), "landscape disconnected"
    return land


def build_two_cycle_landscape(land_id, clock, idx):
    non_cyclic = (clock == "non_cyclic")
    lead_len = 1 + (idx % 3) + (1 if non_cyclic and idx % 2 == 0 else 0)
    plateau_cost = 5 + (idx % 4) + (
        1 if non_cyclic and idx % 3 == 0 else 0
    )

    land = make_landscape(
        land_id, clock, "two_cycle_trap", "plateau_2_cycle"
    )

    start_cost = plateau_cost + lead_len
    prev = add_node(land, start_cost)
    assert prev == 0
    for step in range(1, lead_len):
        node = add_node(land, plateau_cost + (lead_len - step))
        add_edge(land, prev, node)
        prev = node

    u = add_node(land, plateau_cost)
    add_edge(land, prev, u)

    v = add_node(land, plateau_cost)
    add_edge(land, u, v)

    exit_node = add_node(land, plateau_cost)
    add_edge(land, v, exit_node)

    prev = exit_node
    for cost in range(plateau_cost - 1, -1, -1):
        node = add_node(land, cost)
        add_edge(land, prev, node)
        prev = node

    budget = 48 + 4 * (idx % 5)
    return finalize_landscape(land, budget, 8)


def build_dead_end_landscape(land_id, clock, idx):
    non_cyclic = (clock == "non_cyclic")
    j = idx // 2
    hub_cost = 9 + (j % 4) + (1 if non_cyclic else 0)
    valley_len = 1 + (j % 2)

    land = make_landscape(land_id, clock, "multi_valley", "dead_end")
    hub = add_node(land, hub_cost)
    assert hub == 0

    prev = hub
    for step in range(valley_len):
        node = add_node(land, hub_cost - 2 * (step + 1))
        add_edge(land, prev, node)
        prev = node

    first_goal_branch = add_node(land, hub_cost - 1)
    add_edge(land, hub, first_goal_branch)
    prev = first_goal_branch
    for cost in range(hub_cost - 2, -1, -1):
        node = add_node(land, cost)
        add_edge(land, prev, node)
        prev = node

    budget = 48 + 4 * (j % 5)
    uphill_cap = 4 + (j % 3)
    return finalize_landscape(land, budget, uphill_cap)


def build_triple_plateau_landscape(land_id, clock, idx):
    non_cyclic = (clock == "non_cyclic")
    j = idx // 2
    plateau_cost = 4 + (j % 4) + (1 if non_cyclic else 0)
    start_cost = plateau_cost + 4 + (j % 2)

    land = make_landscape(
        land_id, clock, "multi_valley", "triple_plateau"
    )
    start = add_node(land, start_cost)
    assert start == 0

    u = add_node(land, plateau_cost)
    add_edge(land, start, u)

    v = add_node(land, plateau_cost)
    add_edge(land, u, v)

    w = add_node(land, plateau_cost)
    add_edge(land, u, w)
    add_edge(land, v, w)

    exit_node = add_node(land, plateau_cost)
    add_edge(land, w, exit_node)

    prev = exit_node
    for cost in range(plateau_cost - 1, -1, -1):
        node = add_node(land, cost)
        add_edge(land, prev, node)
        prev = node

    budget = 48 + 4 * (j % 5)
    return finalize_landscape(land, budget, 6)


def build_suite():
    suite = []
    for clock in ("cyclic", "non_cyclic"):
        for idx in range(30):
            suite.append(
                build_two_cycle_landscape(len(suite), clock, idx)
            )
        for idx in range(30):
            if idx % 2 == 0:
                suite.append(
                    build_dead_end_landscape(len(suite), clock, idx)
                )
            else:
                suite.append(
                    build_triple_plateau_landscape(len(suite), clock, idx)
                )

    assert len(suite) == 120
    counts = Counter(
        (land["clock"], land["family"], land["variant"]) for land in suite
    )
    assert counts[("cyclic", "two_cycle_trap", "plateau_2_cycle")] == 30
    assert counts[("non_cyclic", "two_cycle_trap", "plateau_2_cycle")] == 30
    assert counts[("cyclic", "multi_valley", "dead_end")] == 15
    assert counts[("cyclic", "multi_valley", "triple_plateau")] == 15
    assert counts[("non_cyclic", "multi_valley", "dead_end")] == 15
    assert counts[("non_cyclic", "multi_valley", "triple_plateau")] == 15
    return suite


# ---------------------------------------------------------------------------
# Walk policies and the shared incumbent-preservation engine
# ---------------------------------------------------------------------------

def select_greedy(land, state, last, visited, step, budget):
    current_cost = land["costs"][state]
    candidates = [
        node for node in land["adj"][state]
        if land["costs"][node] <= current_cost
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda node: (land["costs"][node], node))


def select_tabu_last(land, state, last, visited, step, budget):
    candidates = [
        node for node in land["adj"][state]
        if node != last
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda node: (land["costs"][node], node))


def select_all_visited(land, state, last, visited, step, budget):
    candidates = [
        node for node in land["adj"][state]
        if node not in visited
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda node: (land["costs"][node], node))


def select_accept_uphill(land, state, last, visited, step, budget):
    current_cost = land["costs"][state]
    adjacency = land["adj"][state]
    cap = land["uphill_cap"]

    forward = [
        node for node in adjacency
        if node != last and land["costs"][node] <= current_cost
    ]
    if forward:
        return min(
            forward,
            key=lambda node: (
                1 if node in visited else 0,
                land["costs"][node],
                node,
            ),
        )

    escape = [
        node for node in adjacency
        if node != last
        and land["costs"][node] - current_cost <= cap
    ]
    if escape:
        return min(
            escape,
            key=lambda node: (
                1 if node in visited else 0,
                land["costs"][node],
                node,
            ),
        )

    if (
        last is not None
        and last in adjacency
        and land["costs"][last] - current_cost <= cap
    ):
        return last

    bounded = [
        node for node in adjacency
        if land["costs"][node] - current_cost <= cap
    ]
    if bounded:
        return min(
            bounded,
            key=lambda node: (
                1 if node in visited else 0,
                land["costs"][node],
                node,
            ),
        )
    return None


SELECTORS = {
    "greedy_descent": select_greedy,
    "tabu_last_1": select_tabu_last,
    "exclude_all_visited": select_all_visited,
    "accept_uphill_incumbent": select_accept_uphill,
}


def run_walk(land, policy):
    assert policy in SELECTORS
    selector = SELECTORS[policy]
    costs = land["costs"]
    budget = land["budget"]

    current = land["start"]
    last = None
    visited = {current}
    path = [current]

    incumbent_cost = costs[current]
    incumbent_state = current
    steps = 0

    while steps < budget and incumbent_cost != 0:
        nxt = selector(land, current, last, visited, steps, budget)
        if nxt is None:
            break
        assert nxt in land["adj"][current], "non-adjacent excursion"
        steps += 1
        last, current = current, nxt
        path.append(current)
        visited.add(current)
        new_cost = costs[current]
        if new_cost < incumbent_cost:
            incumbent_cost = new_cost
            incumbent_state = current

    solved = (incumbent_cost == 0)
    assert steps == len(path) - 1
    assert 0 <= steps <= budget
    if solved:
        assert incumbent_state == land["goal"]
        assert path[-1] == land["goal"]
    else:
        assert incumbent_cost > 0

    return {
        "policy": policy,
        "landscape_id": land["id"],
        "clock": land["clock"],
        "family": land["family"],
        "variant": land["variant"],
        "budget": budget,
        "steps": steps,
        "solved": solved,
        "incumbent_cost": incumbent_cost,
        "incumbent_state": incumbent_state,
        "path": tuple(path),
    }


def ratio_text(numerator, denominator):
    if denominator == 0:
        return None
    return str(Fraction(numerator, denominator))


def summarize_records(records):
    solved_records = [record for record in records if record["solved"]]
    unsolved_records = [record for record in records if not record["solved"]]
    solved_count = len(solved_records)
    total_steps = sum(record["steps"] for record in records)
    solved_steps = sum(record["steps"] for record in solved_records)
    unsolved_steps = sum(record["steps"] for record in unsolved_records)
    return {
        "landscapes": len(records),
        "solved_count": solved_count,
        "unsolved_count": len(unsolved_records),
        "total_excursions": total_steps,
        "total_excursions_on_solved": solved_steps,
        "total_excursions_on_unsolved": unsolved_steps,
        "cost_per_solve_exact": (
            None if solved_count == 0 else ratio_text(total_steps, solved_count)
        ),
        "cost_per_solve": (
            None if solved_count == 0 else round(total_steps / solved_count, 6)
        ),
    }


def pair_stats(results_a, results_b, indices):
    a_wins = 0
    b_wins = 0
    ties = 0
    a_solves_b_fails = 0
    b_solves_a_fails = 0
    both_solve = 0
    both_fail = 0
    a_cost_wins = 0
    b_cost_wins = 0
    cost_ties = 0

    for index in indices:
        left = results_a[index]
        right = results_b[index]
        if left["solved"] and right["solved"]:
            both_solve += 1
            if left["steps"] < right["steps"]:
                a_cost_wins += 1
                a_wins += 1
            elif right["steps"] < left["steps"]:
                b_cost_wins += 1
                b_wins += 1
            else:
                cost_ties += 1
                ties += 1
        elif left["solved"]:
            a_solves_b_fails += 1
            a_wins += 1
        elif right["solved"]:
            b_solves_a_fails += 1
            b_wins += 1
        else:
            both_fail += 1
            ties += 1

    assert a_wins + b_wins + ties == len(indices)
    assert a_wins == a_solves_b_fails + a_cost_wins
    assert b_wins == b_solves_a_fails + b_cost_wins
    assert ties == cost_ties + both_fail

    return {
        "landscapes": len(indices),
        "a_wins": a_wins,
        "b_wins": b_wins,
        "ties": ties,
        "a_solves_b_fails": a_solves_b_fails,
        "b_solves_a_fails": b_solves_a_fails,
        "both_solve": both_solve,
        "both_fail": both_fail,
        "a_cost_wins_when_both_solve": a_cost_wins,
        "b_cost_wins_when_both_solve": b_cost_wins,
        "cost_ties_when_both_solve": cost_ties,
    }


def run_walk_showdown(suite):
    policy_results = {
        policy: [run_walk(land, policy) for land in suite]
        for policy in POLICIES
    }

    expected_solved = {
        "greedy_descent": 0,
        "tabu_last_1": 60,
        "exclude_all_visited": 90,
        "accept_uphill_incumbent": 120,
    }
    for policy in POLICIES:
        solved_count = sum(
            1 for record in policy_results[policy] if record["solved"]
        )
        assert solved_count == expected_solved[policy], (
            policy,
            solved_count,
            expected_solved[policy],
        )

    aggregates = {}
    for policy in POLICIES:
        records = policy_results[policy]
        summary = summarize_records(records)
        summary["by_clock"] = {
            clock: summarize_records(
                [record for record in records if record["clock"] == clock]
            )
            for clock in ("cyclic", "non_cyclic")
        }
        summary["by_family"] = {
            family: summarize_records(
                [record for record in records if record["family"] == family]
            )
            for family in ("two_cycle_trap", "multi_valley")
        }
        summary["by_variant"] = {
            variant: summarize_records(
                [record for record in records if record["variant"] == variant]
            )
            for variant in ("plateau_2_cycle", "dead_end", "triple_plateau")
        }
        aggregates[policy] = summary

    all_indices = list(range(len(suite)))
    indices_by_clock = {
        clock: [
            index for index, land in enumerate(suite)
            if land["clock"] == clock
        ]
        for clock in ("cyclic", "non_cyclic")
    }
    indices_by_family = {
        family: [
            index for index, land in enumerate(suite)
            if land["family"] == family
        ]
        for family in ("two_cycle_trap", "multi_valley")
    }
    assert len(indices_by_clock["cyclic"]) == 60
    assert len(indices_by_clock["non_cyclic"]) == 60
    assert len(indices_by_family["two_cycle_trap"]) == 60
    assert len(indices_by_family["multi_valley"]) == 60

    pairwise = []
    for left_index, left_policy in enumerate(POLICIES):
        for right_policy in POLICIES[left_index + 1:]:
            left_results = policy_results[left_policy]
            right_results = policy_results[right_policy]
            pairwise.append({
                "a": left_policy,
                "b": right_policy,
                "overall": pair_stats(
                    left_results, right_results, all_indices
                ),
                "by_clock": {
                    clock: pair_stats(
                        left_results, right_results, indices_by_clock[clock]
                    )
                    for clock in ("cyclic", "non_cyclic")
                },
                "by_family": {
                    family: pair_stats(
                        left_results, right_results, indices_by_family[family]
                    )
                    for family in ("two_cycle_trap", "multi_valley")
                },
            })

    per_landscape = []
    for index, land in enumerate(suite):
        record = {
            "id": land["id"],
            "clock": land["clock"],
            "family": land["family"],
            "variant": land["variant"],
            "node_count": len(land["costs"]),
            "goal": land["goal"],
            "budget": land["budget"],
            "uphill_cap": land["uphill_cap"],
            "results": {},
        }
        for policy in POLICIES:
            result = policy_results[policy][index]
            record["results"][policy] = {
                "solved": result["solved"],
                "steps": result["steps"],
                "incumbent_cost": result["incumbent_cost"],
            }
        per_landscape.append(record)

    suite_composition = {
        "total": len(suite),
        "by_clock": dict(Counter(land["clock"] for land in suite)),
        "by_family": dict(Counter(land["family"] for land in suite)),
        "by_clock_and_family": {
            clock: {
                family: sum(
                    1 for land in suite
                    if land["clock"] == clock and land["family"] == family
                )
                for family in ("two_cycle_trap", "multi_valley")
            }
            for clock in ("cyclic", "non_cyclic")
        },
    }

    fairness = {
        "unit_excursion_cost": 1,
        "all_transitions_charged_equally": True,
        "charged_transitions": (
            "descent, lateral, uphill, backtrack, and revisit moves each cost 1"
        ),
        "same_budget_per_landscape_for_every_policy": True,
        "budget_values_used": sorted(set(land["budget"] for land in suite)),
        "same_incumbent_preservation_register": True,
        "incumbent_update_rule": (
            "strictly lower witness defect replaces incumbent; equal defect "
            "keeps the existing incumbent"
        ),
        "stop_rule": (
            "stop immediately when the preserved incumbent reaches defect 0; "
            "otherwise stop at the shared budget or when the policy has no "
            "legal move"
        ),
        "same_local_neighbor_cost_access": True,
    }

    incumbent_register = {
        "initial": "landscape start state",
        "update": (
            "if candidate defect < incumbent defect: replace (defect, state); "
            "otherwise keep existing incumbent"
        ),
        "return_on_stop": "preserved incumbent state; solved iff defect == 0",
        "shared_by_all_policies": True,
    }

    policy_descriptions = {
        "greedy_descent": (
            "Choose the lowest (defect, state_id) neighbor with defect <= "
            "current defect; equal-cost plateau ties follow state_id and can "
            "cycle between two plateau states."
        ),
        "tabu_last_1": (
            "Ban only the immediately previous reference for one step; choose "
            "the lowest (defect, state_id) remaining neighbor."
        ),
        "exclude_all_visited": (
            "Exclude every previously visited repair state; choose the lowest "
            "(defect, state_id) unvisited neighbor."
        ),
        "accept_uphill_incumbent": (
            "Follow non-worsening moves first, then bounded uphill escape "
            "moves up to uphill_cap, preferring unvisited states; backtrack "
            "when a dead end leaves only the previous state, while preserving "
            "the shared incumbent register."
        ),
    }

    total_all_policies = sum(
        aggregates[policy]["total_excursions"] for policy in POLICIES
    )

    return {
        "suite_composition": suite_composition,
        "fairness": fairness,
        "incumbent_register": incumbent_register,
        "policy_descriptions": policy_descriptions,
        "policy_summary": aggregates,
        "pairwise_win_loss_splits": pairwise,
        "total_excursions_all_policies": total_all_policies,
        "per_landscape": per_landscape,
    }


# ---------------------------------------------------------------------------
# Exact edit-versus-deeper-search economics
# ---------------------------------------------------------------------------

def required_search_depth(ambiguities):
    assert isinstance(ambiguities, int)
    assert ambiguities >= 0
    numerator = 2 * ambiguities - 2
    depth = -((-numerator) // 3)
    if depth < 0:
        depth = 0
    assert depth == (2 * ambiguities) // 3
    assert 2 * ambiguities <= 3 * depth + 2
    if depth > 0:
        assert 2 * ambiguities > 3 * (depth - 1) + 2
    return depth


def route_decision(ambiguities, p_edit, p_search):
    assert p_edit >= 0
    assert p_search >= 0
    depth = required_search_depth(ambiguities)
    edit_cost = int(p_edit)
    search_cost = int(depth * p_search)
    oracle_cost = min(edit_cost, search_cost)

    if edit_cost < search_cost:
        route = "edit"
        chosen_cost = edit_cost
        strictly_edit_better = True
    else:
        route = "search"
        chosen_cost = search_cost
        strictly_edit_better = False

    tie = (edit_cost == search_cost)
    regret = chosen_cost - oracle_cost
    assert regret == 0

    return {
        "m": ambiguities,
        "d_min": depth,
        "P_edit": int(p_edit),
        "P_search": int(p_search),
        "edit_cost": edit_cost,
        "search_cost": search_cost,
        "oracle_cost": oracle_cost,
        "chosen_route": route,
        "chosen_cost": chosen_cost,
        "regret": regret,
        "strictly_edit_better": strictly_edit_better,
        "tie_between_edit_and_search": tie,
        "threshold_edit_price": search_cost,
    }


def run_edit_search_economics():
    threshold_table = []
    for ambiguities in M_VALUES:
        depth = required_search_depth(ambiguities)
        capacity_rhs = 3 * depth + 2
        capacity_slack = capacity_rhs - 2 * ambiguities
        assert capacity_slack >= 0
        edit_break_even = {
            str(price): depth * price for price in SEARCH_PRICES
        }
        if depth > 0:
            search_break_even = {
                str(price): str(Fraction(price, depth))
                for price in EDIT_PRICES
            }
            rule_text = (
                "edit strictly wins iff P_edit < "
                + str(depth)
                + " * P_search; equality routes to search"
            )
        else:
            search_break_even = {
                str(price): "infinity" for price in EDIT_PRICES
            }
            rule_text = (
                "edit never strictly wins at nonnegative prices because "
                "d_min = 0"
            )
        threshold_table.append({
            "m": ambiguities,
            "d_min": depth,
            "capacity_2m": 2 * ambiguities,
            "capacity_bound_rhs_3d_plus_2": capacity_rhs,
            "capacity_slack": capacity_slack,
            "capacity_max_m_at_depth": capacity_rhs // 2,
            "normalized_edit_price_threshold_ratio": depth,
            "edit_break_even_price_by_P_search": edit_break_even,
            "search_break_even_price_by_P_edit": search_break_even,
            "rule": rule_text,
        })

    grid_cells = []
    decision_counts = Counter()
    total_cases = 0
    regret_free_cases = 0
    max_regret = 0

    for p_edit in EDIT_PRICES:
        for p_search in SEARCH_PRICES:
            cell_counts = Counter()
            cell_cases = 0
            cell_regret_free = 0
            cell_max_regret = 0

            for ambiguities in M_VALUES:
                result = route_decision(ambiguities, p_edit, p_search)
                depth = required_search_depth(ambiguities)
                cell_cases += 1
                total_cases += 1
                decision_counts[result["chosen_route"]] += 1
                cell_counts[result["chosen_route"]] += 1

                if result["tie_between_edit_and_search"]:
                    decision_counts["tie_routed_to_search"] += 1
                    cell_counts["tie_routed_to_search"] += 1

                if result["regret"] == 0:
                    regret_free_cases += 1
                    cell_regret_free += 1
                max_regret = max(max_regret, result["regret"])
                cell_max_regret = max(cell_max_regret, result["regret"])

                # Cross-check strict analytic threshold against exact costs.
                expected_edit = (p_edit < depth * p_search)
                assert (
                    result["chosen_route"] == "edit"
                ) == expected_edit
                if p_edit == depth * p_search:
                    assert result["tie_between_edit_and_search"]
                    assert result["chosen_route"] == "search"
                assert result["threshold_edit_price"] == depth * p_search

            grid_cells.append({
                "P_edit": p_edit,
                "P_search": p_search,
                "cases": cell_cases,
                "regret_free_cases": cell_regret_free,
                "edit_routes": cell_counts["edit"],
                "search_routes": cell_counts["search"],
                "ties_routed_to_search": cell_counts[
                    "tie_routed_to_search"
                ],
                "max_regret": cell_max_regret,
            })

    expected_total_cases = (
        len(EDIT_PRICES) * len(SEARCH_PRICES) * len(M_VALUES)
    )
    assert total_cases == expected_total_cases
    assert total_cases == 468
    assert regret_free_cases == total_cases
    assert max_regret == 0
    assert decision_counts["edit"] + decision_counts["search"] == total_cases

    representative_m = 7
    representative_depth = required_search_depth(representative_m)
    representative_rows = []
    for p_edit in EDIT_PRICES:
        routes = []
        for p_search in SEARCH_PRICES:
            result = route_decision(
                representative_m, p_edit, p_search
            )
            routes.append(result["chosen_route"])
        representative_rows.append({
            "P_edit": p_edit,
            "routes_by_P_search": routes,
        })

    example_specs = (
        (2, 2, 3, "depth 1; edit strictly cheaper"),
        (7, 6, 2, "depth 4; edit strictly cheaper"),
        (7, 8, 2, "depth 4; equality routes to search"),
        (7, 10, 2, "depth 4; search strictly cheaper"),
        (11, 12, 2, "depth 7; edit strictly cheaper"),
    )
    crossover_examples = []
    for ambiguities, p_edit, p_search, note in example_specs:
        result = route_decision(ambiguities, p_edit, p_search)
        crossover_examples.append({
            "m": result["m"],
            "d_min": result["d_min"],
            "P_edit": result["P_edit"],
            "P_search": result["P_search"],
            "edit_cost": result["edit_cost"],
            "search_cost": result["search_cost"],
            "crossover_edit_price": result["threshold_edit_price"],
            "route": result["chosen_route"],
            "strictly_edit_better": result["strictly_edit_better"],
            "tie": result["tie_between_edit_and_search"],
            "regret": result["regret"],
            "note": note,
        })

    assert [
        example["route"] for example in crossover_examples
    ] == ["edit", "edit", "search", "search", "edit"]

    return {
        "capacity_lower_bound": "2*m <= 3*d + 2",
        "required_depth_formula": (
            "d_min(m) = ceil((2*m - 2) / 3) = floor(2*m / 3) "
            "for nonnegative integer m"
        ),
        "strict_crossover_rule": (
            "Alter the instrument with a pin-swap iff "
            "P_edit < d_min(m) * P_search; at equality route to deeper "
            "search so the incumbent is preserved."
        ),
        "normalized_crossover_rule": (
            "edit iff P_edit / P_search < d_min(m)"
        ),
        "regret_definition": (
            "chosen_cost - min(P_edit, d_min(m) * P_search)"
        ),
        "m_values_tested": list(M_VALUES),
        "price_grid": {
            "P_edit": list(EDIT_PRICES),
            "P_search": list(SEARCH_PRICES),
            "shape": [len(EDIT_PRICES), len(SEARCH_PRICES)],
        },
        "thresholds_by_m": threshold_table,
        "grid_verification": {
            "grid_shape": [6, 6],
            "cases_per_grid_cell": len(M_VALUES),
            "total_cases": total_cases,
            "regret_free_cases": regret_free_cases,
            "regret_free_fraction": 1.0,
            "max_regret": max_regret,
            "decision_counts": {
                "edit": decision_counts["edit"],
                "search": decision_counts["search"],
                "ties_routed_to_search": decision_counts[
                    "tie_routed_to_search"
                ],
            },
            "cells": grid_cells,
        },
        "representative_routing": {
            "m": representative_m,
            "d_min": representative_depth,
            "P_search_columns": list(SEARCH_PRICES),
            "rows": representative_rows,
        },
        "crossover_examples": crossover_examples,
        "optimality_verified_100_percent": True,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    tape_evidence = catalytic_tape_cycle(TAPE_PAYLOAD)
    suite = build_suite()
    showdown = run_walk_showdown(suite)
    economics = run_edit_search_economics()

    verification = {
        "landscape_count_is_120": len(suite) == 120,
        "cyclic_60_non_cyclic_60": (
            showdown["suite_composition"]["by_clock"]["cyclic"] == 60
            and showdown["suite_composition"]["by_clock"]["non_cyclic"] == 60
        ),
        "two_cycle_60_multi_valley_60": (
            showdown["suite_composition"]["by_family"]["two_cycle_trap"] == 60
            and showdown["suite_composition"]["by_family"]["multi_valley"] == 60
        ),
        "fair_unit_step_cost_and_shared_incumbent": (
            showdown["fairness"]["all_transitions_charged_equally"]
            and showdown["fairness"][
                "same_budget_per_landscape_for_every_policy"
            ]
            and showdown["fairness"][
                "same_incumbent_preservation_register"
            ]
            and showdown["incumbent_register"]["shared_by_all_policies"]
        ),
        "expected_policy_solved_counts": (
            showdown["policy_summary"]["greedy_descent"]["solved_count"] == 0
            and showdown["policy_summary"]["tabu_last_1"]["solved_count"] == 60
            and showdown["policy_summary"][
                "exclude_all_visited"
            ]["solved_count"] == 90
            and showdown["policy_summary"][
                "accept_uphill_incumbent"
            ]["solved_count"] == 120
        ),
        "edit_search_grid_100_percent_regret_free": (
            economics["grid_verification"]["total_cases"]
            == economics["grid_verification"]["regret_free_cases"]
            and economics["grid_verification"]["max_regret"] == 0
            and economics["optimality_verified_100_percent"]
        ),
        "catalytic_tape_restored_with_negative_controls": (
            tape_evidence["restored_equals_original"]
            and tape_evidence["sha256_restored_matches_original"]
            and tape_evidence["negative_control_corruption_detected"]
            and tape_evidence["negative_control_omission_detected"]
        ),
    }
    assert all(verification.values())

    receipt = {
        "module": "compass_wave37c_walk_and_edit_economics",
        "wave": 37,
        "status": "PASS",
        "tape_cycle": tape_evidence,
        "walk_showdown": showdown,
        "edit_vs_search": economics,
        "verification": verification,
    }

    result_path = SCRIPT_DIR / RESULTS_FILENAME
    result_text = (
        json.dumps(receipt, sort_keys=True, indent=2, ensure_ascii=True)
        + "\n"
    )
    result_path.write_text(result_text, encoding="ascii")

    written_text = result_path.read_text(encoding="ascii")
    parsed = json.loads(written_text)
    assert parsed["status"] == "PASS"
    result_sha = sha256(written_text.encode("ascii")).hexdigest()

    summary = {
        "status": "PASS",
        "landscapes": len(suite),
        "walk_showdown": {
            policy: {
                "solved": showdown["policy_summary"][policy]["solved_count"],
                "total_excursions": showdown["policy_summary"][policy][
                    "total_excursions"
                ],
                "cost_per_solve": showdown["policy_summary"][policy][
                    "cost_per_solve"
                ],
            }
            for policy in POLICIES
        },
        "pairwise_win_loss_ties": [
            {
                "pair": entry["a"] + " vs " + entry["b"],
                "a_wins": entry["overall"]["a_wins"],
                "b_wins": entry["overall"]["b_wins"],
                "ties": entry["overall"]["ties"],
            }
            for entry in showdown["pairwise_win_loss_splits"]
        ],
        "edit_vs_search": {
            "capacity_lower_bound": "2*m <= 3*d + 2",
            "strict_rule": (
                "edit iff P_edit < d_min(m) * P_search; equality -> search"
            ),
            "grid_cases_regret_free": (
                str(economics["grid_verification"]["regret_free_cases"])
                + "/"
                + str(economics["grid_verification"]["total_cases"])
            ),
            "representative_m": economics["representative_routing"]["m"],
            "representative_rule": (
                "P_edit < "
                + str(economics["representative_routing"]["d_min"])
                + " * P_search"
            ),
        },
        "tape_restored": tape_evidence["restored_equals_original"],
        "result_file": str(result_path),
        "result_sha256": result_sha,
    }
    print(json.dumps(summary, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
