"""Test a compressed description of future candidate sets under anonymous signs and labels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_future.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 forecast the future ambiguity created by a question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched interventions in finite reversible sign worlds
"""
from collections import Counter
from itertools import product
from random import Random
import json

from branching import ALL, HOME, columns, encode, require, seal, source_hashes
from forgetting import identities, revisit
from future_bank import blocks
from probe_scores import prior


def times(history, d):
    """A two-bit code per rule suffices for one or two upcoming expirations."""
    return [min(d, max([0]+[i+1 for i, mask in enumerate(history) if not mask >> h & 1]))
            for h in range(96)]


def pack(values):
    require(len(values) == 96 and all(v in range(4) for v in values), "Out of range")
    return sum(v << (2*i) for i, v in enumerate(values)).to_bytes(24, "little")


def receive(packet, panels, first, memory):
    """Only the message, anonymous public tables, tie order and memory label."""
    raw = int.from_bytes(packet, "little")
    release = [(raw >> (2*j)) % 4 for j in range(96)]
    compatible = set(range(96))
    initially = {j for j in compatible if release[j] == 0 and j != memory}
    trace = []
    for tick, (table, order) in enumerate(panels):
        pool = {j for j in compatible if release[j] <= tick}
        if tick == 0:
            site = first
        else:
            site = min(order, key=lambda j: abs(len(pool)-2*len(pool.intersection(table[j]))))
        trace.append(site)
        ones = table[site]
        compatible = {h for h in compatible if (h in ones) == (memory in ones)}
    return trace, initially & compatible


def send(history, frames, d, seed):
    draw = Random(seed)
    labels = draw.sample(range(96), 96)
    indices = draw.sample(range(16), 16)
    anonymous = [None]*96
    for k, t in enumerate(times(history, d)):
        anonymous[labels[k]] = t
    packet = pack(anonymous)
    panels = []
    for cols, q in frames:
        polarized = [None]*16
        for j, col in enumerate(cols):
            pattern = (col ^ ALL) if draw.getrandbits(1) else col
            polarized[indices[j]] = {labels[h] for h in identities(pattern)}
        panels.append((polarized, [indices[(q+j)%16] for j in range(16)]))
    return packet, panels, labels, indices


def check_clock():
    for flags in product([0, 1], repeat=5):
        history = [ALL*v for v in flags]
        for d in (2, 3):
            t = times(history, d)[0]
            require(all((t<=i) == all(flags[i:]) for i in range(d)), "Wrong expiry")


def transfer(write=False):
    check_clock()
    stats = Counter()
    witness = None
    choices = map(json.loads, (HOME/"probe_choices.jsonl").read_bytes().splitlines())
    outcomes = map(json.loads, (HOME/"probe_outcomes.jsonl").read_bytes().splitlines())
    for (s, rows), entry in zip(blocks(), choices, strict=True):
        require(entry["s"] == s, "Input order")
        for choice in entry["choices"]:
            d, b, i = choice["d"], choice["b"], choice["i"]
            original = prior(entry["preparation"], i)
            frames = [(columns(board["public"]), board["q"]) for board in rows[i:i+d]]
            packet, panels, names, sites = send(original, frames, d, 4400000000+10000*s+10*i+d)
            outcome = next(outcomes)
            require((outcome["s"], outcome["t"], outcome["d"]) == (s, choice["t"], d), "Condition")
            stats["messages"] += 1
            alias = choice["rivals"]
            # Swap the order in the question policy only where all five
            # answers support B. The current viable set and streak agree.
            control = choice["t"]-d >= 5
            if control:
                flipped = [original[1], original[0], *original[2:]]
                require(all(m >> b & 1 for m in flipped), "Broken control")
                stats["swapped_contexts"] += 1
            changed = False
            for j in range(16):
                direct = revisit(frames, original, b, j, d, True)
                plan, left = receive(packet, panels, sites[j], names[b])
                require(plan == [sites[p[0]] for p in direct] and
                        left == {names[h] for h in identities(outcome["final"][j])},
                        "Transfer changed the adaptive path")
                stats["plans"] += 1
                if not control:
                    continue
                other = revisit(frames, flipped, b, j, d, True)
                final = alias
                for _, mask in other:
                    final &= mask
                stats["swapped_plans"] += 1
                stats["different_questions"] += [v[0] for v in direct] != [v[0] for v in other]
                if final != outcome["final"][j]:
                    stats["different_rivals"] += 1
                    if final.bit_count() != outcome["final"][j].bit_count():
                        stats["different_counts"] += 1
                        changed = True
                        if witness is None:
                            witness = dict(s=s, t=choice["t"], d=d, i=i, b=b, rivals=identities(alias),
                                           original_sites=[v[0] for v in direct], swapped_sites=[v[0] for v in other],
                                           original_final=identities(outcome["final"][j]), swapped_final=identities(final))
            stats["affected_contexts"] += changed
    require(next(outcomes, None) is None, "Trailers")
    report = dict(exploratory=True, counts=dict(stats), witness=witness,
                  hashes=source_hashes(HOME, ["transfer_clock.py", "Horizon.lean", "probe_audit.json"]))
    seal(HOME/"clock.json", encode(report), write)
    print(stats, witness)
    return report
