"""Explain emitted programs after evaluation and count both training paths.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to change a measurement from failed attempts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-variable phase decks and learned edit proposals
"""
from anchor import ROOT, check, checked, ident
from enroll import FOUND, open_record, restart


def explain(votes):
    # Infer supported moves from splits, then check every other cell,
    # including the unused feature slots, against the tie-count identity.
    supported = [2*(k+1) for k in range(8) if votes[2*k] == 1]
    for ix, vote in enumerate(votes):
        gap, delta = 2*(ix//16), 2*((ix//2)%8+1)
        inward = ix % 2 == 1
        expected = 0
        if delta in supported:
            if gap == 0 and not inward:
                expected = 1
            if gap == delta and inward:
                expected = -1
        check(vote == expected, "Unexplained term")
    return supported


def recount(data):
    proposals = data["proposals"]
    used = [data["exploration"]]+proposals
    starts = 48+32*len(proposals)
    attempts = sum(v["trials"] for v in used)
    return dict(starts=starts, gates=6*starts, trials=attempts,
                shortlists=16*(attempts-starts), pairs=sum(v["terms"] for v in used))


def run(chain, blind, score_pin):
    ledger, sealed = checked("lineage.json", chain), checked("blind.json", blind)
    scores = checked("scores.json", score_pin)
    reader, programs, _, _ = restart((ROOT/"edit3.holo").read_bytes(), ledger["runs"][-1]["pin"])
    seen = set()
    for rd, entry in enumerate(reader["journal"], 1):
        data = entry["data"]
        log = open_record((ROOT/f"probes{rd}.holo").read_bytes(), sealed["runs"][rd-1]["pin"], FOUND)
        program = programs[rd-1].copy()
        for ix, step, _ in data["learning"]["updates"][:data["selected"]]:
            program[ix] += step
        check((program == programs[rd]).all() and
              ident(program.tolist()) == entry["emission"] == log["selectors"]["current"],
              "Journal and active policy disagree")
        check(not seen.intersection(log["worlds"]), "Repeated evaluation")
        seen.update(log["worlds"])
        # Recompute the selected prefix's squared error on recorded sparse feedback.
        errors = [obs[-1]-sum(int(program[ix])*count for ix, count in obs[:-1])
                  for obs in data["examples"]]
        loss = sum(d*d for d in errors)
        check(loss == data["learning"]["updates"][data["selected"]-1][2], "Training loss drift")
        result = scores["rounds"][rd-1]
        check(recount(data)["trials"] == result["training"]["trials"], "Trial count drift")
        print(rd, "move sizes", explain(program), "residual", loss, "inherited", recount(data),
              "relearn", recount(log["reset"]), "active terms", result["training"]["active"])
    check(len(seen) == 384, "Lost an installation")
