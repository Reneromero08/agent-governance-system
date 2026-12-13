"""Bind the independent finite census, control cases, prior deployments and proof to the packet.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct a joint phase observation from measured ambiguities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible two-frame software decks with exact histograms
"""
from base_joint import HERE, LAST, PIN, check, decode, hashes, ident, keep, load, mode
from audit_deck import all_cues, census, inspect_trials
from continue_joint import BLIND
from present import SEALED, worlds
from seal_joint import ANSWER, KIND, open_record, reopen, wrap
from receipt import restore
from plastic import priors
from search_policy.editor import infer
from search_policy.transfer_policy import build
from search_policy.score_policy import TRIALS
from lineage import checked
from agenda import read
from judge_joint import regression, verify_actions
from cycle import basket, record

COLD = "6720c4f11875c92e27c24ca198072a439a425310259e617fd5879fae6b806561"


def retain(seal):
    raw = (HERE/"reader.holo").read_bytes()
    pack = open_record(raw, seal["pin"], KIND)
    reader = reopen(raw, seal["pin"])
    parent, old = restore(pack["parent"].encode(), PIN)
    weights = pack["weights"]
    code = parent["code"]
    historic = regression(dict(parent, weights=weights))
    dist = priors(weights, parent["layers"], code, parent["pilot"])
    check(dist == old, "Lost weighting")
    paid = checked("trials.json", TRIALS)
    policy = infer(weights, code)
    replay = [read(d.ticket(j).open(), parent["pattern"], code, policy)
              for d in map(build, paid["cases"]) for j in range(5)]
    check(ident(replay) == paid["cold"], "Earlier search changed")
    previous = record("discover")
    n = 0
    for j in (1, 2, 3):
        data = (LAST/f"found{j}.holo").read_bytes()
        from receipt import FOUND
        rec = open_record(data, previous[str(j)]["pin"], FOUND)["answers"]["edited"]
        for kind, blocks in basket("discover", j).items():
            for i, w in enumerate(blocks):
                verify_actions(w, i, rec[kind][i], code, dist[j], False)
                n += 1
    check(n == 432 and len(replay) == 480, "Incomplete regression")
    return reader.probes, dict(closure=historic, prior_search=len(replay), paired=n)


def run(write):
    inputs = hashes("locked.json", "cold.json", "continue_joint.py", "judge.py", "audit_deck.py",
                    "../paired_search/judge_joint.py", "../paired_search/discover.json",
                    "../search_policy/trials.json", "../learned_coordinates/closure/answers.json")
    seal, lock, cold = load("sealed.json", SEALED), load("locked.json", BLIND), load("cold.json", COLD)
    packet = (HERE/"rules.holo").read_bytes()
    outcomes = open_record(packet, lock["packet"], ANSWER)
    batch = worlds()
    check(ident(batch) == cold["batch"] == lock["batch"] and outcomes["reader"] == seal["pin"]
          and wrap(ANSWER, outcomes) == packet, "Incorrect reader or discoveries")
    tables, retention = retain(seal)
    exhaustive = census(tables)
    observed = inspect_trials(batch, outcomes["discoveries"], cold["answers"], tables, lock, cold)
    data = dict(hashes=inputs, verified=observed, coverage=all_cues(), retention=retention,
                spectrum=exhaustive, table_bits=768, packet_bytes=(HERE/"reader.holo").stat().st_size)
    print(data["verified"], retention, data["coverage"], exhaustive, keep("scores.json", data, write))


if __name__ == "__main__":
    run(mode())
