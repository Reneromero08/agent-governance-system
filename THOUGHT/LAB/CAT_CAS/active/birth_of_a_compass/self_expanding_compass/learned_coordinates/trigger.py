"""Learn to pay for a change of representation from first-draft repeatability.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B switch.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learn a reversible change of representation and Q34 transfer that rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite panels with binary phase responses, software only
"""
from random import Random
import sys

from labio import HERE, ROOT, check, digest, keep, pin, verified, verify_parent
from editor import choose, reload, student
from fit import public_only
from frames import independent
from geometry import envelope, open_record, transition
from ledger import ident, residual
from newblind import DECORRELATED
from pointer import generate, scores
from relative import advantage

KIND = "compass.edit_decision.v1"
TRAINED = "79bb66d0a3b5fff669e321ba5943721c752c5b802d612a553642910dca902d20"
FILES = ("trigger.py", "SWITCH.md", "fit.py", "editor.py", "labio.py", "relative.py", "newblind.py",
         "relative_fit.json", "decorrelated.holo", "../SHA256SUMS", "../student.holo")


def encode(rule):
    return envelope(KIND, rule, [transition([], rule, "learn_from_paired_drafts", 0)],
                    "retain or transform measured coordinates")


def load(raw, key):
    rule = open_record(raw, key, KIND)
    check(type(rule) is list and len(rule) == 17 and all(type(b) is bool for b in rule)
          and encode(rule) == raw, "Invalid decision table")
    return rule


def draw(reader, obs, seed):
    rng = Random(seed)
    return [generate(reader, obs, rng) for _ in range(16)]


def count(obs, words):
    return sum(residual(obs["response"], w) == 0 for w in words)


def practice(surveys, reader, table):
    outcomes = []
    for i, obs in enumerate(surveys):
        first = draw(reader, obs, 6400411+i)
        edited, log = choose(table, obs)
        ranks = [len(independent(obs, first+draw(reader, frame, 6300411+i)))
                 for frame in (obs, edited)]
        outcomes.append(dict(count=count(obs, first), edits=len(log["trace"]), ranks=ranks))
    return outcomes


def decide(outcomes):
    rules = [[False]*17, [True]*17]
    for k in range(16):
        rules.extend(([x <= k for x in range(17)], [x > k for x in range(17)]))
    records = []
    for rule in rules:
        rank = edits = calls = 0
        for row in outcomes:
            enabled = rule[row["count"]]
            calls += enabled
            edits += row["edits"] if enabled else 0
            rank += row["ranks"][int(enabled)]
        records.append(dict(rule=rule, rank=rank, edits=edits, calls=calls,
                            key=[32*rank-edits, -edits, -calls]))
    best = max(r["key"] for r in records)
    tied = [i for i, r in enumerate(records) if r["key"] == best]
    index = tied[(len(tied)-1)//2]
    return records[index]["rule"], dict(candidates=records, optimum=tied, winner=index)


def run(write):
    before = pin(*FILES)
    d = verified("relative_fit.json", TRAINED)
    check(d["engine"] == verify_parent(), "Changed engine")
    reader = student((HERE/"student.holo").read_bytes())
    table = advantage(scores(reload((ROOT/"decorrelated.holo").read_bytes(), DECORRELATED)))
    surveys = public_only()
    check(ident(surveys) == d["surveys"] and reader == d["reader"] and
          table == d["decorrelated"]["table"], "Changed examples or policies")
    outcome = practice(surveys, reader, table)
    rule, result = decide(outcome)
    packet = encode(rule)
    check(rule == load(packet, digest(packet)) and before == pin(*FILES), "Decision mismatch")
    key = keep("trigger.holo", packet, write)
    result.update(practice=outcome, surveys=ident(surveys), additional_shots=0,
                  hashes={**before, "trigger.holo": key})
    print("Switch", key, keep("trigger.json", result, write))
    print("Optima", result["optimum"], "choice", result["candidates"][result["winner"]])


if __name__ == "__main__":
    check(sys.argv[1:] in (["record"], ["check"]), "Use record or check")
    run(sys.argv[1] == "record")
