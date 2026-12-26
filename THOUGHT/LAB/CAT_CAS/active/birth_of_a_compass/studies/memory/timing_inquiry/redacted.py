"""Commit queries and forecasts and recompute them from the paid observations alone.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B redacted.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 when to test a stored rule and when to distinguish its rivals
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from hashlib import sha256
import json

from timing import HOME, journal, modes, rollout, seal, source_hashes
from CAT_CAS._lib.compass_replay import encode

PAID, ACTIONS, COMMIT = [HOME / f for f in ("observations.jsonl", "actions.jsonl", "blind.json")]
PIN = "4f19824b99de0d92ea69f334535a0786012926cf7ace0f200830f033738506df"


def frozen():
    raw = (HOME / "training.json").read_bytes()
    if sha256(raw).hexdigest() != PIN:
        raise ValueError("Training table changed")
    model = json.loads(raw)
    policies, alias = modes(model["threshold"])
    return policies, alias, model["coin"]


def stripped(raw):
    for line in raw.splitlines():
        x, q, coin, pairs = json.loads(line)

        def pay(sites, pairs=pairs):
            if sites != [j for j, y in pairs]:
                raise ValueError("Query drift")
            if any(type(y) is not int or y not in (0, 1) for _, y in pairs):
                raise ValueError("Invalid answer")
            return [y for j, y in pairs]

        yield x, q, coin, pay


def run(panels, keep):
    policies, _, _ = frozen()
    key, actions, issued = sha256(), [], []
    for batch in rollout(policies.values(), panels):
        key.update(journal([p for d in batch for p in (d.forecast, d.parent)]))
        actions.append([d.state+[d.site] for d in batch])
        if keep:
            issued.append(batch)
    return key.hexdigest(), journal(actions), issued


def blind(write=False, check=None):
    policies, alias, rate = frozen()
    digest, actions, issued = run(stripped(PAID.read_bytes()), True)
    if check is not None and (digest, actions) != check:
        raise ValueError("Online and redacted decisions differ")
    seal(ACTIONS, actions, write)
    hashes = source_hashes(HOME, ("training.json", "redacted.py", "timing.py", "observations.jsonl",
                                 "actions.jsonl", "../challenge_memory/questions.py"))
    report = dict(hashes=hashes, policies=list(policies), fitted=alias, coin=rate,
                  commitment=digest, panels=len(issued), forecasts=4*len(policies)*len(issued))
    seal(COMMIT, encode(report), write)
    print("Redacted commitment", digest, report["forecasts"], flush=True)
    return issued


if __name__ == "__main__":
    blind()
