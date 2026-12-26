"""Commit both possible forecast vectors and replay every site from paid observations alone.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B paid_paths.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 transfer of query timing to unseen activation thresholds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from hashlib import sha256
import json

from paths import HOME, encode, journal, require, rollout, seal, source_hashes
from catalog import catalog, routes

PAID, ACTIONS, COMMIT = [HOME / f for f in ("observations.jsonl", "actions.jsonl", "blind.json")]


def stripped(raw):
    for line in raw.splitlines():
        x, q, pairs = json.loads(line)

        def pay(sites, pairs=pairs):
            require(sites == [j for j, _ in pairs], "Paid sites differ")
            require(all(type(y) is int and y in (0, 1) for _, y in pairs), "Invalid observation")
            return [y for _, y in pairs]

        yield x, q, False, pay


def run(panels, keep):
    key, actions, issued = sha256(), [], []
    for drafts, sites in rollout(routes(), panels):
        # A stored word encodes its 16 deterministic forecasts losslessly.
        key.update(journal([(d.parent, d.word) for d in drafts]))
        actions.append([d.record(j) for d, j in zip(drafts, sites, strict=True)])
        if keep:
            issued.append((drafts, sites))
    return key.hexdigest(), journal(actions), issued


def blind(write=False, expected=None):
    digest, actions, issued = run(stripped(PAID.read_bytes()), True)
    if expected is not None:
        require(expected == (digest, actions), "Hidden input or payment drift")
    seal(ACTIONS, actions, write)
    hashes = source_hashes(HOME, ("paid_paths.py", "paths.py", "catalog.py", "fit.json",
                           "actions.jsonl", "observations.jsonl"))
    receipt = dict(hashes=hashes, commitment=digest, menu=catalog(), routes=routes(), panels=len(issued),
                   purchases=4*len(routes())*len(issued))
    seal(COMMIT, encode(receipt), write)
    print("Paid-only replay", digest, receipt["purchases"], flush=True)
    return issued


if __name__ == "__main__":
    blind()
