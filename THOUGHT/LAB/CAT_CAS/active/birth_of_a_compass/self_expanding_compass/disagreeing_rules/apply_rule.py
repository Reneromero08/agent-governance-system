"""Apply only previously committed rules to a different public installation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, separate rival explanations with one chosen instrument edit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software decks and signed integer update rules
"""
from relay_rivals import (ARMS, DECISION, INSTRUMENT, certificate, check, options,
                          reopen, save, stamps, wrap)
from identify import derive
from compete import direct, run_trial
from install import stream


def run(write, pin):
    locked = reopen("choices.holo", pin, DECISION)
    program, rules, _, template, margin = derive(locked["source"].encode())
    check(locked["procedure"] == program, "Rule injection")
    attempts = []
    for entry, world in zip(locked["trials"], stream(3, 210000, 128, template), strict=True):
        runs = {}
        for name in ARMS:
            key = entry["arms"][name]["released"]
            runs[name] = None if key is None else run_trial(name, world, rules[key], margin)
        runs["direct"] = run_trial("direct", world, direct(), margin)
        attempts.append(dict(world=world.fingerprint(), runs=runs))
    sealed = dict(decisions=pin, runtime=stamps(), proof=certificate(), discoveries=attempts)
    save("instruments.holo", wrap(INSTRUMENT, sealed), write)


if __name__ == "__main__":
    run(*options(1))
