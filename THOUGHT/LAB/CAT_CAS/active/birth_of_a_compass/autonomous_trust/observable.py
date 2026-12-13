"""Estimate the benefit of feedback before comparing with the hidden target laws.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_trust.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 price the evidence and Q34 learn the value of a message without answer labels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: privately named finite clocks with hidden message reliability
"""
import numpy as np

from trust_source import HOME, check, digest, read, rows, seal, source_hashes
from audit_trust import ORDER, projected
from replay_trust import fingerprints, PIN
from score_validation import DEN0

DEN = int(DEN0)*256
COST = 32*DEN


def estimate(x):
    """Equal-weight means and descriptive standard errors over independent pairs."""
    a = np.array(x, dtype=float)
    check(a.shape == (16,) and np.isfinite(a).all(), "Pair means")
    return dict(mean=float(f"{a.mean():.12g}"), se=float(f"{a.std(ddof=1)/4:.12g}"))


def pairs(a):
    return np.asarray(a, dtype=float).reshape(16, -1).mean(1)


def prior(s):
    # Row j uses only the announcements and readings before j to set r.
    return dict(local=0., trust=1., half=.5, online=s[..., 0], static=s[..., 1], pair=s[..., 2])


def predictive(s):
    # Marginal predictive log probability of the entire 32-reply sequence
    # relative to the uniform word model. Fixed/supervised shrink only after
    # inference, thus have the same predictive distribution here as half.
    ratio = s[..., 3]
    check(np.all(ratio > 0), "Invalid likelihood ratio")
    return {label: np.log2((1-r)+r*ratio) for label, r in prior(s).items()}


def signal(batch):
    actions, states, future = batch
    check(np.all(actions[0, :, 1:] == actions[0, :, 1:2]), "Sender disagreement")
    check(np.allclose(states[1:, ::96, :3], .5, atol=1e-14, rtol=0), "Initial weights")
    check(np.all((states[1:, :, :3] >= 0) & (states[1:, :, :3] <= 1)), "Weights")
    sums = np.zeros((2, 3072))
    logs = rows("decisions.jsonl")
    for j in range(1, 32):
        sums += np.array(projected(actions[j], future[j], logs[j]["rounding_ppb"]))
    # Forecast errors of the sender cancel. Keep the full 32-reader divisor.
    return sums/COST


def run(batch, write=False):
    inputs = [*PIN, "observable.py", "replay_trust.py"]
    diff, bias = signal(batch)
    logged = predictive(batch[1][1:].transpose(1, 0, 2))
    out = dict(hashes=source_hashes(HOME, inputs), digests=fingerprints(batch),
               reserved_trials=3072*31*8, extra_training_trials=0,
               full_budget=read("lock.json")["trials"],
               projected=estimate(pairs(diff)), projected_pairs=pairs(diff).round(16).tolist(),
               max_mean_abs_bias=float(f"{bias.mean():.10g}"),
               relative_log_bits={a: estimate(pairs(b)) for a, b in logged.items()},
               units="Mean gain per reader per event. Log scores in bits per recipient block.")
    seal("observable.json", out, write)
    print("No-label check", out["projected"], digest("observable.json"), flush=True)
    return out
