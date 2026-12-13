"""Compile measured sign tables directly from native phase queries.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct a joint phase observation from measured ambiguities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible two-frame software decks with exact histograms
"""
from functools import lru_cache
from random import Random

import numpy as np

from base_joint import BOOK, check, ident
from native import Aperture, torch, unit_phasors
from plastic import probes, priors

MASKS = BOOK[0]+BOOK[1]
SIGNALS = np.array([[1-2*((m & i).bit_count() % 2) for i in range(256)]
                    for m in [0]+MASKS], dtype=np.int32)


@lru_cache(None)
def stimulus(bank):
    check(type(bank) is int and bank in range(8), "Unknown stage")
    rng = Random(79021598+bank)
    z = torch.tensor([rng.choice((1, -1, 1j, -1j)) for _ in range(768*32)], dtype=torch.complex128)
    return torch.cat([probes(), unit_phasors(z.view(768, 2, 16))])


def readout(net, inputs):
    z, _ = net.core(inputs)
    return net.head(torch.view_as_real(z[:, -1]).reshape(len(inputs), 32)).flatten()


def signs(logits):
    return np.where(logits.detach().numpy().reshape(3, 256) >= 0, 1, -1).astype(np.int32)


def encode(tables):
    return [sum(int(bit < 0) << j for j, bit in enumerate(row)) for row in tables]


def quality(raw):
    # Encode the signed triple losslessly in a mixed radix integer.
    # Opposite signs share a key. Reserve the flat deck separately.
    keys = np.abs(np.array([1, 513, 513**2], dtype=np.int64) @ raw).tolist()
    blocked = {0, keys[0]}
    groups = {}
    penalty = 0
    for i in keys[1:]:
        penalty += groups.get(i, 0)+int(i in blocked)
        groups[i] = groups.get(i, 0)+1
    return [len(groups.keys()-blocked), -penalty]


@torch.no_grad()
def inspect(state, weights, bank):
    ranks = priors(weights, state["layers"], state["code"], state["pilot"])
    out = readout(Aperture.reopen(weights), stimulus(bank))
    check(torch.isfinite(out).all(), "Nonfinite emission")
    bits = signs(out[87:])
    return dict(bank=bank, tables=ident(encode(bits)), score=quality(bits @ SIGNALS.T),
                prior=ident(ranks), margin=float(out[87:].abs().min()).hex()), bits


def atlas(bits):
    raw = bits @ SIGNALS.T
    check(quality(raw) == [128, 0], "Ambiguous instrument")
    blank = tuple(raw[:, 0].tolist())
    modes = {}
    for k, mask in enumerate(MASKS, 1):
        for sign in (0, 1):
            key = tuple(((raw[:, 0]+(-1)**sign*raw[:, k])//2).tolist())
            check(key not in modes and key != blank, "Aliased reading")
            modes[key] = (mask, sign)
    return modes, blank
