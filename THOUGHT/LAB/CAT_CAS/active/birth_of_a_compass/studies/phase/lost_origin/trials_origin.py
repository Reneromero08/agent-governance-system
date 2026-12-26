"""Supply coupled sensor trials while hiding wiring, starts, onset and failure labels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_origin.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 test the measurement model and Q34 transfer predictions after phase loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two observers of fixed-count synthetic clocks after a hidden reset
"""
import numpy as np

from origin_source import BLOCK, BUDGET, HORIZON, PANEL, borrow, check
from apparatus import ring
from private_panel import subset
from lap_law import LABELS
from observer_origin import alarm, diagnose


def clock(panel, slot):
    return int(np.random.default_rng([792362, panel]).permutation(44)[slot])


def first(panel, slot):
    return int(np.random.default_rng([792360, panel, slot]).integers(17, 65))


def labels(panel, slot):
    rng = np.random.default_rng([792363, panel, slot])
    return rng.permutation(["healthy", "broken"]).tolist(), rng.permutation(["R", "I", "perm"]).tolist()


def monitoring(panel, slot):
    rng = np.random.default_rng([792360, panel, slot])
    start = int(rng.integers(17, 65))
    n = BLOCK*HORIZON
    x, y = (subset(rng, 8, n) for _ in range(2))
    # Couple two different defects. Pick a uniform site on x of the
    # type seen at y[0]. Since y[0] has the population frequency,
    # each site has probability 1/22 given x.
    rank = rng.integers(14-6*y[0], dtype=np.uint8)
    u = np.argmax(np.cumsum(x == y[0], axis=0) > rank, axis=0)
    check(np.array_equal(x[u, np.arange(n)], y[0]), "Pair coupling")
    noise = rng.integers(67, size=(2, n), dtype=np.uint8)
    normal = (noise < 2+28*x[0]).astype(np.uint8).T
    changed = normal.copy()
    i = (start-1)*BLOCK
    changed[i:, 0] = noise[0, i:] < 2+28*y[0, i:]
    return dict(healthy=normal.reshape(-1, BLOCK, 2), broken=changed.reshape(-1, BLOCK, 2))


def diagnostic(panel, slot, r):
    rng = np.random.default_rng([792361, panel, slot])
    n = BUDGET//r
    x, y = (subset(rng, 8, n).T for _ in range(2))
    cycle = np.array(ring(clock(panel, slot)))
    u = rng.integers(22, size=(n, 1))
    lag = 2*np.arange(11)
    landing = cycle[(u+lag) % 22]
    shared = x[np.arange(n)[:, None], landing]
    independent = y[:, cycle[lag]]
    noise = rng.integers(67, size=(n, 2, 11, r), dtype=np.uint8)

    def scan(blind):
        v = np.stack((x[:, :11], blind), axis=1)
        return (noise < 2+28*v[..., None]).astype(np.uint8)
    return dict(R=scan(shared), I=scan(independent))


def paid(data, seed):
    # Draws beyond the stopping time are private potential outcomes only.
    for j, row in enumerate(data):
        yield borrow(row, [792364, *seed, j])


def observations(settings):
    for panel in range(PANEL):
        for slot in range(44):
            statuses, cases = labels(panel, slot)
            raw = monitoring(panel, slot)
            alarms = [alarm(paid(raw[key], (panel, slot, 0, i))) for i, key in enumerate(statuses)]
            paths = {}
            seen = {}
            for name in LABELS:
                cfg = settings[name]
                r, t, shape = cfg["r"], cfg["t"], cfg["shape"]
                if (r, t, shape) in seen:
                    paths[name] = seen[r, t, shape]
                    continue
                data = diagnostic(panel, slot, r)
                shuffler = np.random.default_rng([792365, panel, slot, r])
                perms = np.array([shuffler.permutation(11) for _ in range(BUDGET//r)])
                paths[name] = []
                for key in cases:
                    lane = int(key == "I")
                    feed = paid(data["I" if lane else "R"], (panel, slot, r, lane))
                    result = diagnose(feed, r, t, shape, perms if key == "perm" else None)
                    paths[name].append(result)
                seen[r, t, shape] = paths[name]
            yield dict(panel=panel, slot=slot, monitor=alarms, diagnosis=paths)
        print("Sealed paths through panel", panel+1, flush=True)
