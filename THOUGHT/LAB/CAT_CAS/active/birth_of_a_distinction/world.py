"""Reversible four-phase worlds and their one-channel observation interface.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --demo
MOONSHOT_BRANCH: birth_of_a_distinction
CORE_TARGET: reversible sensor calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite worlds with direct access to the unprojected phase
"""

from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from random import Random
from typing import Callable

State = tuple[int, ...]
Rows = tuple[State, ...]
Read = Callable[[str, int, int], int]
COS = (1, 0, -1, 0)
INVERSE = {"U": "u", "u": "U", "V": "v", "v": "V"}


@dataclass(frozen=True)
class World:
    # Translation from public buttons to private actions. A signed one-based
    # route specifies the old port used at each new position, with its sign.
    buttons: str
    actions: str
    routes: tuple[tuple[int, ...], ...]
    train: Rows
    test: Rows

    @property
    def states(self) -> Rows:
        return tuple(product((1, 3), repeat=len(self.train[0])))


def pilot() -> World:
    rows = tuple(product((1, 3), repeat=3))
    return World("UuVvS", "UuVvS", ((2, 1),), rows[:3], rows[3:])


def random_world(seed: int, *, interface: str | None = None) -> World:
    rng = Random(seed)
    actions = list("UuVvST")
    rng.shuffle(actions)
    # Consume the button shuffle even with a fixed interface so the two
    # transfer conditions have identical routes and rows.
    while True:
        routes = tuple(
            tuple(i * rng.choice((-1, 1)) for i in rng.sample(range(1, 5), 4))
            for _ in range(2)
        )
        reachable = {1}
        for _ in range(3):
            reachable |= {abs(route[i - 1]) for route in routes for i in reachable}
        if len(reachable) == 4:
            break
    reps = [(1, *tail) for tail in product((1, 3), repeat=4)]
    rng.shuffle(reps)
    train = tuple(tuple(sign * x % 4 for x in row)
                  for row in reps[:9] for sign in [rng.choice((-1, 1))])
    test = tuple(tuple(sign * x % 4 for x in row)
                 for row in reps[9:] for sign in (1, -1))
    return World("012345", interface or "".join(actions), routes, train, test)


def inverse_route(route: tuple[int, ...]) -> tuple[int, ...]:
    back = [0] * len(route)
    for i, port in enumerate(route, 1):
        back[abs(port) - 1] = i if port > 0 else -i
    return tuple(back)


def step(tape: bytearray, action: str | tuple[int, ...]) -> None:
    if action == "U":
        tape[0] = (tape[0] + tape[-1]) % 4
    elif action == "u":
        tape[0] = (tape[0] - tape[-1]) % 4
    elif action == "V":
        tape[-1] = (tape[-1] + tape[1]) % 4
    elif action == "v":
        tape[-1] = (tape[-1] - tape[1]) % 4
    elif isinstance(action, tuple):
        tape[1:-1] = bytes(tape[i] if i > 0 else -tape[-i] % 4 for i in action)
    else:
        raise ValueError(action)


class Audit:
    """Bind the ordered pre/post byte streams. No snapshot is used to restore."""

    def __init__(self) -> None:
        self.pre = sha256()
        self.post = sha256()
        self.calls = 0
        self.moves = 0
        self.disturbed = 0

    def observe(self, tape, forward, backward) -> int:
        before = bytes(tape)
        digest = sha256(before).digest()
        moved = False
        for action in forward:
            step(tape, action)
            moved |= tape[-1] != before[-1]
        reading = COS[tape[0]]
        for action in reversed(backward):
            step(tape, action)
        if tape != before or sha256(tape).digest() != digest:
            raise RuntimeError("Inverse failed to restore the complete phase tape")
        self.pre.update(bytes([len(tape)]) + before)
        self.post.update(bytes([len(tape)]) + tape)
        self.calls += 1
        self.moves += len(forward) + len(backward)
        self.disturbed += moved
        return reading


def panel(world: World, rows: Rows, audit: Audit, *, disconnected: bool = False) -> Read:
    """Expose only trial readings. Repeated trials always start from the same row."""
    routes = dict(zip("ST", world.routes))
    if disconnected:
        # Isolate the dirty cell from the hidden rotors. Keep the same buttons.
        identity = tuple(range(1, len(rows[0])))
        routes.update(V=identity, v=identity)
    forward, backward = {}, {}
    for key, op in zip(world.buttons, world.actions, strict=True):
        if op in routes:
            forward[key] = routes[op]
            backward[key] = inverse_route(routes[op])
        else:
            forward[key] = op
            backward[key] = INVERSE[op]

    def read(word: str, row: int, replica: int) -> int:
        tape = bytearray((*rows[row], replica))
        return audit.observe(tape, [forward[k] for k in word], [backward[k] for k in word])

    return read
