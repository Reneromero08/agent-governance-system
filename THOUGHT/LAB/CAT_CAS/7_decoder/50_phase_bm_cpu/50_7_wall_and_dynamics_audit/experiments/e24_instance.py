"""E24 instance generator: the part that is allowed to see d.

FRAME: calibration

This module stands in for NATURE. It takes d and produces two things:

    public   the declared projection, cos(2 pi d j / m)
    object   the physical object, a phase field 2 pi d j / m

Using d here is legitimate. It is what it means for an instance to be a problem:
something has to generate it. The solver must never see d, and the audit in
E24_crossing.py checks exactly that with an AST walk over the solver's source.

The provenance tag is the load-bearing part. A field carries where it came from,
and the writer refuses a field whose provenance contains d, because a field
computed from d is not an object, it is the answer wearing a phase.

For a MATHEMATICAL instance there is no other way to make the object: whatever
we hand the solver was computed from d. That is the point the audit is built to
expose, and it is why the crossing claim in E24 is withdrawn.
"""
from __future__ import annotations

import math


class Field:
    """A phase field with provenance.

    provenance is the set of sources the values were computed from. "public"
    means the declared projection; "d" means the hidden parameter; "physical"
    means an object that existed independently of the solver.
    """

    def __init__(self, values, provenance):
        self.values = tuple(float(v) for v in values)
        self.provenance = frozenset(provenance)

    def __len__(self):
        return len(self.values)

    def __repr__(self):
        return f"Field(len={len(self.values)}, provenance={sorted(self.provenance)})"


def make_instance(d, m):
    """Generate an instance. This is the only place d is allowed to appear."""
    public = Field([math.cos(2 * math.pi * d * j / m) for j in range(m)],
                   {"public", "d"})
    obj = Field([(2 * math.pi * d * j / m) % (2 * math.pi) for j in range(m)],
                {"d"})
    return {"m": m, "public": public, "object": obj}


def make_fold_twin(d, m):
    """The same instance seen from the other side of the fold."""
    return make_instance(m - d, m)
