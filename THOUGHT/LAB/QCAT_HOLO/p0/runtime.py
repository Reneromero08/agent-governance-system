"""P0.4. Compile a terminal observation into reversible two-bit loan operations.

The only public service input beyond the problem statement is the loan byte.
Low bits are arbitrary. Upper bits are clean and charged, including padding.
"""

from collections import Counter
from fractions import Fraction
from typing import NamedTuple

if __package__:
    from . import observer as o
else:
    import observer as o


class Interrupted(Exception):
    """Synchronous audit cut, with no published output."""


class Job(NamedTuple):
    run: o.h.History
    contract: o.Contract
    width: int
    compilation: Counter


class Result(NamedTuple):
    answer: tuple
    work: Counter
    valid_mass: Fraction | None


def prepare(p, left, right, horizon, question, *, score=False):
    """Build the decision table before acquiring any information from the loan."""
    cost = Counter()
    pr = o.project(p, question, cost)
    run = o.h.History(pr.program, left, right, horizon, score=score)
    cost.update(projected_bytes=len(pr.program.code), decoder_bytes=len(pr.decode),
                mapping_bytes=len(pr.classes), lanes=pr.lanes)
    while run.state.clock + o.g.BLOCK < horizon:
        run.advance()
    if horizon:
        fixed = left[0] if pr.frozen else None
        cost["input_reads"] += int(pr.frozen)
        rows = o.alternatives(run.law, run.state, cost, decode=pr.decode, fixed_cell=fixed)
        contract = o.compile_menu(rows, horizon - run.state.clock, question, cost)
    else:
        cost["input_reads"] += int(bool(question & o.CELL))
        values = (0, left[0] if question & o.CELL else None)
        contract = o.Contract(0, True, {0: o.select(values, question)})
    cost["terms"] = len(contract.verdicts)
    cost["selected_probes"] = contract.mask.bit_count()
    return Job(run, contract, question.bit_count(), cost)


def _validate(loan):
    if type(loan) is not bytearray or len(loan) != 1 or loan[0] > 3:
        raise ValueError("need two arbitrary bits and six clean bits in one byte")


def _toggle(loan, edge):
    # One replacement commits the edge on both the loan and the debt.
    loan[0] ^= 5 * edge


def _corner(loan, tag):
    return tag * int(loan[0] & 3 == 3)


def _square(loan, target, tag, predicate, work, cut):
    """Each corner contributes its current product. Edges re-evaluate predicates."""
    for side in (0, 1, 0, 1):
        target ^= _corner(loan, tag)
        work["corners"] += 1
        work["operations"] += 1
        if cut == work["operations"]:
            raise Interrupted
        edge = int(predicate(side)) << side
        _toggle(loan, edge)
        work["edge_writes"] += 1
        work["nonzero_edges"] += int(edge != 0)
        work["operations"] += 1
        if cut == work["operations"]:
            raise Interrupted
    return target


def _repair(loan, work):
    # No lookup, rerouting, inverse callback or saved initial byte required.
    due = loan[0] >> 2
    if due:
        loan[0] ^= 5 * due
        work["rollback_writes"] += 1


def _probe(job, mask, work):
    if not mask:
        return 0
    return o.read_probes(job.run.checker, mask, work)


def _stage(job, loan, work, *, cut=None):
    """Produce a private tagged result. Only _publish releases answer bits."""
    _validate(loan)
    contract = job.contract
    if not contract.complete:
        raise ValueError("unresolved observation")
    if job.run.checker.time != job.run.state.clock:
        raise ValueError("boundary mismatch")
    even = contract.mask & 0x155
    masks = (even, contract.mask ^ even)
    target = 0
    try:
        if cut == 0:
            raise Interrupted
        for key, values in contract.verdicts.items():
            tag = (1 << job.width) | sum(x << i for i, x in enumerate(values))

            def matches(side):
                mask = masks[side]
                work["predicates"] += 1
                return _probe(job, mask, work) == key & mask

            target = _square(loan, target, tag, matches, work, cut)
            if loan[0] >> 2:
                raise ValueError("normal inverse failed")
            work["complete_terms"] += 1
        return target
    finally:
        _repair(loan, work)


def _publish(job, loan, target, work):
    _validate(loan)
    if (job.run.checker.time != job.run.law.horizon
            or job.run.state.clock != job.run.law.horizon
            or work["complete_terms"] != len(job.contract.verdicts)
            or target >> job.width != 1):
        raise ValueError("incomplete service")
    return tuple(target >> i & 1 for i in range(job.width))


def _finish(job, loan, work, *, cut=None):
    target = _stage(job, loan, work, cut=cut)
    # A final verification failure must not release the staged bits. Do not
    # substitute the verifier's answer for a failed or incomplete readout.
    if job.run.state.clock < job.run.law.horizon:
        job.run.advance()
    answer = _publish(job, loan, target, work)
    work.update(job.compilation)
    work.update(job.run.law.work)
    work.update(job.run.checker.work)
    work.update(mass_peak_bits=job.run.mass_peak, mass_product_slots=job.run.temp_bound)
    return Result(answer, work, job.run.mass)


def solve(p, left, right, horizon, question, loan, *, score=False):
    """Compile, use both arbitrary bits, restore, check the last join, then publish."""
    _validate(loan)
    job = prepare(p, left, right, horizon, question, score=score)
    return _finish(job, loan, Counter())


def lookup(job, work):
    """Matched alternative with the same Compass table and no loan."""
    key = _probe(job, job.contract.mask, work)
    return job.contract.verdicts[key]
