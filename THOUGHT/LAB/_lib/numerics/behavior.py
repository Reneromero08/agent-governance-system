"""Compare observations on the same ordered probes. No model or runtime imports."""
from dataclasses import dataclass
from hashlib import sha256

from _lib.experiments import _compact


def _json(value):
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError("Expected string keys")
            _json(item)
    elif type(value) is list:
        for item in value:
            _json(item)
    elif type(value) not in (type(None), bool, int, float, str):
        raise ValueError("Expected JSON values")


@dataclass(frozen=True)
class Panel:
    """Immutable observations. A restart pin includes probe order, inputs and outputs."""
    probes: tuple
    outputs: tuple

    def __post_init__(self):
        keys = [name for name, _ in self.probes]
        if (type(self.probes) is not tuple or type(self.outputs) is not tuple
                or not keys or len(keys) != len(set(keys)) or len(keys) != len(self.outputs)
                or not all(type(pair) is tuple and type(pair[0]) is str and pair[0]
                           and type(pair[1]) is str for pair in self.probes)
                or not all(type(out) is str for out in self.outputs)):
            raise ValueError("Expected unique case names and one observation per case")

    def digest(self):
        return sha256(_compact(["behavior.v1", self.probes, self.outputs]).encode()).hexdigest()


def capture(rows):
    """Freeze (case name, input, output) triples as exact, finite JSON values."""
    probes, outputs = [], []
    for name, stimulus, result in rows:
        _json(stimulus)
        _json(result)
        probes.append((name, _compact(stimulus, sort_keys=True)))
        outputs.append(_compact(result, sort_keys=True))
    return Panel(tuple(probes), tuple(outputs))


def require_restart(expected_digest, rows):
    """Compare an independently repeated run with a previously trusted panel pin."""
    restarted = capture(rows)
    if restarted.digest() != expected_digest:
        raise ValueError("Restart differs in input, order or output")
    return restarted


def differences(reference, observed):
    if reference.probes != observed.probes:
        raise ValueError("Probe identity, order or input differs")
    return tuple(name for (name, _), a, b in zip(reference.probes, reference.outputs,
                                                observed.outputs, strict=True) if a != b)


def intervention(reference, before, after, *, sham=None):
    """Keep fixes, regressions and changes between two wrong answers separate."""
    if sham is not None and differences(before, sham):
        raise ValueError("Negative control changed behavior")
    old, new = differences(reference, before), differences(reference, after)
    failed, remaining = set(old), set(new)
    persisting = failed & remaining
    return dict(repaired=tuple(k for k in old if k not in remaining),
                regressed=tuple(k for k in new if k not in failed),
                changed_wrong=tuple(k for k in differences(before, after) if k in persisting),
                still_wrong=tuple(k for k in old if k in remaining))
