"""Compass and Primon accounting for new runs. Keep timing out of deterministic replay."""
import math
import resource
import sys
import time

from _lib.experiments import measurements


def usage(start):
    """Historical Linux units. Wall since start, lifetime CPU, larger RSS high-water mark.

    Children are waited-for processes. This is neither simultaneous total RSS
    nor a CPU delta. Start a fresh process when measuring a whole trial.
    """
    if sys.platform != "linux":
        raise RuntimeError("Expected Linux getrusage with ru_maxrss in KiB")
    if type(start) not in (int, float) or not math.isfinite(start):
        raise ValueError("Expected a finite monotonic start")
    jobs = [resource.getrusage(who) for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    elapsed = time.monotonic() - start
    if elapsed < 0:
        raise ValueError("Start is in the future")
    return dict(wall=round(elapsed, 5),
                cpu=round(sum(job.ru_utime + job.ru_stime for job in jobs), 5),
                peak=round(max(job.ru_maxrss for job in jobs) / 1024, 4))


def receipt(root, name, value, *, mode="replay"):
    """Verify sorted compact JSON + LF, or explicitly capture once. Return SHA-256.

    Pass the full relative JSON filename. Compass uses score/replay and
    Primon uses record/check. Leave trial eligibility to the original gate.
    """
    if type(mode) is not str or mode not in ("score", "record", "replay", "check"):
        raise ValueError("Unknown receipt mode")
    return measurements.record(root, name, value, style="bank", check=mode in ("replay", "check"))
