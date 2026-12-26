"""Each stage starts cold. Input channels are deliberately different."""
import json
import resource
from pathlib import Path
import sys

from .questions import DICT, ROOT, key, public, require, wire


def run(stage, panel, jobs, location):
    if stage == "calibrate":
        packet, size = public(panel, jobs)
        return dict(packet=packet, calibration_bytes=size)
    if stage == "target":
        from .targets import execute
        readings, work = execute(panel, jobs, location)
        return dict(outcomes=readings, work=work)

    def blind(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = str(args[0])
            require(not any(t in path for t in ("dictionary.json", "targets.py", "truth.json",
                                                 "forecasts.json", "scores.json", ".holo")), "outcome input")
    sys.addaudithook(blind)
    from .decision import forecast
    return forecast(panel, jobs, stage)


if __name__ == "__main__":
    stage, panel, location = sys.argv[1:]
    result = run(stage, panel, json.load(sys.stdin), Path(location))
    own, child = (resource.getrusage(i) for i in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    host = dict(user_s=own.ru_utime, system_s=own.ru_stime, peak_kib=own.ru_maxrss,
                child_cpu_s=child.ru_utime+child.ru_stime, child_peak_kib=child.ru_maxrss,
                input_blocks=own.ru_inblock + child.ru_inblock, output_blocks=own.ru_oublock+child.ru_oublock)
    sys.stdout.buffer.write(wire(dict(result=result, host=host)))
