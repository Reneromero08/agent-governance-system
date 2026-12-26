"""Cold one-way workers. The recovery process gets no calibration or source."""
import base64
from itertools import combinations
import json
import os
from pathlib import Path
import resource
import struct
import sys
from time import perf_counter_ns, process_time_ns

from _tools import holo_history as h
from . import evidence as ev, storage as st


def masks():
    yield "intact", ()
    for n, label in ((2, "two"), (3, "three")):
        for mask in combinations(range(st.N), n):
            yield label, mask
    for j in range(st.N):
        yield "burst", tuple(sorted((j+i) % st.N for i in range(4)))


def footprint():
    ru = resource.getrusage(resource.RUSAGE_SELF)
    rss = {a[:-1]: int(b) for line in Path("/proc/self/status").read_text().splitlines()
           if line.startswith(("VmHWM:", "RssFile:", "RssAnon:", "VmSize:"))
           for a, b, _ in [line.split()]}
    io = {a[:-1]: int(b) for a, b in map(str.split, Path("/proc/self/io").read_text().splitlines())}
    return dict(cpu_ns=process_time_ns(), peak_kib=ru.ru_maxrss, faults=[ru.ru_minflt, ru.ru_majflt],
                proc_kib=rss, io=io)


def acquire(name):
    items, edges, info = {"reopen": ev.reopen, "handoffs": ev.handoffs}[name]()
    data = {k: base64.b64encode(v).decode() for k, v in items.items()}
    return dict(training=dict(data=data, edges=edges), audit=info)


def pack(where, method, training):
    where.mkdir()
    items = {k: base64.b64decode(v) for k, v in training["data"].items()}
    start = perf_counter_ns()
    payloads, layout = st.compile_images(items, training["edges"], method)
    built = perf_counter_ns()
    with h.reader(h.holo_native.registry()["readers"]) as native:
        disks = [st.write(native, where / f"{j}.holo", j, image) for j, image in enumerate(payloads)]
        written = perf_counter_ns()
        for j, row in enumerate(disks):
            blob = st.read(native, where / f"{j}.holo", row["root"])
            ev.check(st.digest(blob) == row["payload"], "readback")
    return dict(disks=disks, layout=layout, timings=dict(compile=built-start, sync=written-built,
                                                         verify=perf_counter_ns()-written))


def send(decisions, used):
    """Write the actual response over a pipe, including each witness once."""
    d = ev.wire(decisions)
    buf = bytearray(struct.pack(">I", len(d)) + d)
    for k, v in sorted(used.items()):
        buf.extend(struct.pack(">HI", len(k.encode()), len(v)))
        buf.extend(k.encode())
        buf.extend(v)
    sys.stdout.buffer.write(struct.pack(">I", len(buf)))
    sys.stdout.buffer.write(buf)
    sys.stdout.buffer.flush()
    return len(buf)+4


def service(where, name, challenge):
    ev.check(set(challenge) == {"roots", "jobs"} and len(challenge["jobs"]) == 96, "challenge")
    roots, jobs = challenge["roots"], challenge["jobs"]
    allowed, audit = ev.observer()
    observations = []
    permitted = set()
    prefix = str(where) + os.sep

    def guard(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            p = os.path.abspath(os.fsdecode(args[0]))
            if p.endswith(".holo") or p.startswith(prefix):
                ev.check(p in permitted, "resident not available")
            ev.check("knowability_reports/" not in p and "_refactor/handoffs/" not in p
                     and "/.git/" not in p, "forbidden source")
        if event in {"subprocess.Popen", "os.system"}:
            raise ValueError("no external source helpers")

    sys.addaudithook(guard)
    with h.reader(h.holo_native.registry()["readers"]) as native:
        for label, missing in masks():
            start = perf_counter_ns()
            paths = {j: where / f"{j}.holo" for j in range(st.N) if j not in missing}
            permitted.clear()
            permitted.update(map(str, paths.values()))
            blobs = {j: st.read(native, p, roots[j]) for j, p in paths.items()}
            loaded = perf_counter_ns()
            records = st.recover(blobs)
            inventory = ev.digest(ev.wire({key: ev.digest(v) for key, v in records.items()}))
            decoded = perf_counter_ns()
            decisions, used, guard_band = ev.answer(name, records, jobs, allowed)
            evidence = perf_counter_ns()
            nbytes = send(decisions, used)
            published = perf_counter_ns()
            observations.append(dict(case=label, lost=list(missing), available=len(records), inventory=inventory,
                                     mount_ns=loaded-start, decode_ns=decoded-loaded,
                                     verify_ns=evidence-decoded, send_ns=published-evidence,
                                     total_ns=published-start, reply=nbytes, guard=guard_band))
            del records, blobs, decisions, used
    return dict(metrics=observations, observer=audit)


def main():
    mode, name, *args = sys.argv[1:]
    if mode == "source":
        result = acquire(name)
    elif mode in ("pack", "serve"):
        loc = Path(args[0]).resolve()
        params = json.load(sys.stdin)
        result = (pack if mode == "pack" else service)(loc, name, params)
    else:
        raise ValueError("unknown worker")
    result["host"] = footprint()
    sys.stdout.buffer.write(ev.wire(result))


if __name__ == "__main__":
    main()
