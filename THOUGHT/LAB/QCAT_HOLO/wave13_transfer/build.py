"""Cold full-library index build. Run from the Lab root."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import resource
import time

HERE = Path(__file__).resolve().parent
INDEX = HERE/"catalogue.json"


def build(write=False):
    start = time.perf_counter_ns()
    from FORMALGEN.formalgen.theorem_library import TheoremLibrary
    lib = TheoremLibrary()
    result, ledger = {}, {}
    for name, row in lib.manifest.items():
        mark = time.perf_counter_ns()
        result[name] = lib.inspect(name)
        ledger[name] = time.perf_counter_ns() - mark
        print(name, len(result[name]["theorems"]), "checked", flush=True)
    packet = json.dumps(result, sort_keys=True, indent=2, ensure_ascii=False).encode()+b"\n"
    if write:
        with INDEX.open("xb") as out:
            out.write(packet)
    elif INDEX.read_bytes() != packet:
        raise ValueError("catalogue drift")
    measure = dict(sha256=sha256(packet).hexdigest(), bytes=len(packet), module_ns=ledger,
                   source_bytes=sum((Path(r["path"]).stat().st_size for r in lib.manifest.values())),
                   elapsed_ns=time.perf_counter_ns()-start, process_ns=time.process_time_ns(),
                   peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    measure.update(lean_peak_kib=children.ru_maxrss, lean_cpu_s=children.ru_utime+children.ru_stime)
    if write:
        with (HERE/"installation.json").open("x") as out:
            json.dump(measure, out, indent=2)
            out.write("\n")
    print(json.dumps(measure))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    build(parser.parse_args().write)
