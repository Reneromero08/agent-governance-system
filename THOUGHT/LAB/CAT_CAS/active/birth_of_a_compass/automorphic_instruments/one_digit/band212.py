"""Generate a new panel and the original blind search in a separate namespace.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh band212.py panel --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from contextlib import contextmanager, ExitStack
import subprocess
from unittest.mock import patch

import digitbase as base
from digitbase import HERE, require, options
import reference208
import reader208

LOW, CEILING = 212, 214
WIDTH, COUNT = CEILING+30, 4*(CEILING-8)+1
JOURNAL = HERE/"t212_integrals.jsonl"
COMMON = ("band212.py", "TRANSFER212.md", "TRANSFER210.md", "EDGE210.md", "../compass_cpu.sh",
          "band208.py", "TRANSFER208.md", "band206.py", "TRANSFER206.md", "band194.py",
          "band196.py", "band198.py", "band200.py", "band202.py", "band204.py")


def path(name):
    if name == "t208_integrals.jsonl":
        return JOURNAL.name
    if name.endswith(".json") and "/" not in name:
        require(not name.startswith(("t208_", "t210_")), "Different band")
        if not name.startswith("t212_"):
            return "t212_"+name
    return name


def pins(*names):
    return base.pins(*COMMON, *(path(n) for n in names))


def check(name):
    return base.check(path(name))


def finish(name, src, write, **data):
    p = path(name)
    require(p.startswith("t212_") and not (HERE/p).is_symlink(), "Output path")
    require(not write or not (HERE/p).exists(), "Use --check for a completed stage")
    if name == "four.json":
        data["scope"] = "Four blind readings before the fifth. No additional prime weights."
    if name == "feedback.json":
        data["scope"] = "Transfer of the signed and median corrections before comparison."
    base.finish(p, src, write, **data)


def committed(*keys):
    for key in keys:
        p = path(key+".json")
        check(p)
        blob = subprocess.check_output(["git", "show", "HEAD:./"+p], cwd=HERE)
        require(blob == (HERE/p).read_bytes(), "Uncommitted input "+p)


@contextmanager
def routed(*modules, extra=()):
    def sources(*names):
        return pins(*extra, *names)

    bindings = dict(pins=sources, path=path, check=check, finish=finish, CEILING=CEILING,
                    LOW=LOW, WIDTH=WIDTH, COUNT=COUNT, JOURNAL=JOURNAL)
    with ExitStack() as stack:
        for module in modules:
            attrs = {k: v for k, v in bindings.items() if hasattr(module, k)}
            if attrs:
                stack.enter_context(patch.multiple(module, **attrs))
        yield


def run(args):
    require(1 <= args.workers <= 4, "Worker count")
    with routed(reference208, reader208):
        if args.stage == "panel":
            reference208.main(args)
        else:
            reader208.main(args)


if __name__ == "__main__":
    run(options(__doc__, ("panel", "search")))
