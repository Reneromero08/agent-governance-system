"""Audit fixed historical checkpoints without building the HFS4 plugin or running a study."""
from _lib.env_paths import lab_root
from _lib.experiments import decode, inputs
from _lib.verification.holo_history import reader, snapshot
from _tools import holo_native

INDEX = "_tools/holo_history_sources.json"
PIN = "16e2bb32bf06957a61691c59e52118b06c08dc3245e3e79608029f7e530cd5bf"


def registry():
    return decode(inputs(lab_root(), {INDEX: PIN})[INDEX])


def verify():
    results = {}
    with reader(holo_native.registry()["readers"]) as native:
        for name, record in registry().items():
            roots = record["roots"]
            observed = []
            for generation, digest in roots.items():
                with snapshot(lab_root(), name, record["sha256"], native,
                              generation=int(generation), expected_root=digest) as (_, info):
                    observed.append(info["generation"])
            with snapshot(lab_root(), name, record["sha256"], native) as (_, head):
                if head["generation"] != max(observed) or head["commit_id"] != roots[str(max(observed))]:
                    raise ValueError("Wrong HFS5 head")
            results[name] = observed
    return results


if __name__ == "__main__":
    for name, generations in verify().items():
        print(name, "full native audits at generations", *generations)
