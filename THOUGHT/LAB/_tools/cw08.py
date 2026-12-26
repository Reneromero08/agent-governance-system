"""Resolve the historical CW08 group identifier to its six CatOS v442 proof queries."""
from _lib import evidence, lean_replay, verification
from _lib.experiments import decode, inputs
from _refactor import evidence_links as links
from _tools import catos_replay as cat


def verify():
    verification.require_checks()
    pins = {str(path.relative_to(links.LAB)): sha for path, sha in links.CW08_PINS.items()}
    data = inputs(cat.LAB, pins)
    mechanism = decode(data[str(links.CW08.relative_to(links.LAB))])
    source = data[str(links.CW08_PROOF.relative_to(links.LAB))]
    if (mechanism["source_ref"] != str(links.CW08_PROOF)
            or [m["domain_proof_id"] for m in mechanism["morphisms"]] != [links.CW08_ID]
            or cat.pins()[links.CW08_PROOF.name] != links.CW08_PINS[links.CW08_PROOF]):
        raise ValueError("Changed CW08 citation")
    lines = evidence.declarations(source, list(links.CW08_NAMES))
    result = verification.reports(lean_replay.compiler("4.37.1"), source, expected=12)
    if result["names"][4:10] != ["CatOSv442." + name for name in lines]:
        raise ValueError("Changed CW08 theorem list")
    inputs(cat.LAB, pins)
    return lines


if __name__ == "__main__":
    for name, line in verify().items():
        print(f"{links.CW08_ID} -> {name} at line {line}")
