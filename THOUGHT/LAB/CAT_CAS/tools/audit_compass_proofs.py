"""FRAME: calibration. Check a new Compass proof or replay pinned Lean receipts.

For a new source, supply the predeclared theorem names. Historical replays
always take their expectations from pinned receipts.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from CAT_CAS._lib.compass_paths import study
from FORMALGEN.formalgen.lean_certifier import historical_compass_replay

from CAT_CAS._lib.compass_verification import dependencies, kernel, proof


ROOT = Path(__file__).resolve().parents[1] / "active/birth_of_a_compass"
CASES = {
    "radical_readout": ("Radical", "1d8544e56c21e9793c15fae2acd2479372d83e8580116267be4ef5f377f6fd2f"),
    "selective_resolution": ("Resolution", "16886ab6c1db2a15357caff258b8181311ff0534a42d607e2cc4be597854500c"),
    "intervention_calibration": ("Calibration", "9ac622f006dd337d0d4177d6365c640ea4b4d7ee909cf2c81ce5534f4bb7dac6"),
    "shared_world": ("SharedWorld", "b5a0607eb62a6b7454ef0fd27ec1ee57420c08ed2704044c842fe468865b4856"),
    "new_measurements": ("Measurement", "001bfe4d54fcd6af63989488d536f2232284ce2016b68b41655db42e4462e1d5"),
    "blind_refinement": ("Pulse", "f46d5be84fde15e484311b010e193f4c335350a1b8fc11d80c3ef7e129044d88"),
    "calibration_drift": ("Renewal", "a8c98aac1c4c2c82dbca20bc7f61d6d553e7894c9fd75e59da2094088f6048fe"),
    "moving_reference": ("Reference", "9b50a69b4a28cf42bfefb45c9ca2dccc8af5554a7b21d0ae9923918e74580355"),
}
# In both chains the first source imports Measurement. The final receipt
# authenticates earlier receipts, each of which binds its own inputs.
CHAINS = {
    "blind_refinement": (("Blind", "verification.json"), ("Sweep", "sweep_verification.json"),
                         ("Pulse", "pulse_verification.json")),
    "calibration_drift": (("Renewal", "verification.json"),),
}


def pinned(path, digest):
    if path.resolve() != path or not path.is_relative_to(ROOT):
        raise ValueError(f"Invalid proof path: {path}")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Changed proof input: {path}")
    return raw


def compare(label, receipt, expected, actual):
    if actual != dict(version=receipt["lean"], status=receipt["status"], dependencies=expected,
                      sha256=receipt["code"], lock_sha256=receipt["lock"]):
        raise ValueError(f"Kernel output differs from the frozen receipt: {label}")


def standalone(name):
    namespace, digest = CASES[name]
    home = ROOT / study(name)
    receipt = json.loads(pinned(home / "verification.json", digest))
    if name == "moving_reference":
        for filename, sha in receipt["sources"].items():
            pinned(home / filename, sha)
    else:
        pinned(home / "verify.py", receipt["verifier"])
    source = home / f"{namespace}.lean"
    code = pinned(source, receipt["code"])
    if name == "radical_readout":
        pinned(home / "results.json", receipt["data"])
    expected = {f"{namespace}.{key}": axioms for key, axioms in receipt["dependencies"].items()}
    actual = proof(source, expected)
    compare(name, receipt, expected, actual)
    return code.decode("utf-8"), actual


def stages(name):
    home = ROOT / study(name)
    chain = CHAINS[name]
    leaf, digest = CASES[name]
    if chain[-1][0] != leaf:
        raise ValueError("Incorrect final proof stage")
    result = []
    for i in reversed(range(len(chain))):
        namespace, filename = chain[i]
        receipt = json.loads(pinned(home / filename, digest))
        sources = receipt["sources"]
        inputs = {}
        for key, sha in sources.items():
            path = ROOT / study(key[3:]) if key.startswith("../") else home / key
            inputs[key] = pinned(path, sha)
        result.append((namespace, inputs[namespace + ".lean"].decode("utf-8"), receipt))
        if i:
            digest = sources[chain[i-1][1]]
    return reversed(result)


@historical_compass_replay()
def check(name):
    """Report distinct local declarations, counting inherited statements only at their origin."""
    if name not in CHAINS:
        return len(standalone(name)[1]["dependencies"])
    chain = stages(name)
    code, base = standalone("new_measurements")
    previous, prior = "Measurement", base["dependencies"]
    for namespace, source, receipt in chain:
        expected = receipt["dependencies"]
        if any(expected.get(key) != value for key, value in prior.items()):
            raise ValueError(f"Inherited axiom report changed: {namespace}")
        added = expected.keys() - prior.keys()
        if not added or any(not key.startswith(namespace + ".") for key in added):
            raise ValueError(f"Unexpected declaration namespace: {namespace}")
        directive = "import " + previous
        if source.splitlines().count(directive) != 1 or source.count(directive) != 1:
            raise ValueError(f"Expected one import of {previous}")
        code = source.replace(directive, code)
        if sha256(code.encode("utf-8")).hexdigest() != receipt["code"]:
            raise ValueError(f"Expanded proof differs: {namespace}")
        cert = kernel(code)
        actual = dict(version=base["version"], status=cert.status, sha256=cert.certificate_sha256,
                      lock_sha256=cert.lock_sha256, dependencies=dependencies(cert.compiler_output, expected))
        compare(namespace, receipt, expected, actual)
        previous, prior = namespace, expected
    return len(prior) - len(base["dependencies"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", metavar="CASE", help=", ".join(CASES))
    parser.add_argument("--source", type=Path, help="Standalone .lean file relative to the Compass directory")
    parser.add_argument("--theorem", action="append", help="Expected fully qualified name, once per theorem")
    args = parser.parse_args(argv)
    if args.source is not None:
        if args.cases or not args.theorem or len(set(args.theorem)) != len(args.theorem):
            parser.error("Supply distinct --theorem names with --source and omit historical cases")
        if args.source.is_absolute() or ".." in args.source.parts:
            parser.error("Expected a relative study path")
        path = ROOT / study(args.source)
        if (path.suffix != ".lean"
                or path.resolve() != path or not path.is_file()):
            parser.error("Expected a regular Compass-relative .lean source")
        print(json.dumps(proof(path, args.theorem), sort_keys=True))
        return
    if args.theorem:
        parser.error("--theorem requires --source")
    for case in args.cases or CASES:
        if case not in CASES:
            parser.error(f"unknown case: {case}")
        print(f"{case} OK  {check(case)} local theorems", flush=True)


if __name__ == "__main__":
    main()
