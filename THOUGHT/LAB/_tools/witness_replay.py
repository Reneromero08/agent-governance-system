"""Bind the four historical CatOS catalogs to the six local HOLO cartridges and named proofs."""
import argparse
import json
from pathlib import Path
import re

from _lib import evidence, lean_replay, verification
from _lib.evidence.files import sha256_file
from _lib.experiments import checked_bytes, decode
from _refactor.local_paths import local_path
from _tools import catos_companions, catos_replay as cat, proof_replay as proofs

MANIFEST = "catos_witness_pool_manifest.json"
REL = cat.FRONTIER.relative_to(cat.LAB)
HISTORY = (
    ("3c2481cfbbc6018f50d53f1d3f645075b0e53d08", "76294d83467c3bcb2585021db3b888759a61114c3376cbceb1fa99fba0d04cbb"),
    ("5a22cc4dd724e845aec8edf87ec0e6882825b28a", "443c7924b65a21ed54c29a4bc4e45cbd5fc5ea8b2c36aebced45d6bc933a7f46"),
    ("a3eadeadd233d94f17fe5a3eb05343de7691985e", "822178e30b98d4d6c942330d911cd846fe8b79e5db567e25b096e6e6b41a0420"),
    ("7cb97ceec283b9ade795570745955616e5db6f5f", "500824b1473f797d3a14fa09660fa2c32d8884b90dda21c984000aa17cf97fa6"),
)
M4 = "catos_m4_stella_t8_exact"
ALT8 = "catos_alt8_bipartite_stella_t8_exact"
OLD = "catos_v427_formal_theorems.lean::closed_form_m4_stella_exact"
REPLACEMENTS = ("pure_I2_J2_m4_even_t8_exact", "pure_I2_J2_m4_odd_t7_exact")


def catalog():
    raw = checked_bytes(local_path(cat.FRONTIER, MANIFEST), HISTORY[-1][1])
    return decode(raw)["witnesses"]


def history():
    versions = []
    for commit, digest in HISTORY:
        record = evidence.historical_json(cat.LAB, REL / MANIFEST, commit, digest)
        witnesses = {item["witness_id"]: dict(root=item["cartridge_live"]["super_root_sha256"],
                                              citation=item["lean_cert"])
                     for item in record["witnesses"]}
        if len(witnesses) != len(record["witnesses"]):
            raise ValueError("Duplicate historical witness")
        versions.append(dict(commit=commit, sha256=digest, version=record["updated_by"],
                             entries=len(witnesses), witnesses=witnesses))
    return versions


def corrected(witness, source):
    """Only this exact witness and its ordered matrices justify the companion citation."""
    if witness["lean_cert"] != OLD or witness["witness_id"] != M4:
        raise ValueError("Unknown historical M4 citation")
    constants = re.findall(r"^def p(\d) : BitVec 16 := (0x\w+)#16$", source.decode(), re.M)
    if ([int(i) for i, _ in constants] != list(range(8))
            or [int(c, 16) for _, c in constants] != [int(c, 16) for c in witness["codes_hex"]]):
        raise ValueError("M4 ordered input mismatch")
    return REPLACEMENTS


def links():
    """Emit explicit source and theorem edges. Preserve earlier certificates alongside upgrades."""
    pins = cat.pins()
    sources = {}
    rows = []
    for witness in catalog():
        key = witness["witness_id"]
        refs = [("manifest", witness["lean_cert"])]
        if key == ALT8:
            refs.append(("original cartridge", "catos_v437_bipartite_spinor_and_cook_mertz_theorems.lean::"
                         "alt8_bipartite_stella_t7_exact_all_127_even_minors"))
        if "neon_independent_lean_cert" in witness:
            refs.append(("Eigen cross-check", witness["neon_independent_lean_cert"]))
        for role, ref in refs:
            file, names = ref.split("::")
            if file == Path(proofs.BOUNDARY).name:
                target, digest = proofs.BOUNDARY, proofs.EIGEN[proofs.BOUNDARY]
            else:
                target, digest = str(REL / file), pins[file]
            if target not in sources:
                sources[target] = checked_bytes(local_path(cat.LAB, target), digest)
            data = sources[target]
            if key == M4:
                role = "v427 companion"
                names = corrected(witness, data)
            else:
                names = names.split(" + ")
            for name, line in evidence.declarations(data, names).items():
                live = witness["cartridge_live"]
                rows.append(dict(path=str(REL / MANIFEST), witness=key, citation=ref, target=target,
                                 cartridge=str(REL / "witness_cartridges" / live["path"]),
                                 root=live["super_root_sha256"],
                                 sha256=digest, theorem=name, line=line, kind=role))
    return rows, sources


def check_cartridge(item, loaded, refs):
    live = item["cartridge_live"]
    embedded = loaded["manifest"]
    cert = embedded["lean_cert"]
    ref = cert["lean_file"] + "::" + cert["theorem"]
    if (loaded["ok"] is not True or loaded["super_root_sha256"] != live["super_root_sha256"]
            or item["witness_id"] != embedded["witness_id"] or item["witness_id"] != live["witness_id"]
            or loaded["codes_u64"].reshape(-1).tolist() != [int(x, 16) for x in item["codes_hex"]]
            or ref not in refs):
        raise ValueError(f"Witness mismatch: {item['witness_id']}")


def cartridges(rows):
    from EIGEN_HOLO.holo.container.witness_compass_v5 import load_witness_cartridge

    folder = cat.FRONTIER / "witness_cartridges"
    items = catalog()
    expected = {item["cartridge_live"]["path"] for item in items}
    if len(expected) != 6 or expected != {p.name for p in folder.glob("*.holo")}:
        raise ValueError("Expected the six recorded local cartridges")
    for item in items:
        path = local_path(folder, item["cartridge_live"]["path"])
        digest = sha256_file(path)
        loaded = load_witness_cartridge(path, full_audit=True)
        refs = {r["citation"] for r in rows if r["witness"] == item["witness_id"]
                and r["kind"] != "Eigen cross-check"
                and (item["witness_id"] != ALT8 or r["kind"] == "original cartridge")}
        check_cartridge(item, loaded, refs)
        sha256_file(path, expected=digest)
    return len(items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", action="store_true", help="also compile all cited sources")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    verification.require_checks()
    versions = history()
    rows, sources = links()
    for version in versions:
        for key, entry in version["witnesses"].items():
            if not any(r["witness"] == key and r["citation"] == entry["citation"] for r in rows):
                raise ValueError(f"Unresolved historical citation: {key}")
    total = cartridges(rows)
    if args.lean:
        binary = lean_replay.compiler("4.37.1")
        for path, data in sources.items():
            if path.endswith(OLD.split("::")[0]):
                catos_companions.verify(427, data, binary)
            elif path == proofs.BOUNDARY:
                proofs.eigen_reports(binary, data)
            else:
                lean_replay.check(binary, data)
    if links() != (rows, sources):
        raise ValueError("Evidence changed during replay")
    report = dict(history=versions, links=rows, cartridges=total, live_lean=args.lean)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"{len(versions)} catalog revisions | {total} cartridges | {len(rows)} named links | "
              f"live Lean: {args.lean} | M4 historical citation resolved via v427 companion")


if __name__ == "__main__":
    main()
