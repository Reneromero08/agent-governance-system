"""Compare a reproduction in memory against frozen QCAT blocks or a specific CatOS catalog."""
import argparse
from dataclasses import dataclass
from pathlib import Path

from _lib.evidence import historical_json
from _lib.env_paths import lab_root
from _lib.experiments import check_result, decode, inputs
from _lib.verification import require_checks
from _tools import qcat_proofs, witness_replay as witness


@dataclass(frozen=True)
class Record:
    key: str
    path: str
    sha: str
    commit: str | None = None
    proof: tuple | None = None

    def expected(self):
        root = lab_root()
        if self.commit:
            data = historical_json(root, self.path, self.commit, self.sha)
            version = self.key.removeprefix("catos-")
            if data["updated_by"] != f"CatOS v4.{version[1:]}":
                raise ValueError("Wrong CatOS revision")
            return data
        source, pin = self.proof
        raw = inputs(root, {self.path: self.sha, source: pin})
        payload = decode(raw[self.path])
        return blocks(payload)


def blocks(payload):
    """All measurement parts. The separate proof receipts retain their own verifier."""
    proofs = ("_lean_4371_verification", "_lean_4_37_1_kernel_proofs")
    parts = {k: v for k, v in payload.items() if k.startswith("part") and not k.endswith(proofs)}
    if not parts:
        raise ValueError("Empty QCAT measurements")
    return parts


def records():
    waves = qcat_proofs.WAVES + qcat_proofs.SILENT_WAVES + qcat_proofs.NAMED_WAVES
    for n, (source, pin, path, digest, *_) in enumerate(waves, 1):
        yield Record(f"qcat-{n}", path, digest, proof=(source, pin))
    for n, (rev, digest) in enumerate(witness.HISTORY, 438):
        yield Record(f"catos-{n}", str(witness.REL / witness.MANIFEST), digest, rev)


def compare(record, reproduce):
    """A caller supplies a pure computation returning all parts or a complete manifest."""
    require_checks()
    expected = record.expected()
    actual = reproduce()
    check_result(record.key, expected, actual)
    check_result(record.key, expected, record.expected())
    return len(expected)


def links(files):
    for rec in records():
        name = rec.path if rec.commit else rec.proof[0]
        status = "historical Git" if rec.commit else "pinned"
        if not rec.commit and (files.get(rec.path) != rec.sha or files.get(name) != rec.proof[1]):
            status = "changed or missing"
        yield dict(path=name, target=rec.path, kind=f"{rec.key} {status}", line=1,
                   sha256=rec.sha, revision=rec.commit, key=rec.key)


def main(argv=None):
    require_checks()
    cases = {r.key: r for r in records()}
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--compare", choices=cases, help="QCAT measurement mapping or complete CatOS catalog")
    parser.add_argument("--candidate", type=Path, help="explicit independent JSON output")
    args = parser.parse_args(argv)
    if bool(args.compare) != bool(args.candidate):
        parser.error("--compare and --candidate go together")
    if args.compare:
        rec = cases[args.compare]
        path = args.candidate.absolute()
        original = lab_root() / rec.path
        if not path.is_file() or path.resolve() != path or path.samefile(original):
            parser.error("Choose a separate regular file")
        compare(rec, lambda: decode(path.read_bytes()))
        print(f"{rec.key} candidate matched the selected record. Origin of candidate unchecked.")
        return
    witness.catalog()
    versions = witness.history()
    for r in cases.values():
        expected = r.expected()
        label = f"{len(expected['witnesses'])} witnesses at {r.commit[:9]}" if r.commit else f"{len(expected)} parts"
        print(f"{r.key} | {label} | {r.sha}")
    print(f"Pinned records checked, including {len(versions)} catalog revisions. No measurements or proofs run.")


if __name__ == "__main__":
    main()
