"""Check the requested theorems actually occur in the Lean 4.37.1 NDJSON."""
import json

from rebuild import LEAN


class Audit:
    def __init__(self):
        self.names = {0: ""}
        self.axioms = set()
        self.theorems = set()
        self.tail = b""
        self.meta = None

    def feed(self, chunk):
        complete, _, self.tail = (self.tail + chunk).rpartition(b"\n")
        for line in complete.split(b"\n"):
            if line.startswith(b'{"in":') and b',"str":{' in line:
                entry = json.loads(line)
                suffix = entry["str"]
                parent = self.names.get(suffix["pre"])
                if parent is not None:
                    self.names[entry["in"]] = (parent + "." if parent else "") + suffix["str"]
            elif line.startswith(b'{"thm":'):
                self.theorems.add(json.loads(line)["thm"]["name"])
            elif line.startswith(b'{"axiom":'):
                self.axioms.add(self.names[json.loads(line)["axiom"]["name"]])
            elif line.startswith(b'{"meta":'):
                self.meta = json.loads(line)["meta"]

    def finish(self, expected):
        if self.tail or not self.meta or self.meta["lean"]["githash"] != LEAN:
            raise ValueError("incomplete or wrong export")
        found = {self.names.get(i) for i in self.theorems}
        missing = set(expected) - found
        if missing or self.axioms - {"propext", "Classical.choice", "Quot.sound"}:
            raise ValueError(missing, self.axioms)
        return dict(meta=self.meta, axioms=sorted(self.axioms), theorem_roots_present=sorted(expected))
