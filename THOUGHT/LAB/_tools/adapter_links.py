"""Route repeated historical functions to reviewed, opt-in replacements for new drivers."""
from collections import Counter

from _tools.lab_drift import sources
from _tools.lab_inventory import functions

COMPASS = "CAT_CAS/active/birth_of_a_compass/"
FORMAL = "_lib/verification/formalgen.py"

# Frozen examples define the syntax on the current interpreter. Names alone are insufficient.
EXAMPLES = {
    COMPASS + "active_inquiry/verify.py": (
        "424d786f9065259dc31639c54b02b125e4992211011938c74bea75810d9ee25f",
        {"kernel": (FORMAL, "kernel")}),
    COMPASS + "automorphic_instruments/one_digit/verify253.py": (
        "f492344dcbdc4fc529b5a599228d6790fbffd6d3a6a8527f5c431c178c096046",
        {"issue": (FORMAL, "issue")}),
}


def signatures(head, files):
    routes = {}
    issues = []
    pins = {p: row[0] for p, row in EXAMPLES.items()}
    if any(files.get(p) != sha for p, sha in pins.items()):
        raise ValueError("Adapter example changed. Review the mapping before use")
    for p, tree in sources(head, pins, issues, pins):
        wanted = EXAMPLES[p][1]
        found = Counter()
        for row in functions(p, tree, pins, numeric=False):
            if row["name"] in wanted:
                found[row["name"]] += 1
                key = row["signature"]
                if key in routes:
                    raise ValueError("Duplicate adapter route")
                routes[key] = (*wanted[row["name"]], p)
        if found != Counter(wanted.keys()):
            raise ValueError(f"Ambiguous or missing example in {p}")
    if issues:
        raise ValueError(f"Unverified adapter examples {issues}")
    return routes


def links(trees, files, routes):
    for path, tree in trees:
        for row in functions(path, tree, files, numeric=False):
            if row["signature"] in routes:
                target, helper, example = routes[row["signature"]]
                yield dict(row, target=target, reuse=helper, example=example,
                           kind="review for new callers" if target in files else "library absent from index")
