"""Lab-only Birdseye navigation. Run from THOUGHT/LAB with 'build --select'."""
import re

import pack

# Individual trials and raw results don't belong in the map. Retain the
# location of structured evidence and extract headings from interpreted reports.
EVIDENCE = re.compile(r"(?:^|[._-])(?:results?|findings|summary|verdict|report|evidence|manifest|pins?)(?:[._-]|$)", re.I)
IMPORT = re.compile(r"^\s*(?:from|import)\s+((?:(?:THOUGHT\.)?LAB\.)?(?:CAT_CAS|AGENTS|FORMULA|"
                    r"FORMALGEN|EIGEN_HOLO|ORACLE|_lib|eigen_buddy|catalytic_chat|formalgen)\.[\w.]+)")


def lab_kind(path):
    name = path.name.lower()
    if name.endswith(".txt") and not re.search(r"readme|report|finding|design|requirement|summary", name):
        return "omit", "raw text"
    if name.endswith(".json"):
        if name == "project_card.json" or "schema" in name or name.endswith("_index.json"):
            return "config", ""
        if EVIDENCE.search(name):
            return "evidence", "location only"
        return "omit", "data"
    return None


if __name__ == "__main__":
    pack.main("lab")
