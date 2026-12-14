"""Literal directory resolution shared by board lanes and graph queries."""
from collections import defaultdict


def matches(files, names):
    """Resolve a qualified lane literally. Bare names can have several owners."""
    paths = defaultdict(set)
    names = set(names)
    qualified = {name for name in names if name and "/" in name}
    if not names:
        return paths
    for path in files:
        parts = path.split("/")[:-1]
        for i, name in enumerate(parts):
            if name in names:
                paths[name].add("/".join(parts[:i + 1]))
        for folder in qualified:
            if path.startswith(folder + "/"):
                paths[folder].add(folder)
    return paths


def folders(files, names):
    return {name: next(iter(group)) for name, group in matches(files, names).items() if len(group) == 1}


def indexed(db, path):
    """A literal file or directory prefix. Underscores and percent signs are data."""
    name = str(path)
    return db.execute("SELECT 1 FROM files WHERE path=? OR (path>=? AND path<?) LIMIT 1",
                      (name, name + "/", name + "0")).fetchone() is not None
