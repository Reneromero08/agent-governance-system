#!/usr/bin/env python3
"""Resolve Markdown symbols from the current checkout without a persistent registry."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re
import sys

if __package__:
    from . import indexer
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    try:
        from NAVIGATION.CORTEX.semantic import indexer
    finally:
        sys.path.pop(0)


def _file_symbols(names: list[str]) -> dict[str, str]:
    """Give every file a unique alias. Prefer a root document over nested names."""
    aliases = {}
    counts = Counter()
    for name in sorted(names, key=lambda n: (n.count("/"), n)):
        stem = Path(name).with_suffix("").as_posix()
        parts = re.sub(r"[^\w./-]", "-", stem).split("/")
        options = ["@" + "/".join(parts[-d:]) for d in range(1, len(parts) + 1)]
        aliases[name] = options
        counts.update(options)

    result = {}
    for name, options in aliases.items():
        # Never select an arbitrary duplicate by traversal order.
        base = next((key for key in options if counts[key] == 1), options[-1])
        key, n = base, 2
        while key in result:
            key = f"{base}-{n}"
            n += 1
        result[key] = name
    return result


class SemioticLayer:
    def __init__(self, writer=None, *, root=indexer.REPO_ROOT):
        # Retain the writer parameter for callers. Lookup never opens a write gate.
        self.root = Path(root).resolve()
        self._files = _file_symbols(indexer.tracked_markdown(self.root))
        self._hashes = {}
        self._registry = None

    @property
    def registry(self):
        if self._registry is None:
            self._generate()
        return self._registry

    def generate_symbols(self):
        """Explicitly refresh membership, file hashes and section aliases in memory."""
        self._files = _file_symbols(indexer.tracked_markdown(self.root))
        self._hashes.clear()
        self._registry = None
        self._generate()

    def _generate(self):
        records = {}
        for key, name in self._files.items():
            self._hashes[name], text = indexer.read_document(self.root, name)
            records[key] = {"type": "file", "target": name, "description": f"Content of {name}"}
            for slug, _, _, _ in indexer.sections(text):
                target = f"{name}#{slug}"
                records[f"{key}#{slug}"] = {
                    "type": "section", "target": target, "description": f"Section {target}",
                }
        self._registry = records

    def resolve(self, symbol: str) -> str | None:
        key, sep, slug = symbol.partition("#")
        name = self._files.get(key)
        if name is None:
            return None
        try:
            digest, text = indexer.read_document(self.root, name)
        except (OSError, UnicodeError):
            return None
        if self._hashes.setdefault(name, digest) != digest:
            return None
        if not sep:
            return text
        return next((body for tag, _, _, body in indexer.sections(text) if tag == slug), None)

    def expand_prompt(self, prompt: str) -> str:
        def replace(match):
            symbol = match[0]
            content = self.resolve(symbol)
            if content is None:
                return symbol
            return f"\n<expanded_context id='{symbol}'>\n{content}\n</expanded_context>\n"

        return re.sub(r"(?<![\w@])@[\w./-]*[\w-](?:#[\w-]+)?(?![\w/#-])", replace, prompt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("generate", help="Check the in-memory registry")
    commands.add_parser("list", help="List all file and section aliases")
    commands.add_parser("expand", help="Expand requested symbols only").add_argument("text")
    args = parser.parse_args()
    scl = SemioticLayer()
    if args.command == "expand":
        print(scl.expand_prompt(args.text))
    elif args.command == "list":
        for key, data in sorted(scl.registry.items()):
            print(f"{key:30} -> {data['target']}")
    else:
        print(f"[SCL] Generated {len(scl.registry)} symbols in memory.")


if __name__ == "__main__":
    main()
