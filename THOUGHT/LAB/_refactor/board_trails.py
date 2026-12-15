"""Navigate current, version-pinned dependencies. No inferred agreement or reliance."""
from collections import Counter, defaultdict, deque

if __package__:
    from . import board
else:
    import board


def review_label(msg):
    return msg.verification or (msg.outcome if msg.outcome in {"Mixed", "Refuted", "Inconclusive"} else "")


def cited_sources(msg, reader, followed, dependencies):
    """Only explicit pins by other authors. The caller handles version drift."""
    if (not dependencies or msg.state not in ("Replayed", "Done") or not msg.author
            or msg.author == reader or board.field_value(msg.body, "From").casefold() == reader):
        return []
    return [source for source in dependencies if source in followed]


class Trails:
    """Index each valid pin once. Leave historical and disputed paths to impact."""

    def __init__(self, posts, changes, links):
        self.posts = posts
        self.children = defaultdict(list)
        self.parents = defaultdict(list)
        self.stopped = defaultdict(set)
        self.unavailable = set(changes) | {m.tag for m in posts.values() if m.state == "Superseded"}
        for child, dependencies in links.items():
            for source, expected in dependencies.items():
                if (source not in posts or source in self.unavailable or child in self.unavailable
                        or posts[source].version != expected):
                    self.stopped[source].add(child)
                    continue
                self.children[source].append(child)
                self.parents[child].append(source)

    def walk(self, seeds):
        """Nearest seed, shortest depth and one predecessor per card. Count a diamond once."""
        paths = {tag: (tag, 0, None) for tag in sorted(set(seeds) - self.unavailable)}
        todo = deque(paths)
        while todo:
            tag = todo.popleft()
            root, depth, _ = paths[tag]
            for child in self.children.get(tag, ()):
                if child not in paths:
                    paths[child] = (root, depth + 1, tag)
                    todo.append(child)
        return paths

    def hints(self, seeds, shown, *, citing=False):
        """One pointer per relevant source. A downstream test concerns its own question."""
        groups = defaultdict(Counter)
        for tag, (root, depth, _) in self.walk(seeds).items():
            msg = self.posts[tag]
            label = review_label(msg)
            if not depth or tag in shown or not label:
                continue
            if (citing and depth == 1 and msg.outcome in ("Refuted", "Mixed")
                    and msg.author != self.posts[root].author):
                # cite already names these direct peer checks individually.
                continue
            groups[root][label] += 1
        for root, counts in groups.items():
            outcomes = ", ".join(f"{n} {label}" for label, n in sorted(counts.items()))
            yield f"Downstream tests · {outcomes} · board.py trail {root}"

    def lines(self, source, local, *, target=None, show_all=False):
        if source not in self.posts:
            raise ValueError("Unknown card")
        if source in self.unavailable:
            raise ValueError(f"Review {source} with board.py impact before tracing current pins")
        paths = self.walk([source])
        if target is not None:
            if target not in paths:
                raise ValueError(f"No current pinned path from {source} to {target}. Check impact or related.")
            path = []
            while target:
                path.append(target)
                target = paths[target][2]
            yield "One shortest pinned path · outcomes refer to each card's own test"
            for tag in reversed(path):
                yield self.row(tag, paths[tag][1], local)
            return

        tips = {tag for tag in paths if tag != source and not self.children.get(tag)}
        stopped = {child for tag in paths for child in self.stopped.get(tag, ())}
        label = f"LOCAL {source}" if source in local else source
        yield (f"{label} · {len(paths) - 1} current downstream · {len(tips)} tips · "
               "outcomes refer to each card's own test")
        if stopped:
            yield f"{len(stopped)} stopped at review or stale pins · board.py impact {source}"
        for tag, (_, depth, _) in paths.items():
            if not depth or not (show_all or tag in tips or review_label(self.posts[tag])):
                continue
            via = [p for p in self.parents[tag] if p in paths]
            yield self.row(tag, depth, local, tag in tips) + (" · via " + ", ".join(via) if show_all else "")
        if len(paths) > 1:
            yield "Use --to ID for one path or --all for every edge. Open a card with board.py --one ID."
        else:
            yield f"Use board.py related {source} for replies and mentions."

    def row(self, tag, depth, local, tip=False):
        msg = self.posts[tag]
        labels = [f"+{depth}", "TIP" if tip else "", "LOCAL" if tag in local else "",
                  msg.outcome or msg.state or "Archive", msg.verification, tag, msg.author]
        return board.compact(" ".join(filter(None, labels)) + " · " + msg.headline)
