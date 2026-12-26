"""Build an offline index. Read committed blobs including the README taxonomy.

From THOUGHT/LAB run python3 -B -m _tools.compass_review --check,
--changes or --write. The HTML is a navigation snapshot, never a gate authority.
"""
import argparse
from collections import Counter, defaultdict
import json
import posixpath
from urllib.parse import unquote

from CAT_CAS._lib.compass_paths import physical, recorded
from pathlib import Path
import re
import sys

from _tools import decision_links
from _tools import research_gate as gate

ROOT = 'CAT_CAS/active/birth_of_a_compass'
HOME = gate.LAB / ROOT
PAGE = HOME / 'COMPASS.html'
BROWSE = '00_Browse'
TEMPLATE = Path(__file__).with_name('compass_review.html')
MAIN = 'compass-counterfactual'
REPORTS = 'knowability_reports'
READERS = 'self_expanding_compass/recursive_semiosis'
# Cross-references alone are ambiguous. These are editorial links, in gate order.
# 034 was interrupted, so its record is the stop itself.
NAMES = """
regret dispute gap energy prism outlook climb spindle relay_cert reprise
meridian graft kiln chorus canopy ballast keystone junction cofactor folio
glyph protocol_language recursive_stop protocol_induction protocol_closure protocol_questions strategy_stop reflex return_lens appeal
pullback coframe rivals - bytecode feedback search_rule archive priority_memory repair_team
relevance active_reads aftermath recourse bearing reagent interlock wicker selvedge pleat
grove willow unison spool alloy assay twill jacquard damask latticework
marquetry linotype stencil suture facet carillon octant draft shelf opal
mica fresco sienna parallax halite ochre fulcrum kestrel heron larch
sorrel linden kauri maple scientist kinetic linkage overtone interchange recoup
afterimage redial backcast replant chisel weft rebid retrace reopen resound
faultline recast section register
""".split()


def study_roots(directories):
    return {'/'.join(d.split('/')[:3]) if d.startswith('studies/') else d.split('/')[0]
            for d in directories if d and d != 'studies'} - {BROWSE}


def groups(text, folders):
    area = text.split('## Folder directory\n', 1)[1].split('### Maintaining', 1)[0]
    sections = re.findall(r'<summary>(.*?) · (\d+)</summary>(.*?)</details>', area, re.S)
    out, seen = {}, Counter()
    for name, count, body in sections:
        dirs = [prefix+name for name, prefix in re.findall(
            r'\[\x60([\w-]+)\x60\]\(((?:studies/\w+/)?)\1/(?:README.md)?\)', body)]
        if name in out or len(dirs) != int(count):
            raise ValueError(f'Check the README list and count in {name}')
        seen.update(dirs)
        out[name] = dirs
    if seen != Counter(set(folders)):
        raise ValueError(f'Unmapped, stale or duplicate folders: {sorted(set(seen) ^ set(folders))} '
                         f'{[d for d in seen if seen[d] > 1]}')
    return out


def listing(head, *paths):
    return gate.entries(gate.git('ls-tree', '-rz', head, '--', *paths), staged=False)


def load(ids):
    pool = gate.blobs(gate.LAB, ids)
    return {path: pool[oid] for path, oid in ids.items()}


def heading(raw, fallback):
    match = re.search(r'^#\s+(.+)$', raw.decode('utf-8', 'replace'), re.M)
    value = match[1] if match else fallback.removesuffix('.md')
    return ' '.join(value.replace('*', '').replace('\x60', '').split())[:185]


def report(key, paths):
    lane, seq = key.split('/')
    number = int(seq)
    if lane == MAIN and 1 <= number <= len(NAMES):
        stem = NAMES[number - 1]
        if stem == '-':
            return None
        path = f'{REPORTS}/{stem}.md'
    elif lane == 'compass-semiosis' and 1 <= number <= 13:
        path = f'{READERS}/REPORT{number+77 if number > 1 else ""}.md'
    else:
        return None
    if path not in paths:
        raise ValueError(f'{key} missing report {path}')
    return path


def source_for(link, index, text):
    """Identify a primary script named by its report, never infer a result from a filename."""
    path = Path(link)
    stem = path.stem
    if link.startswith(READERS + '/'):
        number = stem.removeprefix('REPORT') or '78'
        names = [f'reader{number}.py', f'run{number}.py']
    else:
        names = [stem+'_reader.py', stem+'.py', stem+'_run.py',
                 {'protocol_closure': 'closure.py', 'protocol_questions': 'questions.py',
                  'bytecode': 'byte_induction.py', 'feedback': 'feedback_observer.py',
                  'archive': 'archive_beam.py', 'repair_team': 'repair_selector.py',
                  'relevance': 'relevance_search.py'}.get(stem)]
    return next((str(path.with_name(n)) for n in names if n and f'({n})' in text
                 and f'{ROOT}/{path.with_name(n)}' in index), None)


def decisions(head, paths, index, docs):
    records = load(listing(head, gate.REGISTRY))
    targets = gate.evidence_paths(records)
    # Reuse the Lab's evaluator, including plan, evidence and supersession checks.
    names = sorted(targets)
    evidence = {}
    for i in range(0, len(names), 128):
        evidence.update(load(listing(head, *names[i:i+128])))
    rows = decision_links.replay(records, evidence)
    for r in rows:
        if not r['scope'].startswith(ROOT + '/'):
            continue
        key = r['name']
        plan = gate.decode(records[r['target'] or r['path']])
        link = report(key, paths)
        source = None
        if link:
            text = docs[f'{ROOT}/{link}'].decode()
            if key not in text:
                raise ValueError(f'{link} does not reference {key}')
            source = source_for(link, index, text)
        yield dict(key=key, source=source, state=r['status'], current=r['current'],
                   scope=r['scope'][len(ROOT)+1:], kind=r['kind'], report=link,
                   objective=plan.get('objective') or plan['prediction'],
                   plan=r['target'], result=r['path'], evidence=r['evidence'],
                   why=r['reasons'][:3])


def reader_topics(docs, catalog):
    """Read the same chapter rows used by the local filesystem view."""
    prefix = f'{ROOT}/{BROWSE}/03_Readers/'
    topics = {}
    for name, text in sorted(docs.items()):
        if name.startswith(prefix) and name.endswith('/README.md') and name != prefix+'README.md':
            title = heading(text, name)
            topics[title] = re.findall(r'\]\(\.\./\.\./\.\./self_expanding_compass/(\w+)\)',
                                       text.decode('utf-8'))
    expected = {p.split('/')[1] for p in catalog if p.startswith('self_expanding_compass/')}
    if Counter(d for dirs in topics.values() for d in dirs) != Counter(expected):
        raise ValueError("Reader chapters do not match the source folders")
    return topics


def relocated_references(head, docs, index):
    """Resolve old relative links without rewriting hash-bound Markdown.

    Restrict destinations to tracked files in the same Lab revision. Expose
    the original location in the index so a reader can search for a citation.
    """
    targets = defaultdict(dict)
    external = set()
    for name, data in docs.items():
        original = recorded(name)
        for href in re.findall(r'\]\(([^)\s]+)\)', data.decode(errors='replace')):
            path = unquote(href.partition('#')[0])
            if not path or path.startswith('/') or ':' in path:
                continue
            direct = posixpath.normpath(posixpath.join(posixpath.dirname(name), path))
            if direct in index:
                continue
            old = posixpath.normpath(posixpath.join(str(original.parent), path))
            if old.startswith(('../', '-', ':')) or old == '..':
                continue
            dest = physical(old).as_posix()
            if dest == direct:
                continue
            if not dest.startswith(ROOT + '/'):
                external.add(dest)
            targets[name[len(ROOT)+1:]][href] = dest
    known = index.keys() | (listing(head, *sorted(external)).keys() if external else set())
    result = {}
    for name, links in targets.items():
        for href, dest in links.items():
            if dest not in known:
                raise ValueError(f'Missing relocated reference in {name}: {href} -> {dest}')
        result[name] = {href: posixpath.relpath(dest, ROOT) for href, dest in links.items()}
    return result


def snapshot(head):
    index = listing(head, ROOT)
    index.pop(f'{ROOT}/{PAGE.name}', None)
    catalog = defaultdict(list)
    for path in sorted(index):
        relative = path[len(ROOT)+1:]
        folder, _, filename = relative.rpartition('/')
        catalog[folder].append(filename)
    data = load({p: oid for p, oid in index.items() if p.lower().endswith('.md')})
    titles = {k[len(ROOT)+1:]: heading(v, k.rsplit('/',1)[-1]) for k,v in data.items()}
    # Count research folders separately from the filesystem navigation pages.
    areas = groups(data[f'{ROOT}/README.md'].decode(),
                   study_roots(catalog))
    rows = list(decisions(head, titles, index, data))
    if not rows or not any(r['key'] == MAIN+'/104' for r in rows):
        raise ValueError('Missing decisions through Compass 104')
    for d in areas.values():
        for folder in d:
            if folder != 'knowability_bridge' and f'{folder}/README.md' not in titles:
                raise ValueError('Missing entry for '+folder)
    result = dict(head=head, folders=areas, files=dict(catalog), titles=titles, gates=rows,
                  references=relocated_references(head, data, index))
    if BROWSE in catalog:
        result['readerTopics'] = reader_topics(data, catalog)
    return result


def encode(data):
    # Keep headings and filenames inert, even in local copies of untrusted files.
    return json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('<', r'\u003c')


def render(data):
    template = TEMPLATE.read_text()
    if template.count('@@DATA@@') != 1:
        raise ValueError('Expected a single data block')
    return template.replace('@@HEAD@@', data['head']).replace('@@DATA@@', encode(data))


def stamp():
    source = PAGE.read_text()
    rev = re.search(r'name="revision" content="([a-f0-9]{40,64})"', source)
    if not rev:
        raise ValueError('Missing snapshot revision')
    return rev[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for action in ('check','changes','write'):
        mode.add_argument('--'+action, action='store_true')
    args = parser.parse_args(argv)
    head = gate.git('rev-parse','HEAD').decode().strip() if args.write else stamp()
    if args.changes:
        delta = gate.git('diff','--relative','--name-status','--no-renames','-z',head,'HEAD',
                         '--',ROOT,gate.REGISTRY).decode().strip('\0').split('\0')
        changes = [(s,p) for s,p in zip(delta[::2],delta[1::2]) if p != f'{ROOT}/{PAGE.name}']
        print(f'{head[:9]} to HEAD. {len(changes)} committed changes in Compass or the Lab register.')
        for status, path in changes:
            print(status, path)
        return 0
    data = snapshot(head)
    result = render(data)
    if args.write:
        if PAGE.is_symlink():
            raise ValueError("Refusing to overwrite a link")
        if PAGE.exists():
            stamp()
            if gate.git('status','--porcelain','--',ROOT+'/'+PAGE.name):
                raise ValueError('Review local edits to COMPASS.html before regenerating')
        PAGE.write_text(result)
    elif PAGE.read_bytes() != result.encode():
        sys.exit('Map differs from the pinned snapshot or template')
    print(head, sum(map(len,data['folders'].values())), 'study folders,',
          sum(map(len,data['files'].values())), 'files,', len(data['titles']), 'documents,',
          len(data['gates']), 'scoped decisions')
    return 0


if __name__ == '__main__':
    sys.exit(main())
