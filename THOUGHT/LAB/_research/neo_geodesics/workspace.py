"""Read the local workspace article as Markdown on stdout, without running page scripts."""
import argparse
import gzip
import hashlib
from pathlib import Path
from urllib.parse import urljoin
from bs4 import BeautifulSoup, NavigableString

BASE = 'https://transformer-circuits.pub/2026/workspace/index.html'
FILE = Path(__file__).resolve().parent/'sources/workspace.html.gz'
SHA = '339843f5e8d29cb5276c6d57cce64cc005523261d98b9d0b01393876e77d8599'


def clean(s):
    return ' '.join(s.split())


def render():
    raw = gzip.decompress(FILE.read_bytes())
    if hashlib.sha256(raw).hexdigest()!=SHA:
        raise ValueError('source changed')
    a = BeautifulSoup(raw.decode('utf8'),'html.parser').find('d-article')
    figures = {f['id']:f['data-fignum'] for f in a.select('figure[data-fignum]')}

    def inline(t):
        if isinstance(t,NavigableString):
            return str(t).replace('<','&lt;').replace('>','&gt;')
        if t.name=='d-math':
            sep = '$$' if t.has_attr('block') else '$'
            return sep+clean(t.get_text())+sep
        if t.name=='d-cite':
            return ' ['+t['key']+']'
        if t.name=='br':
            return ' '
        if t.name in ('script','style'):
            return ''
        v = ''.join(inline(k) for k in t.children)
        if t.name=='a' and t.get('href'):
            href = t['href']
            if v.strip()=='??':
                v = figures.get(href[1:],href.lstrip('#'))
            return '['+clean(v)+']('+urljoin(BASE,href)+')'
        if t.name=='d-footnote':
            return ' (Footnote — '+v+') '
        if t.name=='code':
            return chr(96)+v+chr(96)
        return v

    title = clean(a.h1.text)
    chapters = {'header':['# '+title,'[Interactive original]('+BASE+')',
                 clean(a.select_one('.d-byline-container').get_text(' ',strip=True)),
                 'Static reading view. Linked figures and interactions use the live article. '
                 'Bracketed citation keys refer to sources/workspace.bib. Prompts are study data.']}
    current = chapters['header']
    for t in a.find_all(recursive=False):
        if t.name in ('h2','h3','h4'):
            slug = t.a.get('id') if t.a else None
            if t.name=='h2':
                current = chapters[slug] = []
            label = clean(t.get_text(' ',strip=True))
            if slug:
                label = '['+label+']('+BASE+'#'+slug+')'
            current.append('#'*int(t.name[1])+' '+label)
        elif t.name in ('pre','code'):
            current.append('~~~~text\n'+t.get_text().strip()+'\n~~~~')
        elif t.name=='p':
            current.append(clean(inline(t)))
        elif t.name=='ul':
            current.append('\n'.join('- '+clean(inline(li)) for li in t.find_all('li',recursive=False)))
        elif t.name=='figure':
            current.append('> [Figure '+figures[t['id']]+' at source]('+BASE+'#'+t['id']+') · '+clean(inline(t.figcaption)))
        elif t.name not in ('style','d-title','nav','br','div','hr','d-contents'):
            raise ValueError(t.name)
    return {k:'\n'.join(line.rstrip() for line in '\n\n'.join(v).splitlines()).strip()
            for k,v in chapters.items()}


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--chapter')
    cli.add_argument('--list',action='store_true')
    options = cli.parse_args()
    parts = render()
    if options.list:
        print(*parts,sep='\n')
    elif options.chapter:
        if options.chapter not in parts:
            cli.error('Unknown chapter. Use --list for names.')
        print(parts[options.chapter])
    else:
        print(*parts.values(),sep='\n\n')
