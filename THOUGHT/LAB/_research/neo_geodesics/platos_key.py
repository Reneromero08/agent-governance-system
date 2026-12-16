"""Reconstruct Plato's Key offline from the publisher HTML. Never execute page scripts."""
import gzip
import re
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree
from bs4 import BeautifulSoup, NavigableString

HERE = Path(__file__).resolve().parent
URL = 'https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key'
SOURCE = '6fffcee2647a85760f0fc0aa687a5b0c5170e692ba6bbc72bc2948511e44b155'
MATH = {'μA,μB': r'\mu_A,\mu_B', 'Z~A,Z~B': r'\widetilde Z_A,\widetilde Z_B',
        'R': 'R', 's': 's'}
EQUATION = r"""$$
\begin{aligned}
\widehat z_B &= \mu_B + s R(z_A - \mu_A), \\
R &= UV^\top, \qquad \widetilde Z_B\widetilde Z_A^\top = U\Sigma V^\top,\\
s &= \frac{\|\widetilde Z_B\|_F}{\|\widetilde Z_A\|_F}.
\end{aligned}
$$"""


def plain(s):
    return ' '.join(s.split())


def inline(node):
    if isinstance(node, NavigableString):
        return str(node)
    if 'katex' in node.get('class', []):
        return '$'+MATH[node.text.replace('\u200b','')]+'$'
    content = ''.join(map(inline, node.children))
    if node.name == 'a':
        return '['+content+']('+node['href']+')'
    if node.name in ('em','strong'):
        mark = '*' if node.name == 'em' else '**'
        return mark+content+mark
    if node.name == 'sub':
        return '<sub>'+content+'</sub>'
    if node.name == 'span' and 'num' in node.get('class', []):
        return content+' '
    if node.name not in ('h2','p','li','figcaption','span'):
        raise ValueError(node.name)
    return content


def edition():
    data = gzip.decompress((HERE/'sources/platos-key.html.gz').read_bytes())
    assert sha256(data).hexdigest() == SOURCE
    html = data.decode('utf-8')
    doc = BeautifulSoup(html, 'html.parser')
    body = doc.select_one('h2#transfer').parent
    charts = iter(re.findall(r'<svg viewBox="0 0 330 2[89]0".*?</svg>',html,re.S))
    out = ['# '+doc.h1.text, plain(inline(doc.h1.find_next_sibling('p'))),
           f"[Stanford Hazy Research]({URL}) · {doc.h1.find_previous_sibling('p').text}",
           '> Lab edition. [Original HTML](sources/platos-key.html.gz) · [NEO comparison](PLATOS_KEY.md). '
           'Animation captions include all steps. Chart labels and hover text follow the article. '
           'The equation was transcribed from the publisher’s math and accessibility description.']
    appendix = []
    files = {}
    for node in body.find_all(recursive=False):
        tag = node.name
        if tag in ('style','link','script'):
            continue
        if tag == 'p':
            out.append(plain(inline(node)))
        elif tag == 'h2':
            out.append(f'<a id="{node["id"]}"></a>\n\n## '+plain(inline(node)))
        elif tag in ('ul','ol'):
            out.append('\n'.join((f'{i}. ' if tag=='ol' else '- ')+plain(inline(t))
                       for i,t in enumerate(node.find_all('li',recursive=False),1)))
        elif tag == 'div' and 'cover' in node['class']:
            assert node.img['src']=='/static/posts/2026-11-25-platos-key/hero.png'
            out.append('!['+node.img['alt']+'](figures/platos-key-cover.png)')
        elif tag == 'div' and 'eqrow' in node['class']:
            assert 'Z-tilde B divided by that of Z-tilde A' in node['aria-label']
            out.append(EQUATION)
        elif tag == 'figure':
            n = int(node.figcaption.strong.text.split()[1].strip('.'))
            out.append(f'<a id="{node["id"]}"></a>\n\n'+plain(inline(node.figcaption)))
            steps = node.select('.anim-cap p')
            if steps:
                assert len(steps)==3
                out.append('\n'.join(f'> {i}. '+plain(inline(p)) for i,p in enumerate(steps,1)))
                appendix.append(f"### Figure {n} · animation description\n\n"+node.svg['aria-label'])
                continue
            for part,svg in zip('ab',node.select('svg'),strict=True):
                name = f'figures/platos-key-{n}{part}.svg'
                raw = next(charts).replace('<svg ', '<svg xmlns="http://www.w3.org/2000/svg" ',1)
                tree = ElementTree.fromstring(raw)
                assert tree.attrib['aria-label']==svg['aria-label']
                assert all(x.tag.split('}')[-1] in ('svg','text','tspan','title','line','rect',
                           'circle','polygon','polyline') for x in tree.iter())
                files[name] = (raw+'\n').encode()
                out.append(f'![Figure {n}{part}]({name})')
                appendix.extend([f'### Figure {n}{part}',svg['aria-label'],
                    ' · '.join(t.get_text(' ',strip=True) for t in svg.select('text')),
                    '\n'.join('- '+t.text for t in svg.select('title'))])
        else:
            raise ValueError(str(node)[:128])
    assert next(charts,None) is None and len(files)==4
    out.extend(['---','## Publisher figure descriptions and chart data',
                '> Figure 5 uses Interstellar in the steps and Nice in its accessibility label. '
                'Both examples are preserved as published.'])
    text = '\n\n'.join(out+appendix)+'\n'
    assert len(body.select('figure svg title'))==111
    assert all(t.text in text for t in body.select('figure svg title'))
    assert all(a['href'] in text for a in body.select('a[href]'))
    files['PLATOS_KEY_PAPER.md'] = text.encode()
    return files


if __name__=='__main__':
    for name,data in edition().items():
        if not (HERE/name).exists():
            with (HERE/name).open('xb') as output:
                output.write(data)
        assert (HERE/name).read_bytes()==data,name
        print(name,len(data))
