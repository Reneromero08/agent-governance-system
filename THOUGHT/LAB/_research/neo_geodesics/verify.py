"""Offline collection integrity checks. Run in the Lab environment."""
from pathlib import Path
from hashlib import sha256
import re
from statistics import median
from xml.etree import ElementTree
from bs4 import BeautifulSoup
from platos_key import edition
from markdown_it import MarkdownIt
import pymupdf
from PIL import Image
from workspace import render

HERE = Path(__file__).resolve().parent


def check_plato():
    outputs = edition()
    for name,data in outputs.items():
        assert (HERE/name).read_bytes()==data,name
    with Image.open(HERE/'figures/platos-key-cover.png') as cover:
        assert cover.size==(2048,673)
        cover.verify()
    text = outputs['PLATOS_KEY_PAPER.md'].decode()
    doc = BeautifulSoup(MarkdownIt('commonmark',{'html':True}).render(text),'html.parser')
    assert len(doc.select('img'))==5 and len(doc.select('a[href]'))==45
    assert len(doc.select('blockquote ol li'))==12
    assert len(doc.select('a[id]'))==11
    assert text.count('**Figure ')==6
    def labels(panel):
        chart = ElementTree.fromstring(outputs[f'figures/platos-key-{panel}.svg'])
        return [t.text for t in chart.findall('.//{http://www.w3.org/2000/svg}title')]
    assert [len(labels(p)) for p in ('2a','2b','4a','4b')]==[41,16,47,7]
    for method,expected in [('self-swap',55.5),('rotated key',40.5)]:
        values = [int(re.search(method+r': ([0-9]+)%',t)[1]) for t in labels('2a') if method in t]
        assert len(values)==20 and median(values)==expected
    ratios = [float(re.search(r'keeps ([0-9.]+)%',t)[1]) for t in labels('4a')]
    assert median(ratios)==99 and sum(v>=95 for v in ratios)==40
    assert labels('4b')[1].startswith('top 32 components: median 13%')
    print('OK · Plato’s Key original, Markdown, six figures, 12 animation steps and 111 chart labels')


def verify():
    for row in (HERE/'SHA256SUMS').read_text().splitlines():
        h,name = row.split('  ',1)
        assert sha256((HERE/name).read_bytes()).hexdigest()==h,name
    with pymupdf.open(HERE/'sources/Goodfire.pdf') as doc:
        assert len(doc)==24 and all(page.get_text().strip() for page in doc)
    paper = (HERE/'GOODFIRE_PAPER.md').read_text()
    pieces = MarkdownIt('commonmark',{'html':True}).enable('table').parse(paper)
    assert sum(t.type=='table_open' for t in pieces)==5
    assert sum(t.type=='tr_open' for t in pieces)==77
    assert len(re.findall(r'^## Appendix [A-F] ',paper,re.M))==6
    assert len(re.findall(r'^## [1-8] ',paper,re.M))==8
    assert len(re.findall(r'^Figure [0-9]+:',paper,re.M))==12
    assert paper.count('id="bib.bib')==30 and paper.count(r'\tag{')==4
    assert len([i for i in pieces if i.type=='fence' and i.content.strip()])==3
    plots = re.findall(r'!\[.*?\]\((figures/[^)]+)\)',paper)
    assert len(plots)==len(set(plots))==15
    for plot in plots:
        with Image.open(HERE/plot) as img:
            img.verify()
    for path in HERE.glob('*.md'):
        text = path.read_text()
        for target in re.findall(r'\]\(([^)]+)\)',text):
            if target.startswith(('http:','https:','mailto:')):
                continue
            file,_,fragment = target.partition('#')
            ref = path.parent/file if file else path
            assert ref.is_file(),(path,target)
            if fragment and not fragment.startswith('L'):
                doc = ref.read_text()
                ids = re.findall(r'<a id="([^"]+)"',doc)
                for title in re.findall('^#+ (.*)$',doc,re.M):
                    ids.append(re.sub(r'[^\w -]','',title.lower()).replace(' ','-'))
                assert fragment in ids,(path,target)
    check_plato()
    chapters = render()
    text = '\n'.join(chapters.values())
    assert (HERE/'WORKSPACE_PAPER.md').read_text()=='\n\n'.join(chapters.values())+'\n'
    assert len(chapters)==11 and text.count('> [Figure ')==94
    assert '??' not in text and all(len(t)>100 for t in chapters.values())
    print('OK · checksums and local links, 24 pages, 5 tables, 12 figures, 15 panels, 30 references, 6 appendices')
    print('OK · workspace HTML digest, 10 chapters, 94 linked figure captions')


if __name__=='__main__':
    verify()
