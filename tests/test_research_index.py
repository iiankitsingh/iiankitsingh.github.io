"""Offline generation, link and basic semantic structure checks (stdlib only)."""
import copy
from html.parser import HTMLParser
from pathlib import Path
import json
import sys
import unittest
from urllib.parse import urljoin, urlparse, unquote
from xml.etree import ElementTree

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from build_research_index import render,validate,MANIFEST,OUT,CANONICAL,GITHUB
from verify_research_snapshots import MANIFEST as SNAPSHOTS, validate as validate_snapshots

BASE='https://iiankitsingh.github.io/'
class Page(HTMLParser):
    def __init__(self):
        super().__init__();self.ids=[];self.links=[];self.tags=[];self.lang=None;self.canonical=[];self.article_count=0;self.description=False;self.text=[]
    def handle_starttag(self,tag,attrs):
        self.tags.append(tag); a=dict(attrs)
        if tag=='html':self.lang=a.get('lang')
        if 'id' in a:self.ids.append(a['id'])
        if tag in ('a','link') and 'href' in a:self.links.append(a['href'])
        if tag=='link' and a.get('rel')=='canonical':self.canonical.append(a.get('href'))
        if tag=='article':self.article_count+=1
        if tag=='meta' and a.get('name')=='description':self.description=bool(a.get('content'))
    def handle_data(self,s):self.text.append(s)

def page(path):
    p=Page();p.feed(path.read_text(encoding='utf-8'));return p

def local_target(path):
    relative=unquote(urlparse(path).path).lstrip('/')
    p=(ROOT/relative).resolve()
    if ROOT not in (p,*p.parents):raise AssertionError('Local link leaves site root')
    if p.is_dir():p=p/'index.html'
    return p

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sections=json.loads(MANIFEST.read_text(encoding='utf-8'))
        cls.cards=[p for s in cls.sections for p in s['projects']]
        cls.page=page(OUT)
    def test_generator_matches_saved(self):
        self.assertEqual(render(self.sections),OUT.read_text(encoding='utf-8'))
        self.assertEqual(render(self.sections),render(self.sections))
    def test_duplicate_or_invalid_manifest_rejected(self):
        a=copy.deepcopy(self.sections);a[0]['projects'].append(copy.deepcopy(a[0]['projects'][0]))
        with self.assertRaises(ValueError):validate(a)
        b=copy.deepcopy(self.sections);b[0]['projects'][0]['slug']='https://example.com'
        with self.assertRaises(ValueError):validate(b)
        c=copy.deepcopy(self.sections);c[0]['projects'][0]['paper_path']='missing-paper/'
        with self.assertRaises(ValueError):validate(c)
    def test_escaped_display(self):
        a=copy.deepcopy(self.sections);a[0]['projects'][0]['title']='A & B <sample>'
        self.assertIn('A &amp; B &lt;sample&gt;',render(a))
    def test_semantic_structure(self):
        p=self.page
        self.assertEqual(p.lang,'en');self.assertEqual(p.canonical,[CANONICAL]);self.assertTrue(p.description)
        self.assertEqual(p.tags.count('h1'),1)
        self.assertEqual(p.tags.count('main'),1)
        self.assertEqual(p.article_count,len(self.cards))
        self.assertEqual(len(p.ids),len(set(p.ids)))
        self.assertIn('#main',p.links)
        text=' '.join(p.text)
        self.assertIn('not represented as peer-reviewed publications or research affiliations',text)
        self.assertNotIn('script',p.tags)
        for section in self.sections:self.assertIn(section['id'],p.ids)
        for card in self.cards:
            self.assertIn(GITHUB+card['slug'],p.links)
            self.assertIn(card['scope'],text)
    def test_research_links_resolve_offline(self):
        p=self.page; expected={GITHUB+c['slug'] for c in self.cards}|{GITHUB.rstrip('/'),GITHUB+'iiankitsingh.github.io'}
        snapshots=validate_snapshots(json.loads(SNAPSHOTS.read_text()),self.sections)
        for slug,snapshot in snapshots.items():
            repo=GITHUB+slug;commit=snapshot['commit']
            result=next(a['path'] for a in snapshot['artifacts'] if a['role']=='selected-results')
            expected.update({f'{repo}/tree/{commit}',f'{repo}/blob/{commit}/{result}'})
        expected.add(GITHUB+'iiankitsingh.github.io/blob/main/research/REPRODUCIBILITY.md')
        expected.add(GITHUB+'iiankitsingh.github.io/blob/main/research/REPLAY-MAP.md')
        expected.add('https://orcid.org/0009-0004-6707-3666')
        ext=set()
        for ref in p.links:
            absolute=urljoin(CANONICAL,ref);u=urlparse(absolute)
            if u.netloc!='iiankitsingh.github.io':
                self.assertEqual(u.scheme,'https');ext.add(absolute);continue
            target=local_target(absolute)
            self.assertTrue(target.is_file(),f'Missing {ref}')
            if u.fragment and target.suffix=='.html':self.assertIn(u.fragment,page(target).ids)
        self.assertEqual(ext,expected)
    def test_replay_map_table_is_contiguous(self):
        # A blank line between Markdown rows breaks the single catalog table.
        lines=(ROOT/'research'/'REPLAY-MAP.md').read_text().splitlines()
        positions=[i for i,line in enumerate(lines) if line.startswith('|')]
        self.assertEqual(len(positions),8)  # header, separator and six examples
        self.assertEqual(positions,list(range(positions[0],positions[0]+len(positions))))
        self.assertTrue(all(lines[i].count('|')==4 for i in positions))
        self.assertIn('3798450bd909c81977a3e250d7b066898c9e6f3a',lines[positions[-1]])
    def test_home_navigation_and_sitemap(self):
        home=page(ROOT/'index.html')
        self.assertEqual(home.links.count('research/'),1)
        self.assertIn('research/india-construction-material-escalation/',home.links)
        for ref in home.links:
            u=urlparse(urljoin(BASE,ref))
            if u.netloc=='iiankitsingh.github.io':self.assertTrue(local_target(u.geturl()).is_file(),ref)
        tree=ElementTree.parse(ROOT/'sitemap.xml')
        urls=[el.text for el in tree.findall('.//{http://www.sitemaps.org/schemas/sitemap/0.9}loc')]
        self.assertEqual(len(urls),len(set(urls)))
        self.assertIn(CANONICAL,urls)
        for url in urls:
            self.assertEqual(urlparse(url).netloc,'iiankitsingh.github.io')
            self.assertTrue(local_target(url).is_file(),url)

if __name__=='__main__':unittest.main()
