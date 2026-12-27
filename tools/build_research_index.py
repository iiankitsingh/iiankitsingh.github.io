#!/usr/bin/env python3
"""Generate the existing GitHub Pages research index from an explicit local manifest."""
from pathlib import Path
from html import escape
import argparse
import json
import re
from verify_research_snapshots import MANIFEST as SNAPSHOTS, validate as validate_snapshots

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'research' / 'projects.json'
OUT = ROOT / 'research' / 'index.html'
GITHUB = 'https://github.com/iiankitsingh/'
CANONICAL = 'https://iiankitsingh.github.io/research/'
SLUG = re.compile(r'[a-z0-9]+(?:-[a-z0-9]+)*\Z')

def nonempty(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{label} must be nonempty text')
    return value

def validate(sections):
    if not isinstance(sections,list) or not sections:
        raise ValueError('Expected a nonempty section list')
    ids=set(); projects=set()
    for section in sections:
        if not isinstance(section,dict):
            raise ValueError('Section must be an object')
        sid=nonempty(section.get('id'),'section id')
        if not SLUG.fullmatch(sid) or sid in ids or sid in {'main','research'}:
            raise ValueError('Invalid or duplicate section id')
        ids.add(sid); nonempty(section.get('title'),'section title')
        cards=section.get('projects')
        if not isinstance(cards,list) or not cards:
            raise ValueError('Section must contain one or more projects')
        for card in cards:
            if not isinstance(card,dict):
                raise ValueError('Project must be an object')
            slug=nonempty(card.get('slug'),'repository slug')
            if not SLUG.fullmatch(slug) or slug in projects:
                raise ValueError('Invalid or duplicate repository slug')
            projects.add(slug)
            for field in ('title','description','scope'):
                nonempty(card.get(field),field)
            paper=card.get('paper_path')
            if paper is not None:
                if not isinstance(paper,str) or not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*/',paper):
                    raise ValueError('Paper links must be one local research directory')
                if not (ROOT/'research'/paper/'index.html').is_file():
                    raise ValueError(f'Missing local paper: {paper}')
    return sections

def render(sections, snapshots=None):
    sections=validate(sections)
    if snapshots is None:
        snapshots=json.loads(SNAPSHOTS.read_text(encoding="utf-8"))
    pinned=validate_snapshots(snapshots,sections)
    nav=' · '.join(f'<a href="#{s["id"]}">{escape(s["title"])}</a>' for s in sections)
    parts=[]
    for section in sections:
        cards=[]
        for card in section['projects']:
            repo=GITHUB+card['slug']
            title=escape(card['title'])
            desc=escape(card['description'])
            scope=escape(card['scope'])
            snapshot=pinned[card['slug']]
            commit=snapshot['commit']
            version_url=f'{repo}/tree/{commit}'
            result_path=next(a['path'] for a in snapshot['artifacts'] if a['role']=='selected-results')
            result_url=f'{repo}/blob/{commit}/{result_path}'
            paper=(f' <a class="read" href="{escape(card["paper_path"],quote=True)}" aria-label="Read the working paper for {title}">Read the working paper →</a>'
                   if 'paper_path' in card else '')
            cards.append(f'''<article class="article-card">
<div class="label">Independent research repository</div>
<h3><a href="{repo}">{title}</a></h3>
<p>{desc}</p>
<p><strong>Scope:</strong> {scope}</p>
<a class="read" href="{repo}" aria-label="Repository and methods for {title}">Repository &amp; methods ↗</a>{paper}
<p>Recorded source snapshot: <a href="{version_url}" aria-label="Pinned source version for {title}"><code>{commit[:12]}</code> ↗</a> · <a href="{result_url}" aria-label="Selected archived results for {title}">Selected results ↗</a></p>
</article>''')
        parts.append(f'''<section aria-labelledby="{section["id"]}">
<h2 id="{section["id"]}">{escape(section["title"])}</h2>
<div class="article-list">
{chr(10).join(cards)}
</div></section>''')
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="Selected independent reproducible research and computational engineering projects by Ankit Singh. Methods, data provenance, verification and limitations.">
<title>Research | Engineering Notes · Ankit Singh</title>
<link rel="canonical" href="{CANONICAL}"><link rel="stylesheet" href="../styles.css"></head><body>
<a class="skip-link" href="#main">Skip to research projects</a>
<header class="masthead"><div class="top"><a class="brand" href="../">Engineering Notes<span> / Ankit Singh</span></a>
<nav aria-label="Primary"><a href="../">Articles</a> · <a href="https://github.com/iiankitsingh">GitHub profile ↗</a></nav></div></header>
<main id="main" class="container index"><div class="eyebrow">Independent computational research · Reproducibility</div>
<h1>Selected research projects</h1>
<p class="intro">A curated index of public repositories with methods, source attribution, reproducible code and results.</p>
<p>Researcher record: <a href="https://orcid.org/0009-0004-6707-3666" aria-label="Ankit Singh public ORCID researcher record">ORCID 0009-0004-6707-3666 ↗</a>.</p>
<p>These are independently prepared portfolio research and engineering artifacts, including work developed with automated assistance. They are not represented as peer-reviewed publications or research affiliations. Each repository documents its own assumptions, verification and limitations.</p>
<p>For version-specific references, each card links a pinned source snapshot observed on {snapshots['observed_date_ist']} (IST), rather than a moving branch. <a href="snapshots.json">Download the source-snapshot manifest (JSON)</a> or <a href="https://github.com/iiankitsingh/iiankitsingh.github.io/blob/main/research/REPRODUCIBILITY.md">read offline verification instructions ↗</a>. <a href="https://github.com/iiankitsingh/iiankitsingh.github.io/blob/main/research/REPLAY-MAP.md">Compare representative replay methods and limitations ↗</a>. The manifest checks selected code/readme/result bytes only; it is not a DOI, formal publication, complete release, or validation of conclusions.</p>
<nav aria-label="Research categories">{nav}</nav>
{chr(10).join(parts)}
</main>
<footer class="container"><span>Ankit Singh · <a href="../">Engineering Notes</a></span>
<span><a href="../privacy.html">Privacy</a> · <a href="../terms.html">Terms</a> · <a href="https://github.com/iiankitsingh/iiankitsingh.github.io">Site source ↗</a></span></footer>
</body></html>
'''

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='Verify generated page without writing')
    args=parser.parse_args()
    output=render(json.loads(MANIFEST.read_text(encoding='utf-8')))
    if args.check:
        if not OUT.exists() or OUT.read_text(encoding='utf-8')!=output:
            parser.exit(1,'Research index needs regeneration.\n')
        print('Research index matches manifest.')
    else:
        OUT.write_text(output,encoding='utf-8')
        print('Generated research/index.html.')

if __name__=='__main__':main()
