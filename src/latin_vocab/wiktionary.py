import re
import csv
import json
import time
import argparse
from pathlib import Path
from typing import Optional, Dict, Tuple, List, Set

import requests
from bs4 import BeautifulSoup

"""wiktionary.py

Scrape Wiktionary for Latin vocabulary definitions and principal parts.
"""

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/126.0.0.0 Safari/537.36"
)

ENCLITICS = ("que", "ve", "ne")
PRONOUN_FORWARD_MAP = {
    "illi": "ille", "illī": "ille", "illum": "ille", "illam": "ille", "illud": "ille",
    "illius": "ille", "illō": "ille", "illā": "ille", "illōs": "ille", "illās": "ille",
    "illīs": "ille", "illōrum": "ille", "illārum": "ille",
    "huius": "hic", "huic": "hic", "hunc": "hic", "hanc": "hic", "hōc": "hic",
    "hāc": "hic", "hī": "hic", "hae": "hic", "haec": "hic", "hōs": "hic", "hās": "hic",
    "hīs": "hic", "hōrum": "hic", "hārum": "hic",
    "eius": "is", "eī": "is", "eum": "is", "eam": "is", "eō": "is", "eā": "is",
    "eōs": "is", "eās": "is", "ea": "is", "eīs": "is", "eōrum": "is", "eārum": "is",
    "istius": "iste", "istī": "iste", "istum": "iste", "istam": "iste", "istud": "iste",
    "istō": "iste", "istā": "iste", "istōs": "iste", "istās": "iste", "istīs": "iste",
    "cuius": "qui", "cui": "qui", "quem": "qui", "quam": "qui", "quod": "qui",
    "quō": "qui", "quā": "qui", "quōs": "qui", "quās": "qui", "quibus": "qui",
    "quōrum": "qui", "quārum": "qui"
}

MACRON_LETTERS = "A-Za-zāēīōūȳĀĒĪŌŪȲ"
CLEAN_RE = re.compile(fr"[^\w{MACRON_LETTERS}]")
MACRON_MAP = {
    'ā': 'a', 'ē': 'e', 'ī': 'i', 'ō': 'o', 'ū': 'u', 'ȳ': 'y',
    'Ā': 'A', 'Ē': 'E', 'Ī': 'I', 'Ō': 'O', 'Ū': 'U', 'Ȳ': 'Y'
}

def strip_macrons(text: str) -> str:
    for macron, plain in MACRON_MAP.items():
        text = text.replace(macron, plain)
    return text

def clean_token(token: str) -> str:
    t = CLEAN_RE.sub("", token).lower()
    for encl in ENCLITICS:
        if t.endswith(encl) and len(t) > len(encl) + 1:
            t = t[:-len(encl)]; break
    if t.endswith("cum") and len(t) > 4: t = t[:-3]
    return t

def clean_lemma_line(lemma_line: str) -> str:
    lemma_line = re.sub(r'\s+', ' ', lemma_line).strip()
    # Adjectives
    adj_match = re.search(r'(\w+)\s*\(\s*feminine\s+(\w+)\s*,\s*neuter\s+(\w+)', lemma_line)
    if adj_match: return f"{adj_match.group(1)}, {adj_match.group(2)}, {adj_match.group(3)}"
    # Verbs
    verb_match = re.search(r'(\w+)\s*\(\s*present infinitive\s+(\w+)\s*,\s*perfect\s+(\w+)\s*,\s*supine\s+(\w+)', lemma_line)
    if verb_match: return f"{verb_match.group(1)}, {verb_match.group(2)}, {verb_match.group(3)}, {verb_match.group(4)}"
    # Nouns
    noun_match = re.search(r'(\w+)\s+([fmn])\s*\(\s*genitive\s+(\w+)', lemma_line)
    if noun_match: return f"{noun_match.group(1)}, {noun_match.group(3)} {noun_match.group(2)}."
    # Chained/Simple fallback
    lemma_line = re.sub(r'\s*\([^)]*\)', '', lemma_line)
    return re.sub(r'\s+', ' ', lemma_line).strip()

def clean_definition(definition: str) -> str:
    definition = re.sub(r'(?i)synonyms?:.*|\[[^\]]*\]|\([^)]*\d[^)]*\)|"[^"]+"', '', definition)
    definition = re.sub(r'\s*[—―]\s*.*', '', definition).strip()
    if any(kw in definition.lower() for kw in ['inflection of', 'form of', 'nominative', 'genitive']):
        return ""
    parts = [p.strip() for p in definition.split(',')]
    cleaned = []
    for p in parts:
        if len(p) >= 2 and not any(kw in p.lower() for kw in ['nominative', 'genitive', 'dative']):
            cleaned.append(p)
    return ', '.join(cleaned[:4])

def fetch_wiktionary_html(word: str) -> Optional[str]:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    def _get(w: str):
        try:
            r = session.get(f"https://en.wiktionary.org/wiki/{w}", timeout=10)
            if r.status_code == 200 and 'id="Latin"' in r.text: return r.text
        except: pass
        return None
    res = _get(word)
    if not res: res = _get(strip_macrons(word))
    return res

def extract_lemma_and_defs(html: str, query_word: Optional[str] = None) -> Optional[Tuple[str, str]]:
    soup = BeautifulSoup(html, "html.parser")
    latin_h2 = soup.find("h2", id="Latin") or soup.find("h2", string="Latin")
    if not latin_h2: return None
    
    # Simple extraction: find first <p> with <strong> and subsequent <ol>
    current = latin_h2.find_next(["p", "ol", "h2", "h3"])
    lemma_line, glosses = None, []
    while current and current.name not in ["h2"]:
        if current.name == "p" and current.find("strong"):
            lemma_line = current.get_text(" ", strip=True)
        elif current.name == "ol" and lemma_line:
            for li in current.find_all("li", recursive=False):
                g = clean_definition(li.get_text(" ", strip=True))
                if g: glosses.append(g)
                if len(glosses) >= 3: break
            if glosses: return (lemma_line, ", ".join(glosses))
        current = current.find_next(["p", "ol", "h2", "h3"])
    return None

def load_core_list(csv_path: Path) -> Set[str]:
    core = set()
    try:
        with csv_path.open(newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                if row:
                    for part in row[0].split(','):
                        for v in part.split():
                            v = v.strip(' "').lower()
                            if v: core.add(v); core.add(strip_macrons(v))
    except: pass
    return core

def build_vocab(poem_path: Path, core_csv: Path) -> Dict[str, str]:
    core_set = load_core_list(core_csv)
    cache, vocab = {}, {}
    with poem_path.open(encoding="utf-8") as f:
        lines = f.readlines()
    
    all_tokens = set()
    for line in lines:
        for t in re.findall(fr"[{MACRON_LETTERS}]+", line):
            c = clean_token(t)
            if c: all_tokens.add(c)
    
    print(f"Looking up {len(all_tokens)} words...")
    for i, token in enumerate(all_tokens, 1):
        if token in cache: continue
        print(f"({i}/{len(all_tokens)}) {token}")
        html = fetch_wiktionary_html(token)
        cache[token] = extract_lemma_and_defs(html, token) if html else None
        time.sleep(0.3)
        
    for i, line in enumerate(lines, 1):
        entries, seen = [], set()
        for t in re.findall(fr"[{MACRON_LETTERS}]+", line):
            c = clean_token(t)
            res = cache.get(c)
            if not res: continue
            l_line, defn = res
            l_clean = clean_lemma_line(l_line)
            head = strip_macrons(l_clean.split(',')[0].strip().lower())
            if head in core_set or l_clean in seen: continue
            seen.add(l_clean); entries.append(f"{l_clean}: {defn}")
        if entries: vocab[str(i)] = "\n".join(entries)
    return vocab

def main():
    p = argparse.ArgumentParser()
    p.add_argument("poem"); p.add_argument("corecsv"); p.add_argument("output")
    args = p.parse_args()
    v = build_vocab(Path(args.poem), Path(args.corecsv))
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(v, f, indent=2, ensure_ascii=False)

if __name__ == "__main__": main()
