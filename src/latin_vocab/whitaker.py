import re
import csv
import json
import time
import argparse
import threading
import concurrent.futures
from pathlib import Path
from typing import Optional, Dict, Tuple, List, Set, NamedTuple, Callable

import requests
from bs4 import BeautifulSoup

# Relative import for standalone package
try:
    from .morphology import LatinMorphologyAnalyzer
except ImportError:
    # Fallback for direct script execution
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from morphology import LatinMorphologyAnalyzer

"""whitaker.py

Create a vocabulary JSON for a Latin poem using Whitaker's Words Online
at https://latin-words.com/. This provides more consistent and reliable 
morphological analysis.
"""

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/126.0.0.0 Safari/537.36"
)

ENCLITICS = ("que", "ve", "ne")  # and, or, enclitic question

# Pronoun forward mapping - maps inflected forms to their base lemmas
PRONOUN_FORWARD_MAP = {
    # ille, illa, illud forms
    "illi": "ille", "illī": "ille", "illum": "ille", "illam": "ille", "illud": "ille",
    "illius": "ille", "illō": "ille", "illā": "ille", "illōs": "ille", "illās": "ille",
    "illīs": "ille", "illōrum": "ille", "illārum": "ille",
    # hic, haec, hoc forms
    "huius": "hic", "huic": "hic", "hunc": "hic", "hanc": "hic", "hōc": "hic",
    "hāc": "hic", "hī": "hic", "hae": "hic", "haec": "hic", "hōs": "hic", "hās": "hic",
    "hīs": "hic", "hōrum": "hic", "hārum": "hic",
    # is, ea, id forms
    "eius": "is", "eī": "is", "eum": "is", "eam": "is", "eō": "is", "eā": "is",
    "eōs": "is", "eās": "is", "ea": "is", "eīs": "is", "eōrum": "is", "eārum": "is",
    # iste, ista, istud forms
    "istius": "iste", "istī": "iste", "istum": "iste", "istam": "iste", "istud": "iste",
    "istō": "iste", "istā": "iste", "istōs": "iste", "istās": "iste", "istīs": "iste",
    # qui, quae, quod forms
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
    """Remove macrons from Latin text."""
    for macron, plain in MACRON_MAP.items():
        text = text.replace(macron, plain)
    return text

def clean_token(token: str) -> str:
    """Lower-cases, strips punctuation/digits, removes enclitics & *cum*."""
    t = CLEAN_RE.sub("", token).lower()
    for encl in ENCLITICS:
        if t.endswith(encl) and len(t) > len(encl) + 1:
            t = t[:-len(encl)]
            break
    if t.endswith("cum") and len(t) > 4:
        t = t[:-3]
    return t

class WhitakerEntry(NamedTuple):
    """Represents a parsed entry from Whitaker's Words."""
    lemma_head: str
    pos: str
    gender: Optional[str]
    glosses: List[str]
    is_inflection_only: bool

class WhitakerClient:
    """Client for fetching HTML from Whitaker's Words Online."""
    BASE_URL = "https://latin-words.com"
    LOOKUP_URL = f"{BASE_URL}/cgi-bin/translate.cgi"

    def __init__(self, user_agent: str = USER_AGENT):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": user_agent,
            "Accept": "application/json, text/plain, */*",
            "Referer": self.BASE_URL + "/"
        })

    def fetch_word_analysis(self, word: str, retry_without_macrons: bool = True) -> Optional[str]:
        def _lookup(w: str) -> Optional[str]:
            try:
                params = {"query": w}
                resp = self.session.get(self.LOOKUP_URL, params=params, timeout=10)
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get("status") == "ok":
                        return data.get("message", "")
            except (requests.exceptions.RequestException, ValueError):
                pass
            return None

        result = _lookup(word)
        if result: return result
        if retry_without_macrons:
            stripped = strip_macrons(word)
            if stripped != word:
                result = _lookup(stripped)
                if result: return result
        return None

class WhitakerParser:
    """Parser for Whitaker's Words plain text output."""
    POS_MAP = {
        'N': 'Noun', 'V': 'Verb', 'ADJ': 'Adjective', 'ADV': 'Adverb',
        'PRON': 'Pronoun', 'PREP': 'Preposition', 'CONJ': 'Conjunction',
        'INTERJ': 'Interjection', 'NUM': 'Numeral', 'PART': 'Participle'
    }
    GENDER_MAP = { 'M': 'm.', 'F': 'f.', 'N': 'n.', 'C': 'm./f.' }

    def __init__(self):
        self.entry_pattern = re.compile(r'^([A-Z]+)\s+([A-Z]+(?:\s+[A-Z]+)*)\s+(.+)$', re.MULTILINE)
        self.principal_parts_pattern = re.compile(r'([a-z]+),\s*([a-z]+),\s*([a-z]+),\s*([a-z]+)')
        self.gloss_pattern = re.compile(r'\|([^|]+)\|')

    def parse_text(self, text: str, query_word: Optional[str] = None) -> List[WhitakerEntry]:
        if not text or not text.strip(): return []
        raw_entries = self._split_entries(text)
        parsed_entries = []
        for raw_entry in raw_entries:
            entry = self._parse_single_entry(raw_entry.strip(), query_word)
            if entry: parsed_entries.append(entry)
        return parsed_entries

    def _split_entries(self, text: str) -> List[str]:
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        if '\n\n' in text or '\n \n' in text:
            entries = re.split(r'\n\s*\n', text.strip())
            entries = [entry for entry in entries if entry.strip()]
            if len(entries) > 1: return entries
        
        entries = []
        current_entry = []
        for line in lines:
            lemma_header_pattern = r'^[a-zāēīōūȳ\.0-9\(\)ii]+\s+[A-Z]{2,}'
            morphological_pattern = r'^[a-zāēīōūȳ\.]+\s+[A-Z]\s+\d'
            pos_code_pattern = r'^[a-zāēīōūȳ]+\s+[A-Z]+\s+\[.*\]'
            has_principal_parts = (
                ',' in line and
                any(pos in line.upper() for pos in ['N ', 'V ', 'ADJ ', 'ADV ', 'PRON ']) and
                not line.endswith(';') and
                not any(word in line.lower() for word in ['like', 'love', 'with', 'have'])
            )
            if ((re.match(lemma_header_pattern, line) or re.match(morphological_pattern, line) or
                 re.match(pos_code_pattern, line) or has_principal_parts)
                and not line.startswith('*')):
                if current_entry: entries.append('\n'.join(current_entry))
                current_entry = [line]
            else:
                if current_entry: current_entry.append(line)
        if current_entry: entries.append('\n'.join(current_entry))
        return entries if entries else [text.strip()]

    def _parse_single_entry(self, entry_text: str, query_word: Optional[str] = None) -> Optional[WhitakerEntry]:
        lines = [line.strip() for line in entry_text.split('\n') if line.strip()]
        if not lines: return None
        is_tackon_entry = any('TACKON' in line.upper() for line in lines)
        lemma_line, tackon_definition, lemma_head, pos, gender = None, None, None, None, None
        
        for line in lines:
            if is_tackon_entry:
                if 'TACKON' in line.upper() and 'with' in line.lower():
                    tackon_definition = line
                    lemma_head = query_word if query_word else "enclitic"
                    pos = "Enclitic"
                    break
                elif any(p in line for p in ['N', 'V', 'ADJ', 'ADV']) and lemma_line is None:
                    lemma_line = line
            else:
                has_pos = any(p in line for p in ['N', 'V', 'ADJ', 'ADV'])
                has_pp = ',' in line
                if has_pos and has_pp:
                    lemma_line = line
                    break
                elif has_pos and lemma_line is None:
                    lemma_line = line
        
        processing_line = tackon_definition if tackon_definition else lemma_line
        if not processing_line: return None
        
        if not (is_tackon_entry and tackon_definition):
            pos_pattern = r'\s+(N|V|ADJ|ADV|PRON|PREP|CONJ|INTERJ|NUM|PART)\b'
            pos_match = re.search(pos_pattern, processing_line)
            if pos_match:
                lemma_head = processing_line[:pos_match.start()].strip()
            else:
                bracket_match = re.search(r'\s*\[', processing_line)
                lemma_head = processing_line[:bracket_match.start()].strip() if bracket_match else processing_line.split()[0]
            lemma_head = re.sub(r'\.+', '', lemma_head).strip()
            if ',' not in lemma_head and len(lemma_head.split()) > 1:
                lemma_head = lemma_head.split()[0]
            if pos_match:
                pos_abbrev = pos_match.group(1)
                pos = self.POS_MAP.get(pos_abbrev, pos_abbrev)
            gender_match = re.search(r'\bN\s*\([^)]+\)\s*([MFCN])\b', processing_line)
            if gender_match:
                gender = self.GENDER_MAP.get(gender_match.group(1))
            else:
                gender_match = re.search(r'(?<=\))\s*([MFC])\b', processing_line)
                if gender_match: gender = self.GENDER_MAP.get(gender_match.group(1))
        
        glosses = []
        if is_tackon_entry and tackon_definition:
            combined_match = re.search(r'TACKON\s+([^;]+)', tackon_definition, re.IGNORECASE)
            if combined_match: glosses.append(combined_match.group(1).strip())
            example_match = re.search(r'\[([^]]+)\]', tackon_definition)
            if example_match: glosses.append(example_match.group(1).strip())
        else:
            for line in lines:
                line = line.strip()
                if line == processing_line: continue
                if lemma_head and lemma_head in line:
                    if re.search(r'\b[A-Z]{3,}\b', line) or re.search(r'\[.*\]', line): continue
                skip_patterns = [r'\bXXX\b', r'\bNOM\b', r'\bGEN\b', r'\bDAT\b', r'\bACC\b', r'\bABL\b', r'\bVOC\b', r'\bPRES\b', r'\bIMPF\b', r'\bFUT\b', r'\bIND\b', r'\bSUBJ\b', r'\bACT\b', r'\bPASS\b', r'\bINF\b', r'\bPERF\b', r'\bPLUP\b', r'\bSUPER\b', r'\bCOMP\b', r'\bTACKON\b']
                should_skip, morphological_indicators = False, 0
                for pattern in skip_patterns:
                    if re.search(pattern, line.upper()): morphological_indicators += 1
                if morphological_indicators > 0:
                    content_words = re.findall(r'\b[a-z]{4,}\b', line.lower())
                    total_words = len(line.split())
                    if (len(line.strip()) < 15) or (morphological_indicators >= total_words and len(line.strip()) < 50) or (morphological_indicators >= 3 and len(content_words) <= morphological_indicators):
                        should_skip = True
                if should_skip or re.match(r'^[a-zāēīōūȳ]+\s+[A-Z]\s+\d', line) or len(line) < 5: continue
                if line and not line.startswith('*'):
                    cleaned = re.sub(r'^\s*[,;\.\s]*', '', line)
                    cleaned = re.sub(r'[,;\.\s]*$', '', cleaned)
                    cleaned = re.sub(r'\bTACKON\b', '', cleaned, flags=re.IGNORECASE)
                    cleaned = re.sub(r'=>\s*[a-zA-Z]*', '', cleaned)
                    if re.search(r'\[[^\]]+\]', cleaned):
                        cleaned = re.sub(r'\[([^\]]*)\]', lambda m: '' if len(m.group(1)) < 15 and not re.search(r'[a-zA-Z]{3,}', m.group(1)) else m.group(0), cleaned)
                    cleaned = re.sub(r'\s{2,}', ' ', cleaned).strip()
                    if cleaned and len(cleaned) > 3: glosses.append(cleaned)
        
        glosses = glosses[:4] if glosses else ["[No gloss available]"]
        is_inflection_only = any(phrase in entry_text.lower() for phrase in ['inflection', 'form of', 'case of', 'declension', 'conjugation'])
        if (glosses == ["[No gloss available]"] or not glosses) and re.search(r'\b(NOM|GEN|DAT|ACC|ABL|VOC|PRES|IMPF|FUT|IND|SUBJ|ACT|PASS|INF|PERF|PLUP|SUPER|COMP)\b', entry_text):
            is_inflection_only = True
        return WhitakerEntry(lemma_head=lemma_head, pos=pos, gender=gender, glosses=glosses, is_inflection_only=is_inflection_only)

class ParallelWhitakerCacheService:
    def __init__(self, max_workers: int = 3):
        self.max_workers = max_workers
        self.client, self.parser = WhitakerClient(), WhitakerParser()
        self.rate_limit_tokens, self.last_request_time = 5, 0
        self.cache_lock = threading.Lock()

    def _respect_rate_limit(self):
        with self.cache_lock:
            current_time = time.time()
            time_since_last = current_time - self.last_request_time
            min_interval = 1.0 / self.rate_limit_tokens
            if time_since_last < min_interval: time.sleep(min_interval - time_since_last)
            self.last_request_time = time.time()

    def lookup_word(self, word: str) -> Optional[Tuple[str, str]]:
        self._respect_rate_limit()
        text = self.client.fetch_word_analysis(word)
        if text:
            entries = self.parser.parse_text(text, word)
            best_entry = select_best_whitaker_entry(entries, word, debug=False)
            if best_entry: return format_whitaker_entry(best_entry)
        return None

    def batch_lookup(self, words: List[str], progress_callback: Optional[Callable[[int, str], None]] = None) -> Dict[str, Optional[Tuple[str, str]]]:
        results = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_word = {executor.submit(self.lookup_word, word): word for word in words}
            for i, future in enumerate(concurrent.futures.as_completed(future_to_word)):
                word = future_to_word[future]
                try:
                    results[word] = future.result()
                    if progress_callback: progress_callback((i + 1) * 100 // len(words), f"Processed: {word}")
                except Exception as exc:
                    print(f"Error processing {word}: {exc}"); results[word] = None
        return results

class WhitakerBatchProcessor:
    def __init__(self, cache_service: ParallelWhitakerCacheService, batch_size: int = 10):
        self.cache_service, self.batch_size = cache_service, batch_size
        self.common_patterns = {
            'high_priority': ['are', 'ere', 'ire', 'isse', 'us', 'a', 'um', 'is', 'es', 'ae', 'i', 'orum', 'arum'],
            'medium_priority': ['or', 'tio', 'sio', 'tas', 'tud', 'men', 'tor']
        }

    def _calculate_word_priority(self, word: str) -> int:
        w_l, p = word.lower(), 0
        for pat in self.common_patterns['high_priority']:
            if w_l.endswith(pat): p += 10; break
        for pat in self.common_patterns['medium_priority']:
            if w_l.endswith(pat): p += 5; break
        if len(word) <= 4: p += 3
        elif len(word) <= 6: p += 1
        if any(c in word for c in 'āēīōūȳ'): p += 2
        return p

    def estimate_processing_time(self, words: List[str]) -> float:
        if not words: return 0.0
        total_words = len(words)
        parallel_efficiency = min(self.cache_service.max_workers, total_words) / max(1, total_words)
        return total_words * 0.6 * (1 - parallel_efficiency * 0.7)

    def process_words_in_batches(self, words: List[str], progress_callback: Optional[Callable[[int, str], None]] = None) -> Dict[str, Optional[Tuple[str, str]]]:
        word_priorities = sorted([(w, self._calculate_word_priority(w)) for w in words], key=lambda x: x[1], reverse=True)
        results, total_processed = {}, 0
        for i in range(0, len(word_priorities), self.batch_size):
            batch_words = [w for w, _ in word_priorities[i:i + self.batch_size]]
            if progress_callback:
                progress_callback(total_processed * 100 // len(words), f"Batch {i+1}-{min(i+self.batch_size, len(word_priorities))} of {len(words)}")
            results.update(self.cache_service.batch_lookup(batch_words, progress_callback))
            total_processed += len(batch_words)
        return results

def clean_whitaker_definition(glosses: List[str]) -> str:
    if not glosses: return ""
    cleaned_glosses = []
    for gloss in glosses:
        gloss = re.sub(r'\[[^\]]+\]', '', gloss).strip()
        gloss = re.sub(r'[;.,]$', '', gloss)
        if len(gloss) < 3: continue
        gloss = re.sub(r'\bTACKON\b', '', gloss, flags=re.IGNORECASE)
        gloss = re.sub(r'=>\s*[a-zA-Z]*', '', gloss)
        gloss = re.sub(r'\s{2,}', ' ', gloss).strip()
        if len(gloss) < 3: continue
        if gloss and not gloss[0].isupper(): gloss = gloss[0].lower() + gloss[1:]
        cleaned_glosses.append(gloss)
    unique, seen = [], set()
    for g in cleaned_glosses:
        if g.lower() not in seen: unique.append(g); seen.add(g.lower())
    return ', '.join(unique[:4])

def format_whitaker_entry(entry: WhitakerEntry) -> Tuple[str, str]:
    lemma_head = entry.lemma_head
    if entry.pos == 'Noun' and entry.gender:
        if ',' in lemma_head:
            parts = lemma_head.split(',', 1)
            lemma_head = f"{parts[0].strip()}, {parts[1].strip()} {entry.gender}"
        else: lemma_head = f"{lemma_head} {entry.gender}"
    if entry.pos == 'Adjective':
        if ('issimus' in lemma_head and '-a -um' in lemma_head) or ('ior -or -us' in lemma_head):
            parts = lemma_head.split(',')
            positive_parts = []
            for part in parts:
                part = part.strip()
                if not any(x in part for x in ['ior', 'issimus', '-or', '-us', '-a -um']): positive_parts.append(part)
                elif any(x in part for x in ['ior', 'issimus', '-or', '-us']): break
            if len(positive_parts) >= 2:
                unique_parts = []
                for part in positive_parts:
                    if part not in unique_parts: unique_parts.append(part)
                lemma_head = f"{unique_parts[0]}, {unique_parts[1]}" if len(unique_parts) >= 2 else unique_parts[0]
            elif len(positive_parts) == 1:
                lemma_head = "par, paris" if positive_parts[0] == 'par' else positive_parts[0]
        elif ',' not in lemma_head and lemma_head.endswith('is'):
            lemma_head = f"{lemma_head[:-2]}us, {lemma_head}"
        elif not any(x in lemma_head for x in ['ior', 'issimus']) and '-a -um' in lemma_head:
            m = re.match(r'^([A-Za-zāēīōūȳ]+)\s*-\s*a\s*-\s*um\b', lemma_head)
            if m and m.group(1).endswith('us'):
                base = m.group(1)
                lemma_head = f"{base}, {base[:-2]}a, {base[:-2]}um"
            else:
                m2 = re.match(r'^([A-Za-zāēīōūȳ]+),\s*([A-Za-zāēīōūȳ]+)\s*-\s*um\b', lemma_head)
                if m2 and m2.group(1).endswith('us'): lemma_head = f"{m2.group(1)}, {m2.group(2)}, {m2.group(1)[:-2]}um"
    m3 = re.match(r'^([A-Za-zāēīōūȳ]+)\s*-\s*or\s*-\s*us\b', lemma_head)
    if m3:
        comp = m3.group(1)
        neut = comp[:-3] + 'ius' if comp.endswith('ior') else comp + 'us'
        lemma_head = f"{comp}, {comp}, {neut}"
    if entry.pos == 'Numeral' and ' -ae o, secundus' in lemma_head: lemma_head = lemma_head.split()[0]
    full_pattern = re.match(r'^(.+),\s*(.+),\s*(.+),\s*(.+)\s*-\s*a\s*-\s*um\b', lemma_head)
    if full_pattern:
        pos, comp = full_pattern.group(1).strip(), full_pattern.group(4).strip()
        lemma_head = f"{pos}, {comp}, {comp}, {comp[:-2]}a"
    return lemma_head, clean_whitaker_definition(entry.glosses)

def load_core_list(csv_path: Path) -> Set[str]:
    core: Set[str] = set()
    try:
        with csv_path.open(newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                if row and row[0].strip():
                    entry = row[0].strip().strip('"')
                    for part in entry.split(','):
                        for variant in part.split():
                            v = variant.strip(' "').lower()
                            if v:
                                core.add(v); core.add(strip_macrons(v))
                                for encl in ENCLITICS:
                                    if v.endswith(encl) and len(v) > len(encl) + 1:
                                        base = v[:-len(encl)]; core.add(base); core.add(strip_macrons(base))
    except FileNotFoundError: return set()
    return core

def build_vocab_whitaker(poem_path: Path, core_csv: Path, debug: bool = False, debug_core: bool = False) -> Dict[str, str]:
    core_set = load_core_list(core_csv)
    cache_service = ParallelWhitakerCacheService(max_workers=3)
    batch_processor = WhitakerBatchProcessor(cache_service, batch_size=10)
    all_tokens = set()
    with poem_path.open(encoding="utf-8") as f:
        for line in f:
            for token in re.findall(fr"[{MACRON_LETTERS}]+", line):
                cleaned = clean_token(token)
                if cleaned:
                    if strip_macrons(cleaned.lower()) in PRONOUN_FORWARD_MAP:
                        if strip_macrons(PRONOUN_FORWARD_MAP[strip_macrons(cleaned.lower())].lower()) in core_set: continue
                    all_tokens.add(cleaned)
    results = batch_processor.process_words_in_batches(list(all_tokens)) if len(all_tokens) > 20 else cache_service.batch_lookup(list(all_tokens))
    vocab = {}
    with poem_path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            entries, seen = [], set()
            for token in re.findall(fr"[{MACRON_LETTERS}]+", line):
                cleaned = clean_token(token)
                if not cleaned: continue
                if strip_macrons(cleaned.lower()) in PRONOUN_FORWARD_MAP:
                    if strip_macrons(PRONOUN_FORWARD_MAP[strip_macrons(cleaned.lower())].lower()) in core_set: continue
                res = results.get(cleaned)
                if not res: continue
                lemma_line, definition = res
                first_head = strip_macrons(lemma_line.split(",", 1)[0].strip().lower())
                if first_head in core_set or strip_macrons(cleaned) in core_set or lemma_line in seen: continue
                seen.add(lemma_line); entries.append(f"{lemma_line}: {definition}")
            if entries: vocab[str(lineno)] = "\n".join(entries)
    return vocab

def select_best_whitaker_entry(entries: List[WhitakerEntry], query_word: str, debug: bool = False) -> Optional[WhitakerEntry]:
    if not entries: return None
    morphological_hints = {}
    try:
        analyzer = LatinMorphologyAnalyzer()
        morphological_hints = analyzer.get_morphological_hints(query_word)
    except: pass
    pos_priority = {'Noun': 0, 'Adjective': 1, 'Verb': 2, 'Participle': 2, 'Pronoun': 3, 'Adverb': 4, 'Preposition': 5, 'Conjunction': 6, 'Interjection': 9, 'Numeral': 7}
    query_stripped, best_entry, best_score = strip_macrons(query_word.lower()), None, -1
    for entry in entries:
        if entry.is_inflection_only: continue
        lemma_stripped = strip_macrons(entry.lemma_head.split(',')[0].strip().lower())
        l_score = 100 if lemma_stripped == query_stripped else 50 if query_stripped in lemma_stripped else check_inflectional_match(query_stripped, lemma_stripped)
        if l_score == 0:
            l_parts = [strip_macrons(p.strip().lower()) for p in entry.lemma_head.split(',')]
            if not any(query_stripped in p for p in l_parts): l_score = 25 if is_potential_inflection(query_stripped, lemma_stripped) else -20 if entry.pos == 'Noun' else -50
        pos_score = pos_priority.get(entry.pos, 99)
        m_bonus = 0
        if morphological_hints:
            likel = morphological_hints.get(entry.pos, 0.1)
            m_bonus = int((likel-0.6)*250) if likel > 0.6 else int((likel-0.2)*250) if likel < 0.2 else 0
            if likel >= 0.8: m_bonus += 50
        def_bonus = 80 if any(g and g != "[No gloss available]" for g in entry.glosses) else -200
        score = l_score + def_bonus + m_bonus + (100 - pos_score)
        if score > best_score: best_score, best_entry = score, entry
    return best_entry

def check_inflectional_match(query: str, lemma: str) -> int:
    if lemma.endswith('us') and query.endswith(('o', 'um')): return 75 if lemma[:-2] == query[:-1] or lemma[:-2] == query[:-2] else 0
    if lemma.endswith('i') and query.endswith(('is', 'orum', 'arum')): return 70 if lemma[:-1] == query[:-2] or lemma[:-1] == query[:-4] else 0
    if lemma.endswith('a') and query.endswith('am'): return 70 if lemma[:-1] == query[:-2] else 0
    if lemma.endswith('ae') and query.endswith(('as', 'arum')): return 70 if lemma[:-2] == query[:-2] or lemma[:-2] == query[:-4] else 0
    if lemma.endswith('us') and query.endswith('i'): return 65 if lemma[:-2] == query[:-1] else 0
    return 0

def is_potential_inflection(query: str, lemma: str) -> bool:
    q_s, l_s = query, lemma
    ends = ['us', 'a', 'um', 'i', 'ae', 'arum', 'is', 'o', 'am', 'os', 'as', 'orum']
    for e in ends:
        if query.endswith(e) and len(query) > len(e)+1: q_s = query[:-len(e)]; break
    for e in ends:
        if lemma.endswith(e) and len(lemma) > len(e)+1: l_s = lemma[:-len(e)]; break
    return q_s == l_s or q_s in l_s or l_s in q_s if (len(q_s)>3 and len(l_s)>3) else q_s == l_s

def main():
    parser = argparse.ArgumentParser(description="Generate vocab JSON for a Latin poem using Whitaker's Words.")
    parser.add_argument("poem", help="Plain-text poem file")
    parser.add_argument("corecsv", help="CSV file of core Latin lemmas")
    parser.add_argument("output", help="Output JSON file path")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    vocab = build_vocab_whitaker(Path(args.poem), Path(args.corecsv), args.debug)
    with Path(args.output).open("w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)
    print(f"Wrote {len(vocab)} lines of vocab to {args.output}")

if __name__ == "__main__": main()
