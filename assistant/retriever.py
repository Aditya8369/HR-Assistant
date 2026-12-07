"""Section-based handbook parser and BM25 retriever."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "doing", "done", "for", "from", "get",
    "gets", "got", "had", "has", "have", "having", "he", "her", "here", "hers",
    "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "just",
    "may", "me", "might", "more", "most", "much", "must", "my", "need", "no",
    "not", "of", "on", "or", "our", "out", "over", "per", "shall", "she",
    "should", "so", "some", "such", "take", "tell", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "those", "to",
    "too", "under", "up", "us", "use", "used", "using", "very", "was", "we",
    "were", "what", "when", "where", "which", "while", "who", "whom", "why",
    "will", "with", "would", "you", "your", "yours",
    # Common generic HR question words that shouldn't drive false positives alone
    "company", "employee", "employees", "tarangini", "handbook", "policy",
    "policies", "rule", "rules", "work", "many", "long", "much", "give",
    "given", "receive", "allowed", "allow", "often", "usually", "normally",
    "typically", "currently", "actually", "exactly", "roughly", "frequently",
})

# Domain synonyms for query expansion (paraphrases -> handbook terms)
SYNONYMS: dict[str, list[str]] = {
    "wfh": ["work", "home", "hybrid"],
    "home": ["hybrid", "home"],
    "remote": ["work", "home", "hybrid", "remotely"],
    "telecommute": ["work", "home", "hybrid"],
    "memory": ["memory", "gb", "laptop"],
    "ram": ["memory", "gb", "laptop"],
    "vacation": ["earned", "leave"],
    "pto": ["earned", "leave"],
    "ill": ["sick", "leave", "illness", "medical"],
    "illness": ["sick", "leave", "medical"],
    "doctor": ["medical", "certificate", "sick"],
    "quit": ["resign", "resignation", "notice", "period"],
    "resign": ["resign", "resignation", "notice", "period"],
    "resigning": ["resign", "resignation", "notice", "period"],
    "leaving": ["notice", "period", "settlement", "leaving"],
    "payday": ["salary", "payment", "paid"],
    "paycheck": ["salary", "payslip", "payment"],
    "lodging": ["hotel", "limit", "travel"],
    "accommodation": ["hotel", "stay", "travel"],
    "food": ["daily", "allowance", "meal"],
    "meals": ["daily", "allowance", "meal"],
    "mom": ["parent", "parents"],
    "dad": ["parent", "parents"],
    "mother": ["parent", "parents"],
    "father": ["parent", "parents"],
    "fired": ["ends", "employment", "notice", "disciplinary"],
    "terminated": ["ends", "employment", "notice", "disciplinary"],
    "marriage": ["marriage", "wedding"],
    "wedding": ["marriage", "leave"],
    "baby": ["maternity", "paternity", "child", "birth"],
    "pregnant": ["maternity", "pregnancy"],
    "pregnancy": ["maternity", "pregnant"],
    "cab": ["cab", "taxi", "transport"],
    "bike": ["two-wheeler", "vehicle"],
    "scooter": ["two-wheeler", "vehicle"],
    "car": ["own", "car", "vehicle"],
    "reimburse": ["claim", "reimbursed", "allowance", "expense"],
    "reimbursement": ["claim", "reimbursed", "allowance", "expense"],
    "expense": ["claim", "allowance", "expense", "receipt"],
    "bonus": ["bonus", "referral", "joining", "award"],
    "increment": ["performance", "review", "salary"],
    "appraisal": ["performance", "review"],
    "wifi": ["internet", "network", "wi-fi"],
    "broadband": ["internet", "allowance"],
    "overtime": ["weekend", "compensatory", "shift"],
    "weekend": ["weekend", "compensatory", "weekly"],
    "holiday": ["holiday", "holidays"],
    "holidays": ["holiday", "holidays"],
}


def normalize_numbers(text: str) -> str:
    """Normalize currency and Indian/Western comma-separated numbers: '₹3,00,000' -> '300000'."""
    text = text.replace("₹", " ")
    return re.sub(r"(?<=\d),(?=\d)", "", text)


def stem_token(tok: str) -> str:
    """Lightweight, deterministic suffix stripping for English HR terms."""
    if len(tok) <= 3:
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("ing") and len(tok) > 5:
        base = tok[:-3]
        if base.endswith(("at", "iv", "iz")):
            return base + "e"
        return base
    if tok.endswith("ed") and len(tok) > 4:
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith(("ss", "us", "is")) and len(tok) > 3:
        return tok[:-1]
    return tok


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenize text into normalized, lightly stemmed lowercase tokens."""
    cleaned = normalize_numbers(text.lower())
    raw = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", cleaned)
    tokens: list[str] = []
    for tok in raw:
        if remove_stopwords and tok in STOPWORDS:
            continue
        stemmed = stem_token(tok)
        if remove_stopwords and stemmed in STOPWORDS:
            continue
        tokens.append(stemmed)
    return tokens


@dataclass
class Table:
    headers: list[str]
    rows: list[list[str]]


@dataclass
class Section:
    number: str
    title: str
    full_title: str
    chapter: str
    body: str
    tables: list[Table] = field(default_factory=list)
    is_superseded: bool = False
    tokens: list[str] = field(default_factory=list)
    title_tokens: list[str] = field(default_factory=list)
    raw_tokens_set: frozenset[str] = field(default_factory=frozenset)


def _parse_tables(body: str) -> list[Table]:
    """Extract Markdown tables from a section body."""
    tables: list[Table] = []
    lines = body.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|") and line.endswith("|"):
            block: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i].strip())
                i += 1
            if len(block) >= 3 and re.match(r"^\|[\s\-:|]+\|$", block[1]):
                headers = [c.strip() for c in block[0].strip("|").split("|")]
                rows = [
                    [c.strip() for c in r.strip("|").split("|")]
                    for r in block[2:]
                ]
                tables.append(Table(headers=headers, rows=rows))
        else:
            i += 1
    return tables


def parse_handbook(text: str) -> tuple[list[Section], dict[str, str]]:
    """Parse handbook markdown into Section objects and Appendix B abbreviations."""
    sections: list[Section] = []
    abbreviations: dict[str, str] = {}

    current_chapter = ""
    current_num = ""
    current_title = ""
    current_lines: list[str] = []
    in_appendix_a = False

    def flush() -> None:
        if not current_num:
            return
        body = "\n".join(current_lines).strip()
        full_title = f"{current_num} {current_title}".strip()
        is_sup = in_appendix_a or current_num.startswith("A.")
        tables = _parse_tables(body)
        title_toks = tokenize(current_title)
        chap_toks = tokenize(current_chapter)
        body_toks = tokenize(body)
        # Weight title tokens 2x and chapter tokens 1x for BM25
        weighted_tokens = title_toks * 2 + chap_toks + body_toks
        raw_set = frozenset(tokenize(f"{full_title} {current_chapter} {body}", remove_stopwords=False))
        sections.append(
            Section(
                number=current_num,
                title=current_title,
                full_title=full_title,
                chapter=current_chapter,
                body=body,
                tables=tables,
                is_superseded=is_sup,
                tokens=weighted_tokens,
                title_tokens=title_toks,
                raw_tokens_set=raw_set,
            )
        )

    for line in text.splitlines():
        if line.startswith("## "):
            flush()
            current_num = ""
            current_title = ""
            current_lines = []
            chap = line[3:].strip()
            current_chapter = chap
            in_appendix_a = chap.lower().startswith("appendix a")
        elif line.startswith("### "):
            flush()
            current_lines = []
            heading = line[4:].strip()
            m = re.match(r"^([A-Z]\.\d+|\d+\.\d+)\s+(.+)$", heading)
            if m:
                current_num = m.group(1)
                current_title = m.group(2).strip()
            else:
                current_num = ""
                current_title = heading
        else:
            if current_num:
                current_lines.append(line)

    flush()

    # Parse Appendix B abbreviations if present
    for sec in sections:
        if sec.number.startswith("B."):
            for line in sec.body.splitlines():
                m = re.match(r"^-\s+([A-Za-z0-9&]+)\s*:\s*([^.(]+)", line.strip())
                if m:
                    abbr = m.group(1).strip().lower()
                    expansion = m.group(2).strip().lower()
                    abbreviations[abbr] = expansion

    return sections, abbreviations


class BM25Index:
    """Okapi BM25 index over active (non-superseded) handbook sections."""

    def __init__(self, sections: list[Section], abbreviations: dict[str, str], k1: float = 1.5, b: float = 0.4) -> None:
        self.sections = [s for s in sections if not s.is_superseded]
        self.abbreviations = abbreviations
        self.k1 = k1
        self.b = b

        self.doc_freqs: Counter[str] = Counter()
        self.doc_term_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []

        for sec in self.sections:
            tf = Counter(sec.tokens)
            self.doc_term_freqs.append(tf)
            self.doc_lens.append(len(sec.tokens))
            for term in tf:
                self.doc_freqs[term] += 1

        self.n_docs = len(self.sections)
        self.avg_dl = sum(self.doc_lens) / self.n_docs if self.n_docs else 1.0

    def idf(self, term: str) -> float:
        df = self.doc_freqs.get(term, 0)
        return math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def expand_query(self, question: str) -> tuple[list[str], list[str]]:
        """Return (core_tokens, expanded_tokens) from the question."""
        raw_lower = normalize_numbers(question.lower())
        raw_words = re.findall(r"[a-z0-9&]+(?:-[a-z0-9]+)*", raw_lower)

        core_tokens = tokenize(question, remove_stopwords=True)
        expanded: list[str] = list(core_tokens)

        # Expand abbreviations from Appendix B
        for w in raw_words:
            if w in self.abbreviations:
                expanded.extend(tokenize(self.abbreviations[w], remove_stopwords=True))

        # Expand domain synonyms
        for tok in list(core_tokens) + raw_words:
            if tok in SYNONYMS:
                for syn in SYNONYMS[tok]:
                    s = stem_token(syn)
                    if s not in STOPWORDS:
                        expanded.append(s)

        # Deduplicate while preserving order
        seen: set[str] = set()
        unique_expanded: list[str] = []
        for t in expanded:
            if t not in seen:
                seen.add(t)
                unique_expanded.append(t)

        return core_tokens, unique_expanded

    def search(self, question: str, top_k: int = 5) -> list[tuple[Section, float]]:
        """Return top_k (Section, score) pairs sorted by descending BM25 score."""
        core_tokens, query_tokens = self.expand_query(question)
        if not query_tokens or not self.sections:
            return []

        scores: list[tuple[Section, float]] = []
        core_set = set(core_tokens)

        for i, sec in enumerate(self.sections):
            tf_map = self.doc_term_freqs[i]
            dl = self.doc_lens[i] or 1
            score = 0.0
            for term in query_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self.idf(term)
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avg_dl)
                weight = 1.3 if term in core_set else 0.7
                if self.doc_freqs.get(term, 0) <= 2 and term in core_set:
                    weight *= 1.6
                    score += 5.0
                score += weight * idf * (tf * (self.k1 + 1.0)) / denom

            # Title precision bonus: reward sections whose title tokens match the query
            if sec.title_tokens:
                title_hits = len(set(sec.title_tokens) & set(query_tokens))
                score += 2.0 * (title_hits / len(sec.title_tokens))

            # Exact phrase boost in title + body (normalizing hyphens)
            q_lower = question.lower().replace("-", " ")
            body_norm = sec.body.lower().replace("-", " ")
            if sec.title.lower() in q_lower:
                score += 6.0
            if "work from home" in q_lower and "work from home" in body_norm:
                score += 2.0 * min(body_norm.count("work from home"), 3)

            if score > 0:
                scores.append((sec, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def has_sufficient_grounding(self, question: str, top_sections: list[Section]) -> bool:
        """Check whether the handbook actually covers the distinctive concepts in the question."""
        if not top_sections:
            return False

        core_tokens, expanded_tokens = self.expand_query(question)
        if not core_tokens:
            return False

        # Combine raw token sets of top 2 sections
        combined_tokens: set[str] = set()
        for sec in top_sections[:2]:
            combined_tokens.update(sec.raw_tokens_set)

        # Check how many core (non-stopword) tokens or their synonyms appear in the top sections
        matched_core = 0
        unmatched_rare_tokens = 0
        for tok in core_tokens:
            syns = [stem_token(s) for s in SYNONYMS.get(tok, [])]
            if tok in combined_tokens or any(s in combined_tokens for s in syns):
                matched_core += 1
            else:
                # Token not in top sections; check if it's completely absent from the entire handbook
                if self.doc_freqs.get(tok, 0) == 0 and not any(self.doc_freqs.get(s, 0) > 0 for s in syns):
                    unmatched_rare_tokens += 1

        if matched_core == 0:
            return False

        # If more than half of core tokens are completely unknown to the handbook,
        # the question is likely asking about something not in the handbook (e.g., "gym", "free bus railway station").
        if unmatched_rare_tokens >= 2 and matched_core <= unmatched_rare_tokens:
            return False
        if len(core_tokens) <= 3 and unmatched_rare_tokens >= 1:
            return False
        if unmatched_rare_tokens >= 1 and re.match(r"^(is there|are there|do we|does the|does tarangini|can i bring|can we bring)\b", question.lower()):
            return False

        # Also check total matched IDF mass vs total core IDF mass
        matched_ratio = matched_core / len(core_tokens)
        if matched_ratio < 0.35 and matched_core < 2:
            return False

        return True
