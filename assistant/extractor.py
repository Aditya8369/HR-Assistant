"""Deterministic, table-aware extractive answerer for handbook sections."""
from __future__ import annotations

import re

from .retriever import BM25Index, Section, Table, stem_token, tokenize

QUANTITATIVE_RE = re.compile(
    r"\b(how many|how much|how long|what is the|limit|maximum|minimum|percent|rate|allowance|fee|cost|days|hours|months|years|date|when)\b",
    re.I,
)


def _split_sentences(text: str) -> list[str]:
    """Split section text into clean sentences/bullet items without breaking on decimals or tables."""
    sentences: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("|"):
            continue
        # Strip markdown list prefix
        line = re.sub(r"^(?:[-*]|\d+\.)\s+", "", line)
        # Split on sentence-ending punctuation followed by space and uppercase/digit
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9₹])", line)
        for p in parts:
            p = p.strip()
            if p:
                sentences.append(p)
    return sentences


def _extract_from_table(question: str, table: Table, expanded_tokens: list[str]) -> str | None:
    """If the question targets a specific row (or column) in a Markdown table, extract a concise fact."""
    q_toks = set(expanded_tokens)
    q_lower = question.lower()

    best_row: list[str] | None = None
    best_row_score = 0.0

    for row in table.rows:
        row_text = " ".join(row)
        row_toks = set(tokenize(row_text, remove_stopwords=False))
        overlap = len(q_toks & row_toks)
        # Boost exact code match like G1, G2, G3, G4
        for cell in row:
            for code in re.findall(r"\b[gG][1-4]\b", cell):
                if code.lower() in q_lower:
                    overlap += 3
        if overlap > best_row_score:
            best_row_score = overlap
            best_row = row

    if not best_row or best_row_score < 1:
        return None

    # Check if a specific column is also targeted
    best_col_idx: int | None = None
    best_col_score = 0
    for idx, header in enumerate(table.headers):
        h_toks = set(tokenize(header, remove_stopwords=True))
        col_overlap = len(q_toks & h_toks)
        if col_overlap > best_col_score:
            best_col_score = col_overlap
            best_col_idx = idx

    if best_col_idx is not None and best_col_score >= 1:
        label = best_row[0]
        if len(best_row) > 1 and best_col_idx != 1 and "grade" in table.headers[0].lower():
            label = f"{best_row[0]} ({best_row[1]})"
        return f"{table.headers[best_col_idx]} for {label}: {best_row[best_col_idx]}."

    pairs = [f"{h}: {v}" for h, v in zip(table.headers, best_row)]
    return "; ".join(pairs) + "."


def _score_sentence(
    sentence: str,
    core_tokens: set[str],
    expanded_tokens: set[str],
    index: BM25Index,
    is_quant: bool,
) -> float:
    """Score a candidate sentence for relevance to the question."""
    s_toks = set(tokenize(sentence, remove_stopwords=False))
    score = 0.0
    for tok in expanded_tokens:
        if tok in s_toks:
            idf = index.idf(tok) if tok in index.doc_freqs else 1.0
            score += idf * (1.5 if tok in core_tokens else 0.7)

    # Penalize "Example:" sentences unless they are the only match
    if sentence.lower().startswith("example:"):
        score *= 0.45

    # Boost sentences with numbers/currency when the question asks for a quantity/date
    if is_quant and re.search(r"\d", sentence):
        score += 1.2

    return score


def extract_answer(question: str, results: list[tuple[Section, float]], index: BM25Index) -> dict:
    """Extract a concise, grounded answer (< 800 chars) from top retrieved sections."""
    if not results:
        return {"answer": "The handbook does not cover this. Please ask HR.", "section": None}

    top_sections = [sec for sec, _ in results]
    if not index.has_sufficient_grounding(question, top_sections):
        return {"answer": "The handbook does not cover this. Please ask HR.", "section": None}

    core_list, expanded_list = index.expand_query(question)
    core_set = set(core_list)
    expanded_set = set(expanded_list)
    is_quant = bool(QUANTITATIVE_RE.search(question))

    primary_sec = results[0][0]
    parts: list[str] = []

    # 1. Check tables in primary section first
    for table in primary_sec.tables:
        table_ans = _extract_from_table(question, table, expanded_list)
        if table_ans:
            parts.append(table_ans)
            break

    # 2. Score sentences in primary section
    sentences = _split_sentences(primary_sec.body)
    scored = [
        (s, _score_sentence(s, core_set, expanded_set, index, is_quant))
        for s in sentences
    ]
    scored.sort(key=lambda x: x[1], reverse=True)

    if not parts and scored:
        best_sent, best_score = scored[0]
        if best_score > 0:
            parts.append(best_sent)
            # Add supporting sentences if they add relevant info and fit concisely
            if len(scored) > 1 and scored[1][1] > best_score * 0.35 and len(best_sent) < 350:
                parts.append(scored[1][0])
        else:
            # Fallback to first non-example sentence of the section
            for s in sentences:
                if not s.lower().startswith("example:"):
                    parts.append(s)
                    break

    # 3. Handle two-part questions: if second section scores close to first and covers uncovered core tokens
    if len(results) > 1 and (" and " in question.lower() or "?" in question[:-1]):
        sec2, score2 = results[1]
        score1 = results[0][1]
        if score2 >= score1 * 0.65 and sec2.number != primary_sec.number:
            uncovered = [
                t for t in core_set
                if t not in primary_sec.raw_tokens_set and t in sec2.raw_tokens_set
            ]
            if uncovered:
                sec2_ans = None
                for table in sec2.tables:
                    sec2_ans = _extract_from_table(question, table, uncovered)
                    if sec2_ans:
                        break
                if not sec2_ans:
                    s2_list = _split_sentences(sec2.body)
                    s2_scored = [
                        (s, _score_sentence(s, set(uncovered), set(uncovered), index, is_quant))
                        for s in s2_list
                    ]
                    s2_scored.sort(key=lambda x: x[1], reverse=True)
                    if s2_scored and s2_scored[0][1] > 0:
                        sec2_ans = s2_scored[0][0]
                if sec2_ans and sec2_ans not in parts:
                    parts.append(sec2_ans)

    answer_text = " ".join(parts).strip()
    if not answer_text:
        return {"answer": "The handbook does not cover this. Please ask HR.", "section": None}

    if len(answer_text) > 780:
        answer_text = answer_text[:777].rsplit(" ", 1)[0].rstrip(",;") + "..."

    return {"answer": answer_text, "section": primary_sec.full_title}
