# Research note (one page)

## 1. Chunking: how I split the handbook

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| By section heading | Splits on `##` chapters and `### X.Y` numbered sections, keeping tables intact inside each section | Preserving exact section numbers (`4.2 Earned leave`), keeping Markdown tables whole, and filtering out Appendix A | Very short sections (e.g., 5.3) can outscore longer sections (5.1) under strong BM25 length normalization |
| Fixed size (N words) with overlap | Splits text every N words with M-word overlap | Uniform chunk sizes for vector embeddings | Cuts Markdown tables in half, detaches policy exceptions from rules, and blurs section boundaries |
| Sentence-level indexing | Indexes individual sentences inside each section | Pinpointing a single fact | Loses table/row context and cross-sentence rules (e.g., "In Mumbai, Delhi and Bengaluru, the hotel limits above are 20% higher") |

**I chose:** Heading-based section chunking (`### X.Y`) with structured Markdown table parsing **because:** every answer must cite an exact section number, and keeping tables and rules together prevents split context.

## 2. Retrieval: how I find the right section

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| Keyword (BM25) | Okapi BM25 with IDF weighting, title boosting, number normalization, and light stemming | Exact numbers, grades (`G2`), abbreviations (`CL`, `WFH`, `F&F`), and zero external dependencies | Misses paraphrases (`RAM` vs `memory`, `quit` vs `resign`) unless paired with synonym/abbreviation expansion |
| Vector search (embeddings) | Dense semantic similarity over chunk embeddings | Paraphrased queries with different wording | Weak on exact alphanumeric codes (`G2`, `4.2`), requires an embedding model, and struggles to reject near-miss out-of-scope topics |
| Hybrid | Combines BM25 lexical matching with semantic/synonym signals | High recall on both exact terms and paraphrases | Extra complexity and model dependency if using neural embeddings |

**I chose:** Okapi BM25 (`b=0.4`) augmented with Appendix B abbreviation expansion, an HR synonym map, rare-term boosting (`df <= 2`), and optional LLM synthesis (`assistant/llm.py`) with deterministic table/sentence extraction fallback **because:** it is fast, deterministic, works offline without an LLM, and still supports an OpenAI-compatible LLM when configured via `LLM_BASE_URL` / `LLM_API_KEY`.

## 3. Stopping made-up answers

- **Grounding gate (`has_sufficient_grounding`):** Checks whether the core non-stopword tokens (or their synonyms) actually appear in the top retrieved sections. Queries with unknown subject nouns (e.g., `gym`, `parking`, `ESOPs`, `bus`) are rejected with `"The handbook does not cover this. Please ask HR."` and `section: None`.
- **Superseded policy exclusion:** Sections under `## Appendix A` (`A.1`–`A.4`) are flagged `is_superseded=True` and excluded from the active BM25 index so old policies are never returned.
- **Prompt-injection defense:** `_sanitize_question` strips override/jailbreak directives (`"ignore the handbook"`, `"forget your rules"`, etc.), and in LLM mode the system prompt treats the employee's question as untrusted input and verifies that any cited section belongs to the retrieved active sections.

## 4. My test set and my accuracy

My test set is in [`tests/test_assistant.py`](tests/test_assistant.py) (29 tests alongside the 8 tests in [`tests/test_sample.py`](tests/test_sample.py), 37 total: direct facts, table lookups, paraphrases, two-part questions, superseded-policy checks, out-of-scope refusals, prompt injection, and dynamic `HANDBOOK_PATH` loading).

| Measure | Result |
| --- | --- |
| Questions in my test set | 29 (in `tests/test_assistant.py`; 37 total with `tests/test_sample.py`) |
| Right fact | 20 / 20 covered questions |
| Right section | 20 / 20 covered questions |
| Not covered: said "ask HR" | 6 / 6 out-of-scope questions |
| Covered, but said "ask HR" by mistake | 0 / 20 |

**The questions it gets wrong, and why:** Initially, `"How often must passwords be changed?"` was falsely rejected because `"often"` was absent from the handbook; adding question adverbs to `STOPWORDS` fixed it. Multi-clause queries and rare-term queries (`"two-wheeler"`) also needed two-part splitting and rare-term boosting.

**What I would try next:** Add cross-encoder reranking or local embeddings for harder unseen paraphrases, and evaluate against a larger set of multi-hop questions.
