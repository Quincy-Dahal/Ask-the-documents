# Ask the Documents - Tavor Trail Gear

A lightweight multilingual (English & Hebrew) RAG service built with **FastAPI** and the **Google Gemini API (free tier)** that answers shopper questions strictly from Tavor Trail Gear's help-centre documents and cites the exact source passages.

## Setup and run

Prerequisites: Python 3.10+ and a free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add your GEMINI_API_KEY inside .env
uvicorn app.main:app --reload
```

In a second terminal, call `POST /ask`:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How much does standard delivery cost?"}'
```

### Run the evaluation script (Stretch item a)

With the server running (or pass `--in-process` to run without starting `uvicorn`):

```bash
python eval.py
```

Run the offline unit tests at any time (no API key required):

```bash
pytest
```

## Design

- **Embedding model (`gemini-embedding-001` via `google-genai`)**: Chosen because it is available on the free Gemini API tier, requires zero GPU or heavy local PyTorch weights on a laptop, and maps English and Hebrew into a shared multilingual vector space. Using asymmetric `task_type` values (`RETRIEVAL_DOCUMENT` for chunks, `RETRIEVAL_QUERY` for customer questions) improves cross-lingual retrieval (for example, an English query about zipper replacement matching the Hebrew repair-lab price list in `he_03_repair_lab.md`).
- **Vector store (Exact cosine similarity in NumPy + disk cache)**: The 12 help-centre documents split into 100 focused chunks (64 to 540 characters each). At this scale, exact cosine similarity via a normalized NumPy matrix dot product runs in under 1 ms, guarantees 100% recall with zero approximate-nearest-neighbor error, and avoids native database dependency issues across operating systems. Embeddings are cached in `.cache/` keyed by a SHA-256 fingerprint of the corpus and model name, so restarts are instant and automatically rebuild if any document changes.
- **LLM (`gemini-3.5-flash-lite` with Structured Outputs)**: Chosen for strong English and Hebrew fluency, low latency (~1.2s per request), and free-tier availability. Setting `temperature=0.0` with a Pydantic `response_schema` (`answer`, `answerable`, `used_source_indices`) guarantees valid JSON matching the API contract and enforces grounded abstention (`answerable: false`, `sources: []`) when the passages do not contain the requested fact.
- **Chunking strategy (Markdown heading-aware with breadcrumbs)**: Every document is cleanly structured with `#`, `##`, and `###` headings. Splitting on headings keeps tables and policy bullet lists intact, while prepending the full heading path (`# Document Title > ## Section > ### Subsection`) to each chunk disambiguates generic headings—for example, both `he_03_repair_lab.md` and `he_04_gear_rental.md` have a `## מחירון` ("Price list") section. A paragraph/character fallback with 150-character overlap handles any section exceeding 1,200 characters.

## Results

Evaluation run via `python eval.py` (**Answerable accuracy: 6/6**, **Source doc hit@5: 6/6**, **Source doc hit@1: 6/6**). A row counts as correct only if the `answerable` flag is right, the expected source document is cited, and every key figure from `expected_answer` (prices, days, times) appears in the answer; side notes in brackets are ignored:

| ID | Lang | Question | System Answer | Source Doc | Correct? |
|---|---|---|---|---|---|
| q1 | en | How much does standard delivery cost, and from what order value is it free? | Standard delivery inside Israel costs 25 NIS and is free for orders above 349 NIS. | `en_02_shipping_policy.md` | Yes |
| q2 | en | I am a Summit Club member. How many days do I have to return an item? | As a Summit Club member, you have a 30-day return window to return an item for a refund. | `en_03_returns_and_refunds.md` | Yes |
| q3 | he | מה שעות הפתיחה של הסניף בבאר שבע ביום שלישי? | שעות הפתיחה של הסניף בבאר שבע בימים ראשון עד חמישי (כולל יום שלישי) הן 9:30 עד 19:00. | `he_01_branches_and_pickup.md` | Yes |
| q4 | he | כמה עולה להשכיר אוהל זוגי ליום, ומה תקופת ההשכרה המינימלית? | השכרת אוהל זוגי עולה 60 ₪ ליום, ותקופת ההשכרה המינימלית היא 2 ימים. | `he_04_gear_rental.md` | Yes |
| q5 | en | How much does it cost to replace a zipper at the repair lab? | It costs 90 NIS to replace a zipper at the repair lab. | `he_03_repair_lab.md` | Yes |
| q6 | en | What is the purchase price of the Ridgeline Aravah 2 tent? | I am sorry, but the store documents do not contain the purchase price of the Ridgeline Aravah 2 tent. | — | Yes |

## Decision log

1. **Heading-breadcrumb chunking over fixed-size windows:** Instead of slicing documents every N characters, I split on Markdown headings (`#`, `##`, `###`) and prepended the parent heading path to every chunk. That kept price tables and policy bullet lists whole and prevented the two Hebrew `## מחירון` (price list) sections from losing whether they belonged to the repair lab or gear rental.
2. **Single-key Gemini stack with disk-cached NumPy search:** Using `gemini-embedding-001` and `gemini-3.5-flash-lite` keeps setup to one free API key and avoids downloading multi-gigabyte local models on a CPU-only laptop. With 100 chunks, an exact NumPy dot product with a SHA-256 disk cache is faster, simpler, and more portable than running a separate vector database.
3. **Structured JSON output for grounded abstention:** Returning a Pydantic schema (`answer`, `answerable`, `used_source_indices`) at `temperature=0.0` lets the model decide whether the retrieved chunks actually answer the question rather than just matching keywords—critical for `q6`, where the Ridgeline Aravah 2 tent is described in `en_06_tent_care_guide.md` without a purchase price.
4. **One thing I tried that did not work:** I initially configured `gemini-2.5-flash` as the default LLM, which returned a `404 NOT_FOUND` error on a new free-tier API key because that model had been retired for new users. Switching the default to `gemini-3.5-flash-lite` (while keeping `LLM_MODEL` configurable via `.env`) fixed it immediately and got 6/6 on the evaluation suite.

## Limitations

- **Corpus scale:** The in-memory NumPy index is ideal for hundreds or a few thousand chunks, but for tens of thousands of documents or multi-tenant Shopify stores I would swap `VectorStore` for a persistent vector database (such as `pgvector` or Qdrant).
- **Hybrid search & reranking:** Pure dense retrieval works well on semantic and cross-lingual queries, but adding BM25 lexical search (Reciprocal Rank Fusion) and a multilingual cross-encoder reranker would improve exact SKU, model-name, and policy-code lookups.
- **Evaluation coverage:** `eval.py` checks the `answerable` flag, the cited source document and the key figures in each answer. It does not judge wording or completeness beyond those figures; an LLM-as-judge rubric and a larger unseen test set would cover that.
- **Rate limits:** Gemini calls retry 429/5xx errors with exponential backoff, and `/ask` returns `503` with `Retry-After` if the API is still unavailable. Under sustained burst traffic, a response cache for repeated questions and a request queue would help further.

## Time spent

~5 hours