# Ask the Documents - Tavor Trail Gear

A lightweight multilingual (English & Hebrew) RAG service built with **FastAPI** and the **Google Gemini API (free tier)** that answers shopper questions strictly from Tavor Trail Gear's help-centre documents and cites the exact source passages.

## Setup and run

Prerequisites: Python 3.10+ and a free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

```bash
python -m venv .venv && source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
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

Run the 10 offline unit tests at any time (no API key or network required; the Gemini embedder and LLM are replaced by deterministic fakes):

```bash
pytest
```

## Design

- **Embedding model (`gemini-embedding-001` via `google-genai`)**: Chosen because it is available on the free Gemini API tier, requires zero GPU or heavy local PyTorch weights on a laptop, and maps English and Hebrew into a shared multilingual vector space. Using asymmetric `task_type` values (`RETRIEVAL_DOCUMENT` for chunks, `RETRIEVAL_QUERY` for customer questions) improves cross-lingual retrieval (for example, an English query about zipper replacement matching the Hebrew repair-lab price list in `he_03_repair_lab.md`).
- **Vector store (Exact cosine similarity in NumPy + disk cache)**: The 12 help-centre documents split into 100 focused chunks (64 to 540 characters each). At this scale, exact cosine similarity via a normalized NumPy matrix dot product runs in under 1 ms, guarantees 100% recall with zero approximate-nearest-neighbor error, and avoids native database dependency issues across operating systems. Embeddings are cached in `.cache/` keyed by a SHA-256 fingerprint of the corpus and model name, so restarts are instant and automatically rebuild if any document changes.
- **LLM (`gemini-3.5-flash-lite` with Structured Outputs)**: Chosen for strong English and Hebrew fluency, low latency (about 1.5 to 3 seconds per request in my runs), and free-tier availability. Setting `temperature=0.0` with a Pydantic `response_schema` (`answer`, `answerable`, `used_source_indices`) guarantees valid JSON matching the API contract and enforces grounded abstention (`answerable: false`, `sources: []`) when the passages do not contain the requested fact.
- **Chunking strategy (Markdown heading-aware with breadcrumbs)**: Every document is cleanly structured with `#`, `##`, and `###` headings. Splitting on headings keeps tables and policy bullet lists intact, while prepending the full heading path (`# Document Title > ## Section > ### Subsection`) to each chunk disambiguates generic headings. For example, both `he_03_repair_lab.md` and `he_04_gear_rental.md` have a `## מחירון` ("Price list") section. A paragraph/character fallback with 150-character overlap handles any section exceeding 1,200 characters.
- **Reliability and configuration**: Every Gemini call goes through a small retry helper (`app/retry.py`) that retries HTTP 429 and 5xx errors with exponential backoff and jitter, and fails fast on errors such as 404 that a retry cannot fix. If the API is still unavailable, `/ask` returns `503` with a `Retry-After` header; any other failure is logged server-side and returns a generic `500` without leaking internals. Model defaults live in one place (`app/config.py`), and the `documents/`, `.cache/` and `.env` paths resolve from the project root, so the service behaves the same whichever folder it is started from.

## Results

Evaluation run via `python eval.py` (**Answerable accuracy: 6/6**, **Source doc hit@5: 6/6**, **Source doc hit@1: 6/6**, **Answer content: 6/6**). A row counts as correct only if the `answerable` flag is right, the expected source document is cited, and every key figure from `expected_answer` (prices, days, times) appears in the answer; side notes in brackets are ignored:

| ID | Lang | Question | System Answer | Source Doc | Correct? |
|---|---|---|---|---|---|
| q1 | en | How much does standard delivery cost, and from what order value is it free? | Standard delivery inside Israel costs 25 NIS and is free for orders above 349 NIS. | `en_02_shipping_policy.md` | Yes |
| q2 | en | I am a Summit Club member. How many days do I have to return an item? | As a Summit Club member, you have a 30-day return window to return an item. | `en_03_returns_and_refunds.md`, `en_05_summit_club.md` | Yes |
| q3 | he | מה שעות הפתיחה של הסניף בבאר שבע ביום שלישי? | שעות הפתיחה של סניף באר שבע ביום שלישי הן 9:30 עד 19:00. | `he_01_branches_and_pickup.md` | Yes |
| q4 | he | כמה עולה להשכיר אוהל זוגי ליום, ומה תקופת ההשכרה המינימלית? | השכרת אוהל זוגי עולה 60 ₪ ליום, ותקופת ההשכרה המינימלית היא 2 ימים. | `he_04_gear_rental.md` | Yes |
| q5 | en | How much does it cost to replace a zipper at the repair lab? | Replacing a zipper at the repair lab costs 90 NIS. | `he_03_repair_lab.md` | Yes |
| q6 | en | What is the purchase price of the Ridgeline Aravah 2 tent? | I am sorry, but the store documents do not contain information about the purchase price of the Ridgeline Aravah 2 tent. | — | Yes |

## Decision log

1. **Splitting documents by headings:** Instead of cutting the documents every N characters, I split them at the Markdown headings (`#`, `##`, `###`) and added the heading path to the start of each chunk. This kept price tables and bullet lists in one piece. It also stopped the two Hebrew `## מחירון` (price list) sections from getting mixed up, because each chunk still says whether it comes from the repair lab or the gear rental document.
2. **Gemini for everything, with a simple NumPy search:** I used `gemini-embedding-001` and `gemini-3.5-flash-lite`, so the whole project needs only one free API key and no big model downloads on a laptop without a GPU. There are only 100 chunks, so a plain NumPy dot product with a disk cache is fast enough and much simpler than setting up a vector database.
3. **JSON output with an `answerable` flag:** I made the model return a fixed JSON format (`answer`, `answerable`, `used_source_indices`) at `temperature=0.0`. This way the model decides if the passages really answer the question, instead of just matching keywords. This mattered for `q6`: the Ridgeline Aravah 2 tent is mentioned in `en_06_tent_care_guide.md`, but its price is not.
4. **One thing that did not work:** At first I used `gemini-2.5-flash` as the model, but it gave a `404 NOT_FOUND` error with my new free API key, because that model is no longer available to new users. I switched to `gemini-3.5-flash-lite` (it can still be changed with `LLM_MODEL` in `.env`), and after that all 6 questions passed.

## Limitations

- **Corpus scale:** The in-memory NumPy index is ideal for hundreds or a few thousand chunks, but for tens of thousands of documents or multi-tenant Shopify stores I would swap `VectorStore` for a persistent vector database (such as `pgvector` or Qdrant).
- **Hybrid search & reranking:** Pure dense retrieval works well on semantic and cross-lingual queries, but adding BM25 lexical search (Reciprocal Rank Fusion) and a multilingual cross-encoder reranker would improve exact SKU, model-name, and policy-code lookups.
- **Evaluation coverage:** `eval.py` checks the `answerable` flag, the cited source document and the key figures in each answer. It does not judge wording or completeness beyond those figures; an LLM-as-judge rubric and a larger unseen test set would cover that.
- **Rate limits:** Gemini calls retry 429/5xx errors with exponential backoff, and `/ask` returns `503` with `Retry-After` if the API is still unavailable. Under sustained burst traffic, a response cache for repeated questions and a request queue would help further.

## Time spent

~5 hours