# Hybrid Retrieval

A step-by-step implementation of a modern retrieval pipeline — from basic keyword search to a full hybrid system with neural reranking — evaluated on the [FiQA-2018](https://sites.google.com/view/fiqa) financial question-answering benchmark.

---

## Overview

This project builds a retrieval system in progressive stages, each introducing a new technique:

| Step | File | Technique |
|------|------|-----------|
| 1 | `1-explore-data.py` | Data exploration (corpus, queries, relevance judgments) |
| 2 | `2-bm25.py` | Sparse retrieval with BM25 |
| 3 | `3-embed.py` | Dense retrieval with OpenAI embeddings |
| 4 | `4-rrf.py` | Hybrid search via Reciprocal Rank Fusion (RRF) |
| 5 | `5-rerank.py` | Cross-encoder reranking with Cohere |
| 6 | `6-evaluate.py` | End-to-end evaluation using NDCG@10 |

---

## The Dataset

**FiQA-2018** is a financial question-answering benchmark from the BEIR collection:

- **57,638** corpus documents (forum posts and opinion articles)
- **648** test queries (real finance questions like *"Where should I park my rainy-day fund?"*)
- ~2.6 relevant documents per query on average

It is downloaded automatically from HuggingFace using `data/download_fiqa.py`.

---

## Retrieval Methods

### BM25 (Sparse)
Classic keyword-based retrieval using term frequency and inverse document frequency. Fast, no GPU required, excellent for exact term matches and rare financial terminology (ticker symbols, tax codes, regulation names). Implemented with [`bm25s`](https://github.com/xhluca/bm25s).

### Dense Embeddings
Semantic retrieval using OpenAI's `text-embedding-3-small`. Documents and queries are embedded into a shared vector space; similarity is computed via cosine distance. Catches paraphrase and conceptual matches that BM25 misses.

### Hybrid (RRF)
Combines BM25 and dense rankings using **Reciprocal Rank Fusion**:

```
rrf_score(d) = Σ 1 / (k + rank_r(d))
```

where `k=60` is a smoothing constant. Fusion is over rankings, not raw scores, sidestepping the scale mismatch between BM25 and cosine similarity.

### Reranking
Takes the top-50 hybrid candidates and reorders them with a **Cohere cross-encoder** (`rerank-v4.0-fast`). Unlike bi-encoders, a cross-encoder processes the query and document jointly, allowing richer attention and more precise relevance scoring — at the cost of higher latency.

---

## Evaluation

Performance is measured with **NDCG@10** (Normalized Discounted Cumulative Gain), the standard metric for ranked retrieval. Results are computed on a 10-query sample from the FiQA test set.

```
NDCG@10 x100 on FiQA (10 sampled test queries)
------------------------------------------
  BM25                    28.01
  Dense                   40.06
  Hybrid (RRF)            33.72
  Hybrid + Rerank         47.71
```

Run `6-evaluate.py` to reproduce results.

---

## Project Structure

```
hybrid-retrieval/
├── data/
│   ├── download_fiqa.py        # One-time dataset download
│   └── fiqa/                   # Parquet files (gitignored)
├── indexes/                    # Persisted BM25 + dense indexes (gitignored)
├── utils/
│   ├── __init__.py
│   ├── retrievers.py           # BM25Retriever, DenseRetriever classes
│   ├── fusion.py               # Reciprocal Rank Fusion
│   └── reranker.py             # Cohere reranking wrapper
├── 1-explore-data.py
├── 2-bm25.py
├── 3-embed.py
├── 4-rrf.py
├── 5-rerank.py
├── 6-evaluate.py
├── pyproject.toml
└── README.md
```

---

## Setup

### Prerequisites

- Python 3.12+
- [`uv`](https://github.com/astral-sh/uv) (recommended) or `pip`

### Installation

```bash
git clone https://github.com/Vishalrewaskar/hybrid-retrieval.git
cd hybrid-retrieval
uv sync
```

### Environment Variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-...
COHERE_API_KEY=...
```

### Download Data

```bash
python data/download_fiqa.py
```

### Build Indexes

Run steps 2 and 3 once to build and persist the BM25 and dense indexes:

```bash
python 2-bm25.py
python 3-embed.py   # ~$0.22 at text-embedding-3-small pricing
```

---

## Usage

Run any script directly:

```bash
# Explore the dataset
python 1-explore-data.py

# Test BM25 search
python 2-bm25.py

# Test dense search
python 3-embed.py

# Test hybrid (RRF) search
python 4-rrf.py

# Test hybrid + reranking
python 5-rerank.py

# Evaluate all methods
python 6-evaluate.py
```

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `bm25s` | Fast BM25 indexing and retrieval |
| `openai` | Text embeddings (`text-embedding-3-small`) |
| `cohere` | Cross-encoder reranking (`rerank-v4.0-fast`) |
| `numpy` | Vector operations and similarity search |
| `pandas` | Data loading and manipulation |
| `datasets` | FiQA download from HuggingFace |
| `python-dotenv` | API key management |
| `tqdm` | Progress bars |

---

## Key Concepts

**Why hybrid retrieval?** BM25 and dense retrieval have complementary failure modes. BM25 is brittle to paraphrase but precise on rare terms; dense search handles synonyms but may miss exact matches. Combining both with RRF consistently outperforms either alone.

**Why rerank?** Bi-encoders embed query and document independently — fast, but the representations never interact. A cross-encoder reads both together, enabling fine-grained relevance judgments at the cost of latency. The two-stage pattern (retrieve many, rerank few) balances speed and quality.

**Why NDCG?** Unlike precision or recall, NDCG accounts for the *position* of relevant documents in the ranked list and for graded relevance levels, making it the standard metric for information retrieval benchmarks.

---

## References

- [BM25S — Fast BM25 in Pure Python](https://github.com/xhluca/bm25s)
- [Reciprocal Rank Fusion (Cormack et al., 2009)](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)
- [Cohere Rerank Overview](https://docs.cohere.com/docs/rerank-overview)
- [OpenAI Embeddings Guide](https://platform.openai.com/docs/guides/embeddings)
- [BEIR Benchmark](https://github.com/beir-cellar/beir)
- [FiQA Dataset](https://sites.google.com/view/fiqa)

---

## Acknowledgements

Thanks to [daveebbelaar](https://github.com/daveebbelaar) for the inspiration and foundational work that made this project possible.
