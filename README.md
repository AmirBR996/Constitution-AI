# Nepal Constitution AI

A retrieval-augmented chatbot that answers questions about the Constitution of Nepal using only retrieved constitutional text, with citations to the relevant Articles.

## Features

- **Hybrid retrieval**: dense search (FAISS, MMR) and keyword search (BM25), fused with Reciprocal Rank Fusion and re-ranked by a cross-encoder
- **Exact article lookup**: queries such as "Article 20" pull in that article directly
- **Streaming responses**: tokens are streamed to the browser as NDJSON
- **Short-term memory (STM)**: per-thread conversation state with LangGraph checkpointing
- **Long-term memory (LTM)**: per-user memory store injected into the prompt as background, never as legal evidence
- **Rate limiting**: 20 queries per day per user, and 5 queries per session thread
- **Semantic cache**: repeated or near-identical questions are answered from cache
- **Model fallback**: a LiteLLM router switches to backup models when the primary model fails
- **Grounded answers**: the system prompt restricts answers to retrieved context and requires Article citations
- **User accounts**: registration, login and saved chat threads

## Architecture

```
User question
     |
     v
Semantic cache --hit--> cached answer
     |
    miss
     v
Dense retriever (FAISS + MMR) --+
                                |--> RRF fusion --> Cross-encoder rerank --> Top chunks
BM25 retriever -----------------+                          ^
                                                           |
                                          Exact article match (Article N)
     |
     v
Prompt = system rules + user memory + retrieved context + question
     |
     v
LLM via LiteLLM router (primary + fallbacks) --> streamed answer with citations
```

## Tech Stack

| Layer | Tools |
|---|---|
| API | FastAPI, Uvicorn |
| Orchestration | LangGraph, LangChain |
| Embeddings | Ollama (`embeddinggemma`) |
| Vector store | FAISS |
| Keyword search | BM25 |
| Re-ranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Chunking | Article-based split, semantic chunking, size cap |
| LLM routing | LiteLLM Router (Groq primary, fallback models) |
| Cache | Sentence-Transformers (`all-MiniLM-L6-v2`) |
| Database | SQLite (users, threads, usage logs) |
| Evaluation | DeepEval |
| Frontend | Static HTML/JS |

## Project Structure

```
cons-AI/
├── main.py                  FastAPI app, rate limiting, streaming endpoint
├── auth.py                  Registration, login, database setup
├── rag_pipeline.py          LangGraph pipeline with memory and streaming
├── retriever.py             Chunking, hybrid retrieval, reranking
├── generator.py             LLM router and prompt chain
├── prompt.py                System prompts
├── semantic_cache.py        Semantic response cache
├── dataset/
│   └── constitution.pdf
├── goldens/
│   └── retreiever_golden.json
├── eval/
│   ├── harness.py           Loading goldens and summarizing metrics
│   ├── judge.py             Judge model wrapper
│   ├── retriever_eval.py    Retrieval evaluation
│   ├── generator_eval.py    Generation evaluation
│   └── rag_eval.py          End-to-end evaluation
├── static/
│   └── index.html
└── Faiss_index/             Generated on first run
```

## Setup

Requirements: Python 3.12 or 3.13 recommended, and [Ollama](https://ollama.com) installed.

```bash
git clone <your-repo-url>
cd cons-AI
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull embeddinggemma
```

Create a `.env` file:

```
GROQ_API_KEY=your_key
NVIDIA_NIM_API_KEY=your_key
GEMINI_API_KEY=your_key
```

Place the Constitution PDF at `dataset/constitution.pdf`, then start the server:

```bash
uvicorn main:app --reload
```

Open `http://localhost:8000`. The FAISS index is built on the first request and saved to `Faiss_index/`. Delete that folder whenever you change chunking settings so the index rebuilds.

## Evaluation

Evaluation uses [DeepEval](https://github.com/confident-ai/deepeval) with an LLM judge and a threshold of 0.7. The golden set contains questions about Articles 1 to 48 (fundamental rights, citizenship, language, duties) plus an out-of-scope question that checks the system refuses to answer from outside knowledge.

### Retrieval

Measures whether the retriever returns the context needed to produce the reference answer.

| Metric | Average Score | Pass Rate | Total |
|---|---|---|---|
| Contextual Recall | 0.88 | 84.21% (16 passed, 3 failed) | 19 |
| Contextual Precision | 0.86 | 84.21% (16 passed, 3 failed) | 19 |

### Generation

Measures the answer quality when the model is given the ideal context.

| Metric | Average Score | Pass Rate | Total |
|---|---|---|---|
| Faithfulness | 1.00 | 100.00% (15 passed, 0 failed) | 15 |
| Answer Relevancy | 0.97 | 93.33% (14 passed, 1 failed) | 15 |

### End-to-End Pipeline

Measures the full system: retrieval, generation and prompt together.

| Metric | Average Score | Pass Rate | Total |
|---|---|---|---|
| Contextual Relevancy | 0.39 | 16.67% (2 passed, 10 failed) | 12 |
| Faithfulness | 0.98 | 91.67% (11 passed, 1 failed) | 12 |
| Answer Relevancy | 0.99 | 100.00% (12 passed, 0 failed) | 12 |

### Latency

| Percentile | Latency |
|---|---|
| p50 | 0.67 s |
| p99 | 8.54 s |

### Reading the results

- **Answers are grounded.** Faithfulness is 0.98 to 1.00, so the model rarely states anything the retrieved text does not support.
- **Answers address the question.** Answer Relevancy is 0.97 to 0.99.
- **Retrieval finds the right material most of the time.** Recall and Precision are both above 0.85.
- **Contextual Relevancy is the weak point.** The right article is usually retrieved, but the chunks around it add unrelated text. Smaller chunks and stricter selection of the final results are the next improvements.

## Running the Evaluations

```bash
python3 -m eval.retriever_eval
python3 -m eval.generator_eval
python3 -m eval.rag_eval
```

Each run prints a per-metric summary with the number of judged cases and any judge errors. Delete cached answers after changing the prompt, retriever or generator model.

## Limitations

- Memory stores are in-process, so short-term and long-term memory reset when the server restarts
- Questions in Romanized Nepali retrieve poorly against the English text
- The evaluation set is small, so scores can move several points between runs
- Authentication does not yet use signed tokens
- This project provides constitutional information, not legal advice

## Roadmap

- Smaller chunks and article titles in each chunk to improve contextual relevancy
- Query translation for Romanized Nepali and Nepali
- Larger golden set with paraphrases and out-of-scope questions
- Token-based authentication
- Persistent memory storage

## Disclaimer

This assistant explains the text of the Constitution of Nepal. It does not provide legal advice and does not predict court decisions.