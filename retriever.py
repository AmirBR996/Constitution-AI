import re
import pdfplumber

from pathlib import Path
from functools import lru_cache
from sentence_transformers import CrossEncoder

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_experimental.text_splitter import SemanticChunker
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings


BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "dataset" / "constitution.pdf"
FAISS_PATH = BASE_DIR / "Faiss_index"

DENSE_K = 10
BM25_K = 10
FINAL_K = 3
RERANK_CANDIDATES = 20
EXACT_MATCH_K = 2

MAX_CHUNK_CHARS = 1200
MAX_CONTEXT_CHARS = 4000
MIN_CHARS = 30

RRF_K = 60
DENSE_WEIGHT = 0.6
BM25_WEIGHT = 0.4

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

ARTICLE_PATTERN = re.compile(r"\barticles?\s+(\d+)\b", re.IGNORECASE)


@lru_cache(maxsize=1)
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


@lru_cache(maxsize=1)
def get_vectorstore():
    if (FAISS_PATH / "index.faiss").exists() and (FAISS_PATH / "index.pkl").exists():
        return FAISS.load_local(
            str(FAISS_PATH),
            get_embeddings(),
            allow_dangerous_deserialization=True
        )

    if not PDF_PATH.exists():
        raise FileNotFoundError("Constitution PDF not found")

    pages = []

    with pdfplumber.open(PDF_PATH) as pdf:
        for page in pdf.pages:
            content = page.extract_text()
            if content:
                pages.append(content)

    text = "\n\n".join(pages)

    sections = [
        section.strip()
        for section in re.split(r"(?im)(?=^\s*ARTICLE\s+\d+\b)", text)
        if len(section.strip()) > MIN_CHARS
    ]

    semantic_splitter = SemanticChunker(
        get_embeddings(),
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=85
    )

    size_splitter = RecursiveCharacterTextSplitter(
        chunk_size=MAX_CHUNK_CHARS,
        chunk_overlap=100
    )

    documents = []

    for section in sections:
        match = re.match(r"(?i)^\s*ARTICLE\s+(\d+)\b", section)
        article = match.group(1) if match else "Unknown"

        chunks = semantic_splitter.split_text(section) if len(section) > 1500 else [section]

        final_chunks = []
        for chunk in chunks:
            if len(chunk) > MAX_CHUNK_CHARS:
                final_chunks.extend(size_splitter.split_text(chunk))
            else:
                final_chunks.append(chunk)

        for chunk in final_chunks:
            chunk = chunk.strip()

            if len(chunk) < MIN_CHARS:
                continue

            if article != "Unknown" and not chunk.upper().startswith(f"ARTICLE {article}"):
                chunk = f"[Article {article}]\n{chunk}"

            documents.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "article": article,
                        "source": "Constitution of Nepal"
                    }
                )
            )

    if not documents:
        raise ValueError("No documents extracted from PDF")

    FAISS_PATH.mkdir(parents=True, exist_ok=True)

    vectorstore = FAISS.from_documents(documents, get_embeddings())
    vectorstore.save_local(str(FAISS_PATH))

    return vectorstore


@lru_cache(maxsize=1)
def get_documents():
    return list(get_vectorstore().docstore._dict.values())


@lru_cache(maxsize=1)
def get_bm25():
    retriever = BM25Retriever.from_documents(
        get_documents(),
        preprocess_func=lambda text: [
            t for t in re.findall(r"\b\w+\b", text.lower())
            if not t.isdigit()
        ]
    )
    retriever.k = BM25_K
    return retriever


@lru_cache(maxsize=1)
def get_dense():
    return get_vectorstore().as_retriever(
        search_type="mmr",
        search_kwargs={"k": DENSE_K, "fetch_k": 30, "lambda_mult": 0.5}
    )


@lru_cache(maxsize=1)
def get_reranker():
    return CrossEncoder(RERANKER_MODEL, device="cpu")


def doc_key(doc):
    return (doc.metadata.get("article"), doc.page_content)


def build_context(docs):
    parts = []
    total = 0

    for doc in docs:
        text = doc.page_content[:MAX_CHUNK_CHARS]
        if parts and total + len(text) > MAX_CONTEXT_CHARS:
            break
        parts.append(text)
        total += len(text)

    return "\n\n".join(parts)


def retrieve(query: str) -> dict:
    dense_docs = get_dense().invoke(query)
    bm25_docs = get_bm25().invoke(query)

    scores = {}
    documents = {}

    for docs, weight in [(dense_docs, DENSE_WEIGHT), (bm25_docs, BM25_WEIGHT)]:
        for rank, doc in enumerate(docs, start=1):
            key = doc_key(doc)
            documents[key] = doc
            scores[key] = scores.get(key, 0) + weight / (RRF_K + rank)

    ranked_keys = sorted(scores, key=scores.get, reverse=True)
    fused = [documents[key] for key in ranked_keys]

    article_numbers = ARTICLE_PATTERN.findall(query)

    exact_docs = [
        doc for doc in get_documents()
        if doc.metadata.get("article") in article_numbers
    ]
    exact_keys = {doc_key(doc) for doc in exact_docs}

    merged = {doc_key(doc): doc for doc in exact_docs[:RERANK_CANDIDATES] + fused}
    candidates = list(merged.values())[:RERANK_CANDIDATES]

    if not candidates:
        return {"context": "", "documents": []}

    rerank_scores = get_reranker().predict(
        [(query, doc.page_content) for doc in candidates]
    )

    ranked = sorted(
        zip(candidates, rerank_scores),
        key=lambda x: float(x[1]),
        reverse=True
    )

    scored_docs = [
        Document(
            page_content=doc.page_content,
            metadata={**doc.metadata, "rerank_score": float(score)}
        )
        for doc, score in ranked
    ]

    picked = [d for d in scored_docs if doc_key(d) in exact_keys][:EXACT_MATCH_K]
    picked_keys = {doc_key(d) for d in picked}

    for doc in scored_docs:
        if len(picked) >= FINAL_K:
            break
        if doc_key(doc) not in picked_keys:
            picked.append(doc)
            picked_keys.add(doc_key(doc))

    return {
        "context": build_context(picked),
        "documents": picked
    }