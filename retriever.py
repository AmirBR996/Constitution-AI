import re
import pdfplumber

from pathlib import Path
from functools import lru_cache
from sentence_transformers import CrossEncoder

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_experimental.text_splitter import SemanticChunker
from langchain_ollama import OllamaEmbeddings


BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "dataset" / "constitution.pdf"
FAISS_PATH = BASE_DIR / "Faiss_index"

DENSE_K = 10
BM25_K = 10
FINAL_K = 3
RERANK_CANDIDATES = 20

RRF_K = 60
DENSE_WEIGHT = 0.6
BM25_WEIGHT = 0.4

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

ARTICLE_PATTERN = re.compile(
    r"\barticles?\s+(\d+)\b",
    re.IGNORECASE
)


@lru_cache(maxsize=1)
def get_embeddings():
    return OllamaEmbeddings(model="embeddinggemma:latest")


@lru_cache(maxsize=1)
def get_vectorstore():

    if (
        (FAISS_PATH / "index.faiss").exists()
        and (FAISS_PATH / "index.pkl").exists()
    ):
        print("vectorstore loaded!")
        return FAISS.load_local(
            str(FAISS_PATH),
            get_embeddings(),
            allow_dangerous_deserialization=True
        )

    if not PDF_PATH.exists():
        raise FileNotFoundError("Constitution PDF not found")

    text = []

    with pdfplumber.open(PDF_PATH) as pdf:
        for page in pdf.pages:
            content = page.extract_text()
            if content:
                text.append(content)

    text = "\n\n".join(text)

    sections = re.split(
        r"(?im)(?=^\s*ARTICLE\s+\d+\b)",
        text
    )

    sections = [
        section.strip()
        for section in sections
        if len(section.strip()) > 50
    ]

    splitter = SemanticChunker(
        get_embeddings(),
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=85
    )

    documents = []

    for section in sections:

        match = re.match(
            r"(?i)^\s*ARTICLE\s+(\d+)\b",
            section
        )

        article = match.group(1) if match else "Unknown"

        if len(section) > 1500:
            chunks = splitter.split_text(section)
        else:
            chunks = [section]

        for chunk in chunks:

            chunk = chunk.strip()

            if len(chunk) < 100:
                continue

            if not chunk.upper().startswith(f"ARTICLE {article}"):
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

    print("Building vectorstore!")

    vectorstore = FAISS.from_documents(
        documents,
        get_embeddings()
    )

    vectorstore.save_local(str(FAISS_PATH))

    print(" vectorstore saved!")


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
        search_kwargs={
            "k": DENSE_K,
            "fetch_k": 30,
            "lambda_mult": 0.5
        }
    )


@lru_cache(maxsize=1)
def get_reranker():
    return CrossEncoder(
        RERANKER_MODEL,
        device="cpu"
    )


def retrieve(query: str) -> dict:

    dense_docs = get_dense().invoke(query)
    bm25_docs = get_bm25().invoke(query)

    scores = {}
    documents = {}

    for docs, weight in [
        (dense_docs, DENSE_WEIGHT),
        (bm25_docs, BM25_WEIGHT)
    ]:

        for rank, doc in enumerate(docs, start=1):

            key = (
                doc.metadata.get("article"),
                doc.page_content
            )

            documents[key] = doc
            scores[key] = scores.get(key, 0) + weight / (RRF_K + rank)

    ranked = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    candidates = [documents[key] for key in ranked]

    article_numbers = ARTICLE_PATTERN.findall(query)

    exact_docs = [
        doc for doc in get_documents()
        if doc.metadata.get("article") in article_numbers
    ]

    candidates = list({
        (doc.metadata.get("article"), doc.page_content): doc
        for doc in exact_docs + candidates
    }.values())

    candidates = candidates[:RERANK_CANDIDATES]

    if candidates:

        scores = get_reranker().predict([
            (query, doc.page_content)
            for doc in candidates
        ])

        ranked_docs = sorted(
            zip(candidates, scores),
            key=lambda x: float(x[1]),
            reverse=True
        )

        reranked = [
            Document(
                page_content=doc.page_content,
                metadata={
                    **doc.metadata,
                    "rerank_score": float(score)
                }
            )
            for doc, score in ranked_docs[:FINAL_K]
        ]

    else:
        reranked = []

    exact_docs = exact_docs[:FINAL_K]

    exact_contents = {
        doc.page_content for doc in exact_docs
    }

    final_docs = exact_docs + [
        doc for doc in reranked
        if doc.page_content not in exact_contents
    ]

    final_docs = final_docs[:FINAL_K + 2]

    context = "\n\n".join(
        doc.page_content for doc in final_docs
    )

    return {
        "context": context,
        "documents": final_docs
    }
