import re
import time
import threading
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

NUMBERS = re.compile(r"\d+")


@dataclass
class CacheEntry:
    user_id: str
    query: str
    embedding: np.ndarray
    response: str
    created_at: float


class SemanticCache:
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        similarity_threshold: float = 0.92,
        ttl_seconds: int = 86400,
        max_entries: int = 2000,
    ):
        self.encoder = SentenceTransformer(model_name)
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.entries: List[CacheEntry] = []
        self.lock = threading.Lock()

    def _embed(self, text: str) -> np.ndarray:
        vec = self.encoder.encode(text, normalize_embeddings=True)
        return np.asarray(vec, dtype=np.float32)

    def _evict_expired(self) -> None:
        now = time.time()
        self.entries = [e for e in self.entries if (now - e.created_at) <= self.ttl_seconds]

    def get(self, query: str, user_id: str) -> Optional[dict]:
        query_vec = self._embed(query)
        query_numbers = set(NUMBERS.findall(query))

        with self.lock:
            self._evict_expired()
            user_entries = [e for e in self.entries if e.user_id == user_id]

        if not user_entries:
            return None

        matrix = np.vstack([e.embedding for e in user_entries])
        scores = matrix @ query_vec

        mask = np.array([set(NUMBERS.findall(e.query)) == query_numbers for e in user_entries])
        if not mask.any():
            return None

        scores = np.where(mask, scores, -1.0)

        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])

        if best_score >= self.similarity_threshold:
            matched = user_entries[best_idx]
            return {
                "response": matched.response,
                "similarity": round(best_score, 4),
                "matched_query": matched.query,
            }
        return None

    def set(self, query: str, user_id: str, response: str) -> None:
        if not response.strip():
            return

        embedding = self._embed(query)

        with self.lock:
            self._evict_expired()
            if len(self.entries) >= self.max_entries:
                self.entries.pop(0)

            self.entries.append(
                CacheEntry(
                    user_id=user_id,
                    query=query,
                    embedding=embedding,
                    response=response,
                    created_at=time.time(),
                )
            )