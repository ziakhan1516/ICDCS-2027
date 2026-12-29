"""Local sentence embeddings.

The vector backend uses a local sentence-transformers encoder (on the GPU when available), so
retrieval needs no hosted embedding endpoint.
"""
from __future__ import annotations

import hashlib
import sqlite3
import threading

import numpy as np

from .config import CACHE_DIR, EmbeddingConfig


class Encoder:
    def __init__(self, cfg: EmbeddingConfig, cache: bool = True):
        self.cfg = cfg
        self._model = None
        self._lock = threading.Lock()
        self._con = None
        if cache:
            path = CACHE_DIR / f"emb_{cfg.model.replace('/', '_')}.sqlite"
            self._con = sqlite3.connect(path, check_same_thread=False)
            self._con.execute("PRAGMA journal_mode=WAL")
            self._con.execute("CREATE TABLE IF NOT EXISTS emb (k TEXT PRIMARY KEY, v BLOB)")
            self._con.commit()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    import torch
                    from sentence_transformers import SentenceTransformer

                    device = self.cfg.device
                    if device == "cuda" and not torch.cuda.is_available():
                        device = "cpu"
                    self._model = SentenceTransformer(self.cfg.model, device=device)
        return self._model

    @property
    def dim(self) -> int:
        return int(self._load().get_sentence_embedding_dimension())

    @staticmethod
    def _key(text: str, prefix: str) -> str:
        return hashlib.sha256((prefix + "\x00" + text).encode("utf-8")).hexdigest()

    def encode(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        """L2-normalised float32 embeddings, disk-cached per (model, prefix, text)."""
        prefix = self.cfg.query_prefix if is_query else ""
        keys = [self._key(t, prefix) for t in texts]
        out: dict[int, np.ndarray] = {}

        if self._con is not None:
            with self._lock:
                rows = {}
                for i in range(0, len(keys), 500):
                    chunk = keys[i:i + 500]
                    q = f"SELECT k,v FROM emb WHERE k IN ({','.join('?' * len(chunk))})"
                    rows.update(dict(self._con.execute(q, chunk).fetchall()))
            for i, k in enumerate(keys):
                if k in rows:
                    out[i] = np.frombuffer(rows[k], dtype=np.float32)

        todo = [i for i in range(len(texts)) if i not in out]
        if todo:
            model = self._load()
            vecs = model.encode([prefix + texts[i] for i in todo],
                                batch_size=self.cfg.batch_size,
                                normalize_embeddings=True,
                                convert_to_numpy=True,
                                show_progress_bar=False).astype(np.float32)
            for j, i in enumerate(todo):
                out[i] = vecs[j]
            if self._con is not None:
                with self._lock:
                    self._con.executemany(
                        "INSERT OR REPLACE INTO emb VALUES (?,?)",
                        [(keys[i], out[i].tobytes()) for i in todo])
                    self._con.commit()

        return np.vstack([out[i] for i in range(len(texts))])


class VectorIndex:
    """Exact-cosine FAISS index over unit-norm vectors (in-process, no server)."""

    def __init__(self, dim: int):
        import faiss

        self._faiss = faiss
        self.index = faiss.IndexFlatIP(dim)
        self.ids: list[str] = []

    def add(self, ids: list[str], vecs: np.ndarray) -> None:
        self.index.add(np.ascontiguousarray(vecs, dtype=np.float32))
        self.ids.extend(ids)

    def search(self, q: np.ndarray, k: int) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        k = min(k, len(self.ids))
        scores, idx = self.index.search(np.ascontiguousarray(q.reshape(1, -1),
                                                             dtype=np.float32), k)
        return [(self.ids[i], float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]
