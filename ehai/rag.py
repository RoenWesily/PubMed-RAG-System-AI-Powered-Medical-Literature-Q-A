"""Persistent vector index over complete article text."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np

from .config import Settings, get_settings
from .ner import split_text_windows
from .schemas import ArticleRecord


class FullTextRAGIndex:
    """Build and query a FAISS index over full-text article chunks.

    A NumPy cosine-similarity fallback is used when ``faiss-cpu`` is unavailable,
    which makes exported projects easier to run on platforms without FAISS wheels.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.index_path = self.settings.resolved_rag_index_path
        self.metadata_path = self.settings.resolved_rag_metadata_path
        self.numpy_path = self.index_path.with_suffix(".npy")
        self.metadata: list[dict] = []
        self.index = None
        self.vectors: np.ndarray | None = None
        self.embedding_model = None
        self.backend = "uninitialized"

    def _get_embedding_model(self):
        if self.embedding_model is None:
            from sentence_transformers import SentenceTransformer

            self.embedding_model = SentenceTransformer(self.settings.embedding_model)
        return self.embedding_model

    def _encode(self, texts: list[str]) -> np.ndarray:
        model = self._get_embedding_model()
        vectors = model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return np.asarray(vectors, dtype="float32")

    def _article_chunks(self, article: ArticleRecord) -> list[dict]:
        text = article.full_text
        if not article.full_text_available or not text.strip():
            return []
        chunks: list[dict] = []
        for offset, chunk in split_text_windows(
            text,
            max_chars=self.settings.rag_chunk_chars,
            overlap_chars=self.settings.rag_chunk_overlap_chars,
        ):
            if not chunk.strip():
                continue
            chunks.append(
                {
                    "article_id": article.article_id,
                    "pmid": article.pmid,
                    "pmcid": article.pmcid,
                    "title": article.title,
                    "journal": article.journal,
                    "year": article.year,
                    "offset": offset,
                    "text": chunk,
                    "content_source": article.content_source,
                }
            )
        return chunks

    def build(self, articles: Iterable[ArticleRecord | dict]) -> dict:
        """Encode every full-text chunk and persist the search index."""

        records = [
            item if isinstance(item, ArticleRecord) else ArticleRecord.model_validate(item)
            for item in articles
        ]
        metadata: list[dict] = []
        for article in records:
            metadata.extend(self._article_chunks(article))
        if not metadata:
            raise ValueError("No complete article text was available for indexing.")

        vectors = self._encode([item["text"] for item in metadata])
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            import faiss

            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
            faiss.write_index(index, str(self.index_path))
            self.index = index
            self.vectors = None
            self.backend = "faiss_inner_product"
            if self.numpy_path.exists():
                self.numpy_path.unlink()
        except Exception:
            np.save(self.numpy_path, vectors)
            self.vectors = vectors
            self.index = None
            self.backend = "numpy_cosine_fallback"

        self.metadata = metadata
        self.metadata_path.write_text(
            json.dumps(
                {
                    "embedding_model": self.settings.embedding_model,
                    "backend": self.backend,
                    "chunks": metadata,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return {
            "articles": len({item["article_id"] for item in metadata}),
            "chunks": len(metadata),
            "embedding_dimension": int(vectors.shape[1]),
            "backend": self.backend,
            "index_path": str(self.index_path if self.index is not None else self.numpy_path),
        }

    def load(self) -> bool:
        """Load a previously built FAISS or NumPy index."""

        if not self.metadata_path.exists():
            return False
        payload = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.metadata = payload.get("chunks") or []
        if self.index_path.exists():
            try:
                import faiss

                self.index = faiss.read_index(str(self.index_path))
                self.vectors = None
                self.backend = "faiss_inner_product"
                return True
            except Exception:
                pass
        if self.numpy_path.exists():
            self.vectors = np.load(self.numpy_path)
            self.index = None
            self.backend = "numpy_cosine_fallback"
            return True
        return False

    def query(self, query: str, k: int = 5) -> list[dict]:
        """Return the most semantically similar full-text chunks."""

        if not self.metadata and not self.load():
            return []
        query_vector = self._encode([query])
        k = max(1, min(int(k), len(self.metadata)))
        if self.index is not None:
            scores, indices = self.index.search(query_vector, k)
            pairs = zip(indices[0].tolist(), scores[0].tolist(), strict=False)
        elif self.vectors is not None:
            scores_array = self.vectors @ query_vector[0]
            indices_array = np.argsort(-scores_array)[:k]
            pairs = ((int(index), float(scores_array[index])) for index in indices_array)
        else:
            return []

        results: list[dict] = []
        for index, score in pairs:
            if index < 0 or index >= len(self.metadata):
                continue
            results.append({**self.metadata[index], "score": float(score)})
        return results
