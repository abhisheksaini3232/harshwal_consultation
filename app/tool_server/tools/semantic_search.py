from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from dotenv import load_dotenv


load_dotenv()

SEARCH_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "do",
    "does",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "to",
    "use",
    "using",
    "what",
}

QUERY_EXPANSIONS = {
    "vpn": {"remote", "access", "remote_access"},
    "mfa": {"multi", "factor", "authentication"},
    "rules": {"policy", "requirements", "approved", "allowed"},
    "rule": {"policy", "requirement", "approved", "allowed"},
    "access": {"remote", "vpn"},
}


class SemanticSearch:
    """Persistent FAISS search over local .txt documents."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        mapping_path: str | Path | None = None,
        index_path: str | Path | None = None,
        chunk_size: int = 512,
        embedding_dim: int = 768,
        auto_build_if_missing: bool = False,
        force_rebuild: bool = False,
    ) -> None:
        self.base_dir = Path(__file__).resolve().parents[1]
        self.data_dir = Path(data_dir) if data_dir else self.base_dir / "data" / "documents"
        self.mapping_path = Path(mapping_path) if mapping_path else self.base_dir / "rag_index_mapping.json"
        self.index_path = Path(index_path) if index_path else self.base_dir / "rag_index.index"
        self.chunk_size = chunk_size
        self.embedding_dim = embedding_dim
        self.auto_build_if_missing = auto_build_if_missing
        self.force_rebuild = force_rebuild
        self.mapping: list[dict[str, Any]] = []
        self.index: Any | None = None

        self._ensure_ready()

    def _ensure_ready(self) -> None:
        if self.force_rebuild:
            self._build_index()
            return

        if self.mapping_path.exists() and self.index_path.exists():
            self.mapping = json.loads(self.mapping_path.read_text(encoding="utf-8"))
            self.index = faiss.read_index(str(self.index_path))

            if self.index.d != self.embedding_dim:
                raise RuntimeError(
                    "FAISS index dimension mismatch. "
                    f"Expected {self.embedding_dim}, found {self.index.d}. "
                    "Rebuild using: python -m tool_server.tools.semantic_search --rebuild"
                )
            if self.index.ntotal != len(self.mapping):
                raise RuntimeError(
                    "FAISS index and mapping count mismatch. "
                    "Rebuild using: python -m tool_server.tools.semantic_search --rebuild"
                )
            return

        if self.auto_build_if_missing:
            self._build_index()
            return

        raise RuntimeError(
            "Prebuilt RAG index not found. "
            "Run once before starting server: python -m tool_server.tools.semantic_search --rebuild"
        )

    def _load_documents(self) -> list[tuple[str, str]]:
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Document directory not found: {self.data_dir}")

        documents: list[tuple[str, str]] = []
        for file_path in sorted(self.data_dir.glob("*.txt")):
            text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
            if text:
                documents.append((file_path.name, text))

        if not documents:
            raise RuntimeError(f"No .txt documents found in {self.data_dir}")
        return documents

    def _chunk_text(self, text: str) -> list[str]:
        cleaned = " ".join(text.split())
        return [cleaned[i:i + self.chunk_size] for i in range(0, len(cleaned), self.chunk_size)] or [cleaned]

    def _tokenize(self, text: str) -> set[str]:
        return {
            token
            for token in re.findall(r"[a-z0-9]+", text.lower())
            if token not in SEARCH_STOPWORDS
        }

    def _expand_query_tokens(self, query: str) -> set[str]:
        tokens = self._tokenize(query)
        expanded = set(tokens)
        for token in list(tokens):
            expanded.update(QUERY_EXPANSIONS.get(token, set()))
        return expanded

    def _embed_text(self, text: str) -> np.ndarray:
        # Deterministic token hashing keeps embeddings reproducible across runs.
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        vector = np.zeros(self.embedding_dim, dtype=np.float32)
        if not tokens:
            return vector

        counts = Counter(tokens)
        for token, count in counts.items():
            digest = hashlib.md5(token.encode("utf-8"), usedforsecurity=False).digest()
            bucket = int.from_bytes(digest[:4], byteorder="little", signed=False) % self.embedding_dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[bucket] += sign * float(count)

        norm = float(np.linalg.norm(vector))
        if norm > 0.0:
            vector /= norm
        return vector

    def _score(self, query_tokens: set[str], content: str, file_name: str = "") -> float:
        content_tokens = self._tokenize(content)
        file_tokens = self._tokenize(file_name.replace("_", " "))
        combined_tokens = content_tokens | file_tokens
        if not query_tokens or not combined_tokens:
            return 0.0
        overlap_tokens = query_tokens & combined_tokens
        overlap = len(overlap_tokens)
        if overlap == 0:
            return 0.0
        score = overlap / ((len(query_tokens) * len(combined_tokens)) ** 0.5)
        if file_tokens & query_tokens:
            score += 0.08
        if {"vpn", "remote", "access"}.issubset(overlap_tokens):
            score += 0.12
        if {"mfa", "multi", "factor", "authentication"} & overlap_tokens:
            score += 0.05
        return score

    def _build_index(self) -> None:
        chunks: list[dict[str, Any]] = []
        vectors: list[np.ndarray] = []
        for file_name, text in self._load_documents():
            for chunk in self._chunk_text(text):
                chunks.append({"file": file_name, "content": chunk})
                vectors.append(self._embed_text(chunk))

        if not chunks:
            raise RuntimeError("No chunks generated from source documents")

        matrix = np.vstack(vectors).astype(np.float32)
        index = faiss.IndexFlatIP(self.embedding_dim)
        index.add(matrix)

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.index_path))
        self.mapping_path.parent.mkdir(parents=True, exist_ok=True)
        self.mapping_path.write_text(json.dumps(chunks, indent=2), encoding="utf-8")
        self.mapping = chunks
        self.index = index

    def rebuild_index(self) -> None:
        self._build_index()

    def search_documents(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """
        Search the persistent FAISS index and return top_k ranked matches.

        Example:
            searcher = SemanticSearch()
            results = searcher.search_documents("VPN and MFA", top_k=3)
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if not self.mapping or self.index is None:
            return []

        query_vector = self._embed_text(query.strip()).reshape(1, -1)
        candidate_limit = min(max(top_k * 8, 20), len(self.mapping))
        scores, indices = self.index.search(query_vector, candidate_limit)
        query_tokens = self._expand_query_tokens(query.strip())

        reranked: list[tuple[float, dict[str, Any]]] = []
        for score, idx in zip(scores[0], indices[0], strict=False):
            if idx < 0:
                continue
            record = self.mapping[int(idx)]
            vector_score = max(float(score), 0.0)
            lexical_score = self._score(query_tokens, record["content"], record["file"])
            combined_score = (vector_score * 0.45) + (lexical_score * 0.55)
            if combined_score <= 0:
                continue
            reranked.append(
                (
                    combined_score,
                    {
                        "content": record["content"],
                        "file": record["file"],
                        "score": round(combined_score, 4),
                    },
                )
            )

        reranked.sort(key=lambda item: item[0], reverse=True)
        return [record for _, record in reranked[:top_k]]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build or query local FAISS RAG index")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild of FAISS index from documents")
    parser.add_argument("--query", type=str, default="approved VPN", help="Optional query to run after load/build")
    parser.add_argument("--top-k", type=int, default=2, help="Number of results for the optional query")
    args = parser.parse_args()

    try:
        searcher = SemanticSearch(auto_build_if_missing=True, force_rebuild=args.rebuild)
        if args.rebuild:
            print(
                {
                    "status": "rebuilt",
                    "index_path": str(searcher.index_path),
                    "mapping_path": str(searcher.mapping_path),
                    "chunks": len(searcher.mapping),
                }
            )
        print(searcher.search_documents(args.query, top_k=args.top_k))
    except Exception as exc:  # noqa: BLE001
        print({"error": str(exc)})
