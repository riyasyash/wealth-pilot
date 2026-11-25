from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from uuid import NAMESPACE_URL, uuid5
from rank_bm25 import BM25Okapi
from qdrant_client import QdrantClient, models

from app.services.document_chunker import chunk_markdown, chunk_document_pages
from app.services.document_loaders.base import DocumentPage


@dataclass(frozen=True)
class SemanticIndexConfig:
    storage_path: Path = Path("data/wealthpilot/runtime/qdrant")
    collection_name: str = "wealthpilot_documents"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimension: int = 384
    chunk_size_chars: int = 1600
    overlap_chars: int = 200


@dataclass(frozen=True)
class CorpusDocument:
    document_id: str
    title: str
    section: str
    source_path: str
    content: str
    source_format: str = "markdown"
    pages: tuple[DocumentPage, ...] = ()


@dataclass(frozen=True)
class SearchResult:
    point_id: str
    score: float
    payload: dict


class EmbeddingProvider(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class CrossEncoderReranker(Protocol):
    def rerank(self, query: str, documents: list[str]): ...
class FastEmbedProvider:
    """Local embedding provider backed by FastEmbed."""

    def __init__(self, model_name: str):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self.model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(self.model.query_embed(text)).tolist()


class SemanticIndexStore:
    """
    Persistent vector index for Wealth Pilot's domain corpus.

    This store indexes domain documents, not applicant memories.
    Applicant semantic memory remains in SQLite.
    """

    def __init__(
        self,
        config: SemanticIndexConfig | None = None,
        *,
        embedder: EmbeddingProvider | None = None,
        reranker: CrossEncoderReranker | None = None,
    ):
        self.config = config or SemanticIndexConfig()
        self.config.storage_path.mkdir(parents=True, exist_ok=True)

        self.embedder = embedder or FastEmbedProvider(self.config.embedding_model)
        self._reranker = reranker

        self.client = QdrantClient(path=str(self.config.storage_path))
        self._bm25_model: BM25Okapi | None = None
        self._bm25_documents: list[SearchResult] = []
        self._bm25_index_ready = False

        try:
            self._ensure_collection()
        except Exception:
            self.client.close()
            raise

    def _ensure_collection(self) -> None:
        collection_name = self.config.collection_name
        if not self.client.collection_exists(collection_name):
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=self.config.embedding_dimension,
                    distance=models.Distance.COSINE,
                ),
            )
            return

        collection = self.client.get_collection(collection_name)
        vectors = collection.config.params.vectors
        if not isinstance(vectors, models.VectorParams):
            raise ValueError(
                f"Qdrant collection {collection_name!r} uses an unsupported "
                "named-vector configuration"
            )

        if vectors.size != self.config.embedding_dimension:
            raise ValueError(
                f"Qdrant collection {collection_name!r} has embedding dimension "
                f"{vectors.size}; configured model expects "
                f"{self.config.embedding_dimension}. Rebuild the collection "
                "or configure the matching embedding model."
            )

        if vectors.distance != models.Distance.COSINE:
            raise ValueError(
                f"Qdrant collection {collection_name!r} uses distance "
                f"{vectors.distance}; this index requires "
                f"{models.Distance.COSINE}."
            )

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> "SemanticIndexStore":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def _document_filter(self, document_id: str) -> models.Filter:
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            ]
        )

    def _existing_source_points(self, source_id: str) -> list:
        points = []
        offset = None

        while True:
            records, offset = self.client.scroll(
                collection_name=self.config.collection_name,
                scroll_filter=self._source_filter(source_id),
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            points.extend(records)

            if offset is None:
                break

        return points

    def index_document(self, document: CorpusDocument) -> int:
        """Upsert one document and remove obsolete chunks."""

        if not document.document_id.strip():
            raise ValueError("document_id cannot be empty")

        if not document.title.strip():
            raise ValueError("document title cannot be empty")

        if not document.section.strip():
            raise ValueError("document section cannot be empty")
        source_id = self._source_id(document)
        if document.pages:
            chunks = chunk_document_pages(
                document.pages,
                chunk_size_chars=self.config.chunk_size_chars,
                overlap_chars=self.config.overlap_chars,
            )
        else:
            raw_chunks = chunk_markdown(
                document.content,
                chunk_size_chars=self.config.chunk_size_chars,
                overlap_chars=self.config.overlap_chars,
            )
            chunks = [
                type(chunk)(
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    heading_path=self._heading_path(
                        document.content,
                        chunk.content,
                    ),
                )
                for chunk in raw_chunks
            ]

        if not chunks:
            raise ValueError(
                f"Document {document.document_id!r} has no indexable content"
            )

        vectors = self.embedder.embed_documents([chunk.content for chunk in chunks])

        if len(vectors) != len(chunks):
            raise ValueError("Embedding count does not match chunk count")

        points = []

        for chunk, vector in zip(chunks, vectors):
            if len(vector) != self.config.embedding_dimension:
                raise ValueError(
                    "Embedding dimension mismatch: "
                    f"expected {self.config.embedding_dimension}, "
                    f"received {len(vector)}"
                )

            point_id = str(
                uuid5(
                    NAMESPACE_URL,
                    f"wealthpilot:{source_id}:{chunk.chunk_index}",
                )
            )

            content_hash = hashlib.sha256(chunk.content.encode("utf-8")).hexdigest()

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "document_id": document.document_id,
                        "source_id": source_id,
                        "document_title": document.title,
                        "section": document.section,
                        "source_path": document.source_path,
                        "source_format": document.source_format,
                        "chunk_index": chunk.chunk_index,
                        "page_number": chunk.page_number,
                        "heading_path": list(chunk.heading_path),
                        "content_hash": content_hash,
                        "content": chunk.content,
                    },
                )
            )

        # Upsert first. If the document became shorter, remove old
        # chunk IDs only after the replacement chunks are stored.
        # Only remove obsolete chunks belonging to this representation.
        self.client.upsert(
            collection_name=self.config.collection_name,
            points=points,
            wait=True,
        )

        current_ids = {str(point.id) for point in points}
        existing = self._existing_source_points(source_id)

        stale_ids = [point.id for point in existing if str(point.id) not in current_ids]

        if stale_ids:
            self.client.delete(
                collection_name=self.config.collection_name,
                points_selector=models.PointIdsList(points=stale_ids),
                wait=True,
            )

        self._invalidate_bm25_index()
        return len(points)

    def index_documents(
        self,
        documents: list[CorpusDocument],
    ) -> int:
        total_chunks = 0

        for document in documents:
            total_chunks += self.index_document(document)

        return total_chunks

    def delete_document(self, document_id: str) -> None:
        self.client.delete(
            collection_name=self.config.collection_name,
            points_selector=models.FilterSelector(
                filter=self._document_filter(document_id)
            ),
            wait=True,
        )
        self._invalidate_bm25_index()

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        section: str | None = None,
    ) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("query cannot be empty")

        if limit < 1:
            raise ValueError("limit must be positive")

        query_vector = self.embedder.embed_query(query)

        if len(query_vector) != self.config.embedding_dimension:
            raise ValueError("Query embedding dimension mismatch")

        query_filter = None
        if section is not None:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="section",
                        match=models.MatchValue(value=section),
                    )
                ]
            )

        response = self.client.query_points(
            collection_name=self.config.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )

        return [
            SearchResult(
                point_id=str(point.id),
                score=float(point.score),
                payload=point.payload or {},
            )
            for point in response.points
        ]

    def search_multi(
        self,
        queries: list[str],
        *,
        limit: int = 5,
        candidate_limit: int = 30,
        section: str | None = None,
        rrf_k: int = 60,
    ) -> list[SearchResult]:
        normalized_queries = list(
            dict.fromkeys(
                query.strip()
                for query in queries
                if isinstance(query, str) and query.strip()
            )
        )

        if not normalized_queries:
            raise ValueError("queries cannot be empty")

        if limit < 1:
            raise ValueError("limit must be positive")

        if candidate_limit < 1:
            raise ValueError("candidate_limit must be positive")

        if rrf_k < 1:
            raise ValueError("rrf_k must be positive")

        fused_scores: dict[str, float] = {}

        # document_id -> facet index -> best chunk for that facet
        facet_chunks: dict[str, dict[int, SearchResult]] = {}

        for facet_index, query in enumerate(normalized_queries):
            chunk_results = self.search(
                query,
                limit=candidate_limit,
                section=section,
            )

            seen_documents: set[str] = set()
            document_rank = 0

            for result in chunk_results:
                document_id = result.payload.get("document_id")

                if not document_id or document_id in seen_documents:
                    continue

                seen_documents.add(document_id)
                document_rank += 1

                fused_scores[document_id] = fused_scores.get(document_id, 0.0) + 1.0 / (
                    rrf_k + document_rank
                )

                # The first chunk encountered is the best-ranked chunk
                # for this document and facet.
                facet_chunks.setdefault(document_id, {})[facet_index] = result

        ranked_documents = sorted(
            fused_scores,
            key=lambda document_id: (
                -fused_scores[document_id],
                document_id,
            ),
        )

        selected_documents = ranked_documents[:limit]

        results: list[SearchResult] = []

        for document_id in selected_documents:
            seen_point_ids: set[str] = set()

            # Preserve facet order so callers can inspect which evidence
            # chunks were retrieved for each query.
            for facet_index in range(len(normalized_queries)):
                result = facet_chunks[document_id].get(facet_index)

                if result is None or result.point_id in seen_point_ids:
                    continue

                seen_point_ids.add(result.point_id)

                results.append(
                    SearchResult(
                        point_id=result.point_id,
                        score=fused_scores[document_id],
                        payload=result.payload,
                    )
                )

        return results

    def count(self) -> int:
        return self.client.count(
            collection_name=self.config.collection_name,
            exact=True,
        ).count

    def _source_id(self, document: CorpusDocument) -> str:
        identity = (
            f"{document.document_id}:"
            f"{document.source_format}:"
            f"{document.source_path}"
        )
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()

    def _source_filter(self, source_id: str) -> models.Filter:
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="source_id",
                    match=models.MatchValue(value=source_id),
                )
            ]
        )

    def _heading_path(self, content: str, chunk_content: str) -> tuple[str, ...]:
        """Find the Markdown heading hierarchy active at this chunk."""
        normalized = content.replace("\r\n", "\n").replace("\r", "\n")
        position = normalized.find(chunk_content)

        if position < 0:
            return ()

        active_headings = []

        for line in normalized[:position].splitlines():
            match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)

            if not match:
                continue

            level = len(match.group(1))
            heading = match.group(2).strip()

            active_headings = [item for item in active_headings if item[0] < level]
            active_headings.append((level, heading))

        return tuple(heading for _, heading in active_headings)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Tokenize text while retaining useful financial identifiers."""
        return re.findall(
            r"(?u)[a-z0-9]+(?:[._/-][a-z0-9]+)*",
            text.casefold(),
        )

    def _invalidate_bm25_index(self) -> None:
        self._bm25_model = None
        self._bm25_documents = []
        self._bm25_index_ready = False

    def _ensure_bm25_index(self) -> None:
        """Build the lexical index from the current Qdrant corpus."""
        if self._bm25_index_ready:
            return

        documents: list[SearchResult] = []
        tokenized_corpus: list[list[str]] = []
        offset = None

        while True:
            records, offset = self.client.scroll(
                collection_name=self.config.collection_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            for record in records:
                payload = record.payload or {}
                content = str(payload.get("content", ""))
                tokens = self._tokenize(content)

                if not tokens:
                    continue

                documents.append(
                    SearchResult(
                        point_id=str(record.id),
                        score=0.0,
                        payload=payload,
                    )
                )
                tokenized_corpus.append(tokens)

            if offset is None:
                break

        self._bm25_documents = documents
        self._bm25_model = BM25Okapi(tokenized_corpus) if tokenized_corpus else None
        self._bm25_index_ready = True

    def search_bm25(
        self,
        query: str,
        *,
        limit: int = 5,
        section: str | None = None,
    ) -> list[SearchResult]:
        """Retrieve chunks using BM25 lexical relevance."""
        if not query.strip():
            raise ValueError("query cannot be empty")

        if limit < 1:
            raise ValueError("limit must be positive")

        query_tokens = self._tokenize(query)

        if not query_tokens:
            return []

        self._ensure_bm25_index()

        if self._bm25_model is None:
            return []

        scores = self._bm25_model.get_scores(query_tokens)

        ranked = []

        for index, score in enumerate(scores):
            document = self._bm25_documents[index]
            payload = document.payload

            if section is not None and payload.get("section") != section:
                continue

            content_tokens = set(self._tokenize(str(payload.get("content", ""))))

            # Exclude chunks with no lexical overlap, even if their
            # BM25 score is zero or negative.
            if not content_tokens.intersection(query_tokens):
                continue

            ranked.append(
                SearchResult(
                    point_id=document.point_id,
                    score=float(score),
                    payload=payload,
                )
            )

        ranked.sort(key=lambda result: (-result.score, result.point_id))

        return ranked[:limit]

    @staticmethod
    def _logical_chunk_key(result: SearchResult) -> tuple[str, str]:
        """
        Identify the same logical chunk across source representations.

        Markdown and PDF representations can have different Qdrant point IDs.
        Matching document_id + content_hash lets us merge identical content
        without losing the original source metadata.
        """
        payload = result.payload
        document_id = str(payload.get("document_id", ""))
        content_hash = str(payload.get("content_hash", ""))

        if not content_hash:
            content = str(payload.get("content", ""))
            content_hash = hashlib.sha256(
                content.strip().casefold().encode("utf-8")
            ).hexdigest()

        # Fall back to point identity if the payload lacks a document ID.
        if not document_id:
            document_id = result.point_id

        return document_id, content_hash

    def search_hybrid(
        self,
        query: str,
        *,
        limit: int = 5,
        candidate_limit: int = 30,
        section: str | None = None,
        rrf_k: int = 60,
    ) -> list[SearchResult]:
        """
        Retrieve with dense and BM25 search, then fuse rankings using RRF.

        Exact duplicate chunks across source formats are counted once per
        ranking and represented by one result with its original metadata.
        """
        if not query.strip():
            raise ValueError("query cannot be empty")

        if limit < 1:
            raise ValueError("limit must be positive")

        if candidate_limit < 1:
            raise ValueError("candidate_limit must be positive")

        if rrf_k < 1:
            raise ValueError("rrf_k must be positive")

        dense_results = self.search(
            query,
            limit=candidate_limit,
            section=section,
        )
        bm25_results = self.search_bm25(
            query,
            limit=candidate_limit,
            section=section,
        )

        rankings = (dense_results, bm25_results)

        fused_scores: dict[tuple[str, str], float] = {}
        result_by_key: dict[tuple[str, str], SearchResult] = {}

        for ranking in rankings:
            seen_in_ranking: set[tuple[str, str]] = set()
            logical_rank = 0

            for result in ranking:
                key = self._logical_chunk_key(result)

                # A duplicate representation must not consume another rank.
                if key in seen_in_ranking:
                    continue

                seen_in_ranking.add(key)
                logical_rank += 1

                fused_scores[key] = fused_scores.get(key, 0.0) + (
                    1.0 / (rrf_k + logical_rank)
                )

                # Dense results are processed first. Retain their payload
                # when the same logical chunk is also found by BM25.
                result_by_key.setdefault(key, result)

        ranked_keys = sorted(
            fused_scores,
            key=lambda key: (-fused_scores[key], key[0], key[1]),
        )

        return [
            SearchResult(
                point_id=result_by_key[key].point_id,
                score=fused_scores[key],
                payload=result_by_key[key].payload,
            )
            for key in ranked_keys[:limit]
        ]

    def _get_reranker(self) -> CrossEncoderReranker:
        if self._reranker is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._reranker = TextCrossEncoder(
                model_name="Xenova/ms-marco-MiniLM-L-6-v2"
            )

        return self._reranker

    def rerank_results(
        self,
        query: str,
        candidates: list[SearchResult],
        *,
        limit: int = 5,
    ) -> list[SearchResult]:
        """Rerank an existing candidate pool with a cross-encoder."""
        if not query.strip():
            raise ValueError("query cannot be empty")

        if limit < 1:
            raise ValueError("limit must be positive")

        if not candidates:
            return []

        documents = [str(result.payload.get("content", "")) for result in candidates]
        scores = list(self._get_reranker().rerank(query, documents))

        if len(scores) != len(candidates):
            raise RuntimeError(
                "Cross-encoder score count does not match candidate count"
            )

        ranked = sorted(
            zip(candidates, scores),
            key=lambda item: (-float(item[1]), item[0].point_id),
        )

        return [
            SearchResult(
                point_id=result.point_id,
                score=float(score),
                payload=result.payload,
            )
            for result, score in ranked[:limit]
        ]

    def search_hybrid_reranked(
        self,
        query: str,
        *,
        limit: int = 5,
        candidate_limit: int = 30,
        section: str | None = None,
        rrf_k: int = 60,
    ) -> list[SearchResult]:
        """Retrieve with dense + BM25 RRF, then apply cross-encoder reranking."""
        if not query.strip():
            raise ValueError("query cannot be empty")

        if limit < 1:
            raise ValueError("limit must be positive")

        if candidate_limit < limit:
            raise ValueError("candidate_limit must be greater than or equal to limit")

        candidates = self.search_hybrid(
            query,
            limit=candidate_limit,
            candidate_limit=candidate_limit,
            section=section,
            rrf_k=rrf_k,
        )

        return self.rerank_results(query, candidates, limit=limit)

    def search_multi_hybrid_reranked(
        self,
        queries: list[str],
        *,
        limit: int = 5,
        candidate_limit: int = 30,
        section: str | None = None,
        rrf_k: int = 60,
    ) -> list[SearchResult]:
        """
        Retrieve each query using hybrid search and cross-encoder reranking,
        then fuse the chunk rankings using reciprocal-rank fusion.
        """
        normalized_queries = list(
            dict.fromkeys(
                query.strip()
                for query in queries
                if isinstance(query, str) and query.strip()
            )
        )

        if not normalized_queries:
            raise ValueError("queries cannot be empty")

        if limit < 1:
            raise ValueError("limit must be positive")

        if candidate_limit < limit:
            raise ValueError("candidate_limit must be greater than or equal to limit")

        if rrf_k < 1:
            raise ValueError("rrf_k must be positive")

        fused_scores: dict[tuple[str, str], float] = {}
        result_by_key: dict[tuple[str, str], SearchResult] = {}

        for query in normalized_queries:
            ranking = self.search_hybrid_reranked(
                query,
                limit=candidate_limit,
                candidate_limit=candidate_limit,
                section=section,
                rrf_k=rrf_k,
            )

            seen_in_ranking: set[tuple[str, str]] = set()
            logical_rank = 0

            for result in ranking:
                key = self._logical_chunk_key(result)

                # Duplicate representations must not consume another rank.
                if key in seen_in_ranking:
                    continue

                seen_in_ranking.add(key)
                logical_rank += 1

                fused_scores[key] = fused_scores.get(key, 0.0) + (
                    1.0 / (rrf_k + logical_rank)
                )

                # Keep the first encountered source representation.
                result_by_key.setdefault(key, result)

        ranked_keys = sorted(
            fused_scores,
            key=lambda key: (-fused_scores[key], key[0], key[1]),
        )

        return [
            SearchResult(
                point_id=result_by_key[key].point_id,
                score=fused_scores[key],
                payload=result_by_key[key].payload,
            )
            for key in ranked_keys[:limit]
        ]
