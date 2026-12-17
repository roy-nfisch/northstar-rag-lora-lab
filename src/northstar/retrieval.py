"""Dense retrieval with an isolated, real in-memory Qdrant index."""

from dataclasses import asdict, dataclass
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from .ingestion import Chunk, chunk_document
from .settings import Settings


@dataclass(frozen=True)
class Hit:
    """Pair a retrieved policy chunk with its similarity score."""

    chunk: Chunk
    score: float


class Retriever:
    """Build and query the local policy vector index."""

    def __init__(self, documents, settings: Settings, encoder=None):
        """Build an isolated index; never truncate encoder inputs."""
        self.encoder = encoder or SentenceTransformer(
            settings.embedding_model,
            revision=settings.embedding_revision,
            device="cpu",
            trust_remote_code=False,
        )
        self.source_hashes = {doc.document_id: doc.source_hash for doc in documents}
        self.max_input_tokens = self.encoder.max_seq_length
        if settings.chunk_tokens > self.max_input_tokens:
            raise ValueError("chunk_tokens exceeds the embedding model's input limit")
        self.chunks = [
            chunk
            for doc in documents
            for chunk in chunk_document(
                doc,
                self._token_count,
                settings.chunk_tokens,
            )
        ]
        if not self.chunks:
            raise ValueError("Cannot index an empty corpus")
        vectors = self._encode([chunk.encoder_input for chunk in self.chunks])
        self.client = QdrantClient(":memory:")
        self.client.create_collection(
            "policies",
            vectors_config=models.VectorParams(
                size=len(vectors[0]), distance=models.Distance.COSINE
            ),
        )
        self.client.upsert(
            "policies",
            points=[
                models.PointStruct(
                    id=str(
                        uuid5(NAMESPACE_URL, f"{chunk.document_id}:{chunk.position}")
                    ),
                    vector=vector.tolist(),
                    payload=asdict(chunk),
                )
                for chunk, vector in zip(self.chunks, vectors, strict=True)
            ],
        )

    def _token_count(self, text: str) -> int:
        return len(self.encoder.tokenizer.encode(text, truncation=False))

    def _encode(self, texts: list[str]) -> np.ndarray:
        if any(self._token_count(text) > self.max_input_tokens for text in texts):
            raise ValueError("Embedding input exceeds the model limit; no truncation")
        vectors = np.asarray(
            self.encoder.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        )
        if (
            vectors.ndim != 2
            or vectors.shape[0] != len(texts)
            or vectors.shape[1] == 0
            or not np.isfinite(vectors).all()
        ):
            raise ValueError("Embedding model returned invalid vectors")
        return vectors

    def search(self, question: str, top_k: int) -> list[Hit]:
        """Return the highest-scoring policy chunks for a question."""
        if not question.strip() or top_k < 1:
            raise ValueError("A question and positive top_k are required")
        vector = self._encode([question])[0]
        points = self.client.query_points(
            "policies", query=vector.tolist(), limit=top_k
        ).points
        return [Hit(Chunk(**point.payload), point.score) for point in points]

    def close(self):
        """Release the local Qdrant client."""
        self.client.close()
