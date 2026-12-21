import os
import uuid
from typing import Literal
from dotenv import load_dotenv
from google import genai
from google.genai import types
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)
from contextual_rag_poc.schemas import ContextualChunk, IndexMode, SearchHit

load_dotenv()

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768
COLLECTION_NAME = "contextual_rag_poc"

_gemini = genai.Client()


def embed_texts(
    texts: list[str],
    task_type: Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"] = "RETRIEVAL_DOCUMENT",
) -> list[list[float]]:
    """Batch mein saare texts ko Gemini Cloud se 768-dim vectors mein badalta hai."""
    response = _gemini.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=EMBEDDING_DIM,
        ),
    )
    return [list(item.values) for item in response.embeddings]


class QdrantCloudStore:
    def __init__(self) -> None:
        self._client = QdrantClient(
            url=os.environ["QDRANT_URL"],
            api_key=os.environ["QDRANT_API_KEY"],
        )
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if not self._client.collection_exists(COLLECTION_NAME):
            self._client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
            )
            # 'raw' vs 'contextual' filter fast karne ke liye payload index
            self._client.create_payload_index(
                collection_name=COLLECTION_NAME,
                field_name="mode",
                field_schema=PayloadSchemaType.KEYWORD,
            )

    def upsert_chunks(self, chunks: list[ContextualChunk]) -> None:
        if not chunks:
            return
        vectors = embed_texts([c.indexed_text for c in chunks], task_type="RETRIEVAL_DOCUMENT")
        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id)),
                vector=vector,
                payload=chunk.model_dump(),
            )
            for chunk, vector in zip(chunks, vectors)
        ]
        self._client.upsert(collection_name=COLLECTION_NAME, points=points)

    def search(self, query: str, mode: IndexMode, top_k: int = 1) -> list[SearchHit]:
        query_vec = embed_texts([query], task_type="RETRIEVAL_QUERY")[0]
        response = self._client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vec,
            query_filter=Filter(
                must=[FieldCondition(key="mode", match=MatchValue(value=mode))]
            ),
            limit=top_k,
        )
        return [
            SearchHit(
                chunk_id=str(p.payload.get("chunk_id", "")),
                mode=mode,
                score=round(float(p.score), 4),
                indexed_text=str(p.payload.get("indexed_text", "")),
            )
            for p in response.points
            if p.payload
        ]