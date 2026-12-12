"""Retrieval from a Databricks Vector Search index (Delta Sync, managed embeddings)."""

from __future__ import annotations

from dataclasses import dataclass, asdict

from databricks.sdk import WorkspaceClient

RETURN_COLUMNS = ["chunk_id", "source", "content"]


@dataclass
class Chunk:
    chunk_id: int | None
    source: str
    content: str
    score: float | None

    def as_prompt_text(self) -> str:
        # Same layout the original FAISS retriever produced, so the prompt behaves the same.
        return f"Content:\n{self.content}\n\nMetadata:\n{{'source': '{self.source}'}}"

    def to_dict(self) -> dict:
        return asdict(self)


class VectorSearchRetriever:
    def __init__(self, client: WorkspaceClient, index_name: str, query_type: str = "HYBRID"):
        self.client = client
        self.index_name = index_name
        self.query_type = query_type

    def retrieve(self, query: str, k: int = 2) -> list[Chunk]:
        response = self.client.vector_search_indexes.query_index(
            index_name=self.index_name,
            columns=RETURN_COLUMNS,
            query_text=query,
            num_results=k,
            query_type=self.query_type,
        )
        return _parse_response(response)


def _parse_response(response) -> list[Chunk]:
    """Turn a QueryVectorIndexResponse into Chunks.

    Rows come back as lists ordered like manifest.columns, with the similarity
    score appended as the last column.
    """
    if response is None or response.result is None or not response.result.data_array:
        return []

    names = [c.name for c in (response.manifest.columns or [])]
    chunks: list[Chunk] = []
    for row in response.result.data_array:
        record = dict(zip(names, row))
        chunk_id = record.get("chunk_id")
        score = record.get("score")
        chunks.append(
            Chunk(
                # Vector Search may return numeric columns as floats or strings ("12.0").
                chunk_id=int(float(chunk_id)) if chunk_id is not None else None,
                source=record.get("source") or "",
                content=record.get("content") or "",
                score=float(score) if score is not None else None,
            )
        )
    return chunks
