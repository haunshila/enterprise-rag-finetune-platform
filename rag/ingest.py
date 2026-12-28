from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "enterprise_docs")
MANIFEST_PATH = Path("data/raw/manifest.json")

DENSE_MODEL_NAME = "BAAI/bge-small-en-v1.5"   # 384-dim fast local embeddings
SPARSE_MODEL_NAME = "Qdrant/bm25"            # Exact keyword / BM25 scoring
DENSE_DIM = 384
MAX_CHARS = 1400
OVERLAP_CHARS = 200
BATCH_SIZE = 64


def chunk_markdown(text: str, doc_id: str) -> list[dict]:
    """Split Markdown by headings, then apply overlapping windows to long sections."""
    sections = re.split(r"(?m)^(#{1,3}\s+.+)$", text.strip())
    parsed_sections: list[tuple[str, str]] = []

    current_heading = "Overview"
    for part in sections:
        part = part.strip()
        if not part:
            continue
        if re.match(r"^#{1,3}\s+", part):
            current_heading = re.sub(r"^#{1,3}\s+", "", part).strip()
        else:
            parsed_sections.append((current_heading, part))

    chunks: list[dict] = []
    chunk_idx = 0

    for heading, body in parsed_sections:
        start = 0
        body_len = len(body)
        while start < body_len:
            end = min(start + MAX_CHARS, body_len)
            if end < body_len:
                split_at = body.rfind("\n\n", start + MAX_CHARS // 2, end)
                if split_at == -1:
                    split_at = body.rfind("\n", start + MAX_CHARS // 2, end)
                if split_at != -1:
                    end = split_at

            segment = body[start:end].strip()
            if len(segment) >= 60:
                contextual_text = f"Document: {doc_id} | Section: {heading}\n\n{segment}"
                chunks.append(
                    {
                        "chunk_id": f"{doc_id}:c{chunk_idx}",
                        "section": heading,
                        "text": contextual_text,
                    }
                )
                chunk_idx += 1

            if end >= body_len:
                break
            start = max(end - OVERLAP_CHARS, start + 1)

    return chunks


def recreate_collection(client: QdrantClient, collection_name: str) -> None:
    """Create hybrid dense+BM25 collection and keyword payload index for RBAC."""
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)

    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": models.VectorParams(
                size=DENSE_DIM,
                distance=models.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            "bm25": models.SparseVectorParams(
                modifier=models.Modifier.IDF,
            )
        },
    )

    client.create_payload_index(
        collection_name=collection_name,
        field_name="allowed_roles",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )
    client.create_payload_index(
        collection_name=collection_name,
        field_name="doc_id",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )


def ingest() -> None:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Missing {MANIFEST_PATH}. Run `uv run python scripts/fetch_open_docs.py` first."
        )

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    records: list[dict] = []

    for doc in manifest:
        path = Path(doc["path"])
        if not path.exists():
            print(f"[WARN] Missing file: {path}")
            continue
        raw_text = path.read_text(encoding="utf-8")
        for chunk in chunk_markdown(raw_text, doc["doc_id"]):
            records.append(
                {
                    "doc_id": doc["doc_id"],
                    "chunk_id": chunk["chunk_id"],
                    "section": chunk["section"],
                    "text": chunk["text"],
                    "allowed_roles": doc["allowed_roles"],
                    "source_url": doc["source_url"],
                }
            )

    print(f"Prepared {len(records)} chunks from {len(manifest)} documents.")
    print(f"Loading embedding models ({DENSE_MODEL_NAME}, {SPARSE_MODEL_NAME})...")
    dense_model = TextEmbedding(model_name=DENSE_MODEL_NAME)
    sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)

    client = QdrantClient(url=QDRANT_URL)
    recreate_collection(client, COLLECTION_NAME)

    texts = [r["text"] for r in records]
    dense_vecs = list(dense_model.embed(texts))
    sparse_vecs = list(sparse_model.embed(texts))

    points: list[models.PointStruct] = []
    for rec, d_vec, s_vec in zip(records, dense_vecs, sparse_vecs, strict=True):
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, rec["chunk_id"]))
        points.append(
            models.PointStruct(
                id=point_id,
                vector={
                    "dense": d_vec.tolist(),
                    "bm25": models.SparseVector(
                        indices=s_vec.indices.tolist(),
                        values=s_vec.values.tolist(),
                    ),
                },
                payload=rec,
            )
        )

    for i in range(0, len(points), BATCH_SIZE):
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points[i : i + BATCH_SIZE],
            wait=True,
        )

    info = client.get_collection(COLLECTION_NAME)
    print(
        f"Indexed {info.points_count} hybrid chunks into '{COLLECTION_NAME}' "
        f"(status={info.status})."
    )


if __name__ == "__main__":
    ingest()