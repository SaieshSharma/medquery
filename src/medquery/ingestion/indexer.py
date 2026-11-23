from medquery.config.settings import settings
from medquery.embeddings.model import EmbeddingModel
from medquery.retrieval.qdrant_store import QdrantVectorStore
from medquery.schemas.chunk import Chunk

BATCH_SIZE = 64


def index_chunks(chunks: list[Chunk]) -> None:
    if not chunks:
        print("No chunks to index.")
        return

    print("Loading embedding model...")
    embedding_model = EmbeddingModel(settings.embedding_model)
    vector_size = len(embedding_model.embed("test"))

    vector_store = QdrantVectorStore(
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
        vector_size=vector_size,
    )
    vector_store.ensure_collection()

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        vectors = embedding_model.embed_batch(
            [chunk.text for chunk in batch]
        )
        points = []

        for chunk, vector in zip(batch, vectors):
            payload = {
                "text": chunk.text,
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "source": chunk.source,
                **chunk.metadata,
            }
            points.append((chunk.chunk_id, vector, payload))

        vector_store.upsert_batch(points)
        processed = min(start + BATCH_SIZE, len(chunks))
        print(f"Processed {processed}/{len(chunks)} chunks")

    print("Indexing completed successfully.")
