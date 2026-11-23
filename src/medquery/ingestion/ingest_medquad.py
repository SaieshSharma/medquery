from pathlib import Path

from medquery.config.settings import settings
from medquery.ingestion.chunker import chunk_documents
from medquery.ingestion.indexer import index_chunks
from medquery.ingestion.medquad import load_medquad


def main() -> None:
    print("Loading MedQuAD dataset...")

    documents = load_medquad(
        data_dir=Path(settings.medquad_data_dir),
        require_answers=True,
    )

    print(f"Loaded {len(documents)} documents.")

    print("Creating chunks...")

    chunks = chunk_documents(documents)

    print(f"Created {len(chunks)} chunks.")

    index_chunks(chunks)

    print("\nMedQuAD ingestion completed successfully.")


if __name__ == "__main__":
    main()
