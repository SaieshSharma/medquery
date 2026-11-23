import argparse
from urllib.error import URLError
from xml.etree.ElementTree import ParseError

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException

from medquery.config.settings import settings
from medquery.ingestion.chunker import chunk_documents
from medquery.ingestion.indexer import index_chunks
from medquery.ingestion.pubmed import fetch_pubmed_documents


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch PubMed abstracts and add them to MedQuery."
    )
    parser.add_argument(
        "--query",
        required=True,
        help="PubMed search query, for example: diabetes AND treatment",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=100,
        help="Maximum PubMed records to fetch (default: 100, max: 10000).",
    )
    parser.add_argument(
        "--email",
        default=settings.ncbi_email,
        help="Contact email for NCBI (or set NCBI_EMAIL in .env).",
    )
    args = parser.parse_args()

    if not args.email:
        parser.error("Provide --email or set NCBI_EMAIL in .env.")

    try:
        QdrantClient(url=settings.qdrant_url).get_collections()
    except ResponseHandlingException:
        parser.exit(
            1,
            "Qdrant is unavailable. Start it with "
            "docker compose -f docker/qdrant/docker-compose.yml up -d, "
            "then retry.\n",
        )

    try:
        documents = fetch_pubmed_documents(
            query=args.query,
            max_results=args.max_results,
            email=args.email,
            api_key=settings.ncbi_api_key,
        )
    except (OSError, ParseError, ValueError) as error:
        parser.exit(1, f"PubMed ingestion failed: {error}\n")

    print(f"Fetched {len(documents)} PubMed abstracts.")
    chunks = chunk_documents(documents)
    print(f"Created {len(chunks)} chunks.")
    try:
        index_chunks(chunks)
    except ResponseHandlingException:
        parser.exit(
            1,
            "Qdrant became unavailable during indexing. Check the Qdrant "
            "service and retry the same command.\n",
        )


if __name__ == "__main__":
    main()
