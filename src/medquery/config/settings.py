from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "MedQuery"
    environment: str = "development"

    embedding_model: str = (
        "sentence-transformers/all-MiniLM-L6-v2"
    )


    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2" 
    citation_verifier_model: str = "cross-encoder/nli-deberta-v3-small"
    citation_verifier_enabled: bool = False

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "medquery"

    medquad_data_dir: str = "data/raw/MedQuAD"
    ncbi_email: str | None = None
    ncbi_api_key: str | None = None

    groq_api_key: str | None = None
    groq_model: str = "openai/gpt-oss-20b"


    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
