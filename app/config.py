from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    anthropic_api_key: str
    claude_model: str = "claude-sonnet-4-6"
    embedding_model: str = "all-MiniLM-L6-v2"

    chroma_persist_dir: str = "./chroma_db"
    chroma_collection_name: str = "documents"

    chunk_size: int = 800
    chunk_overlap: int = 150
    retrieval_top_k: int = 5

    max_conversation_history: int = 10
    app_name: str = "DocuMind"
    version: str = "1.0.0"


@lru_cache
def get_settings() -> Settings:
    return Settings()
