"""
Configuration management for Documentation Assistant.
Uses pydantic-settings for environment variable loading.
"""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Project paths
    project_root: Path = Field(default_factory=lambda: Path(__file__).parent)
    data_dir: Path = Field(default=Path("data"))
    raw_data_dir: Path = Field(default=Path("data/raw"))
    processed_data_dir: Path = Field(default=Path("data/processed"))
    index_dir: Path = Field(default=Path("data/index"))
    models_cache_dir: Path = Field(default=Path("models_cache"))

    # Embedding model settings
    embedding_model_name: str = "intfloat/multilingual-e5-small"
    embedding_dimension: int = 384
    embedding_batch_size: int = 32

    # LLM settings
    llm_model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    llm_max_new_tokens: int = 256
    llm_temperature: float = 0.7
    llm_top_p: float = 0.9
    llm_device: Literal["cuda", "cpu", "mps"] = "cpu"

    # Chunking settings
    chunk_size: int = 512
    chunk_overlap: int = 50

    # Retrieval settings
    retrieval_top_k: int = 5
    reranker_top_k: int = 20
    use_reranker: bool = True
    reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Documentation source
    docs_base_url: str = "https://huggingface.co/docs/transformers/"
    docs_rate_limit: float = 1.0  # seconds between requests

    # API settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 1
    api_timeout: int = 30

    # MLflow settings
    mlflow_tracking_uri: str = "file:./mlruns"
    mlflow_experiment_name: str = "documentation_assistant"

    # Logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_file: str = "logs/app.log"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._create_directories()

    def _create_directories(self) -> None:
        """Create necessary directories if they don't exist."""
        directories = [
            self.data_dir,
            self.raw_data_dir,
            self.processed_data_dir,
            self.index_dir,
            self.models_cache_dir,
            Path("logs"),
            Path("mlruns"),
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)


# Global settings instance
settings = Settings()
