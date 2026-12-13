from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    azure_blob_account_url: str
    azure_blob_sas_token: str
    azure_blob_container: str

    qdrant_url: str
    qdrant_api_key: str
    qdrant_collection: str

    embed_model: str
    embed_device: str = "mps"
    embed_batch_size: int = 4

    render_dpi: int = 150

    prefetch_limit: int = 100
    top_k: int = 3

    vllm_base_url: str
    vllm_api_key: str = "EMPTY"
    vllm_model: str
    vllm_max_tokens: int = 1024
    vllm_temperature: float = 0.0