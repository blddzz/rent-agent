from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_CHROMA_PATH = "../.local/chroma"


class VectorSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RENT_AGENT_",
        env_file=".env",
        extra="ignore",
        hide_input_in_errors=True,
    )

    chroma_path: str = DEFAULT_CHROMA_PATH


@lru_cache
def get_vector_settings() -> VectorSettings:
    return VectorSettings()
