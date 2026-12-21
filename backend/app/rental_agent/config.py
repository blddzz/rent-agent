from functools import lru_cache
from typing import Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.db import DatabaseSettings


class V2DatabaseSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RENT_V2_DB_",
        env_file=".env",
        extra="ignore",
        hide_input_in_errors=True,
    )

    backend: Literal["sqlite", "mysql"] = "sqlite"
    sqlite_path: str = "../.local/rent_agent_v2.db"
    auto_init: bool = True
    seed_demo: bool = False
    host: str = "127.0.0.1"
    port: int = Field(default=3307, ge=1, le=65535)
    name: str = "rent_agent_v2"
    user: str = "rent_agent"
    password: SecretStr | None = None

    @model_validator(mode="after")
    def require_mysql_password(self) -> Self:
        if self.backend == "mysql" and (
            self.password is None or not self.password.get_secret_value()
        ):
            raise ValueError("RENT_V2_DB_PASSWORD is required for MySQL")
        return self

    def to_database_settings(self) -> DatabaseSettings:
        return DatabaseSettings(
            _env_file=None,
            backend=self.backend,
            sqlite_path=self.sqlite_path,
            auto_init=self.auto_init,
            seed_demo=self.seed_demo,
            host=self.host,
            port=self.port,
            name=self.name,
            user=self.user,
            password=self.password,
        )


@lru_cache
def get_v2_database_settings() -> V2DatabaseSettings:
    return V2DatabaseSettings()
