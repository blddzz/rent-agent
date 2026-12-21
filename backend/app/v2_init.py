from app.rental_agent.config import get_v2_database_settings
from app.rental_agent.db_init import (
    V2_RENTAL_SCHEMA_MIGRATION,
    initialize_v2_database,
)
from app.rental_agent.vectors import resolve_v2_chroma_path


def main() -> None:
    settings = get_v2_database_settings()
    chroma_path = resolve_v2_chroma_path()
    initialize_v2_database(settings)
    target = settings.sqlite_path if settings.backend == "sqlite" else settings.name
    print(
        f"V2 数据库初始化完成：backend={settings.backend}, target={target}, "
        f"migration=v{V2_RENTAL_SCHEMA_MIGRATION.version}:{V2_RENTAL_SCHEMA_MIGRATION.name}, "
        f"chroma={chroma_path.name}"
    )


if __name__ == "__main__":
    main()
