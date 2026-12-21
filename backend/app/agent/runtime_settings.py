import sqlite3
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator
from pymysql import err
from pymysql.constants import ER

from app.agent.context import (
    COMPACTION_HIGH_WATERMARK_PERCENT,
    COMPACTION_LOW_WATERMARK_PERCENT,
    COMPACTION_MIN_RECENT_TURNS,
)
from app.db import connect
from app.integrations import model
from app.integrations.model_budget import (
    MAX_CONTEXT_TOKENS,
    MAX_OUTPUT_TOKENS,
    MIN_CONTEXT_TOKENS,
    MIN_INPUT_BUDGET_TOKENS,
    MIN_OUTPUT_TOKENS,
    ContextTokens,
    OutputTokens,
    validate_input_budget,
)

_SETTINGS_ID = "default"


class AgentConfigUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    context_tokens: ContextTokens
    output_tokens: OutputTokens

    @model_validator(mode="after")
    def validate_budget(self):
        validate_input_budget(self.context_tokens, self.output_tokens)
        return self


class AgentConfigView(BaseModel):
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    mode: Literal["demo", "model"]
    model_provider: Literal["responses", "openai", "anthropic"]
    model_name: str
    context_tokens: int
    output_tokens: int
    input_budget_tokens: int
    default_context_tokens: int
    default_output_tokens: int
    source: Literal["env", "override"]
    updated_at: datetime | None
    compaction_high_watermark_percent: int = COMPACTION_HIGH_WATERMARK_PERCENT
    compaction_low_watermark_percent: int = COMPACTION_LOW_WATERMARK_PERCENT
    compaction_min_recent_turns: int = COMPACTION_MIN_RECENT_TURNS
    compaction_trigger_tokens: int
    compaction_target_tokens: int
    min_context_tokens: int = MIN_CONTEXT_TOKENS
    max_context_tokens: int = MAX_CONTEXT_TOKENS
    min_output_tokens: int = MIN_OUTPUT_TOKENS
    max_output_tokens: int = MAX_OUTPUT_TOKENS
    min_input_budget_tokens: int = MIN_INPUT_BUDGET_TOKENS


def _read_override() -> dict | None:
    try:
        with connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT context_tokens, output_tokens, updated_at
                FROM agent_runtime_settings WHERE id = %s
                """,
                (_SETTINGS_ID,),
            )
            return cursor.fetchone()
    except sqlite3.OperationalError as error:
        if str(error) != "no such table: agent_runtime_settings":
            raise
    except (err.ProgrammingError, err.OperationalError) as error:
        if error.args[0] not in (ER.NO_SUCH_TABLE, ER.BAD_DB_ERROR):
            raise
    return None


def _resolve(
    defaults: model.AgentSettings,
) -> tuple[model.AgentSettings, datetime | None]:
    row = _read_override()
    if row is not None:
        overrides = {
            field: row[field]
            for field in ("context_tokens", "output_tokens")
            if row[field] is not None
        }
        if overrides:
            try:
                budget = AgentConfigUpdate.model_validate(
                    {
                        "context_tokens": defaults.context_tokens,
                        "output_tokens": defaults.output_tokens,
                    }
                    | overrides
                )
            except ValidationError:
                # A partial override can become invalid when the environment changes.
                pass
            else:
                return (
                    defaults.model_copy(update=budget.model_dump()),
                    row["updated_at"].replace(tzinfo=UTC),
                )
    return defaults.model_copy(), None


def effective_agent_settings(
    defaults: model.AgentSettings | None = None,
) -> model.AgentSettings:
    config, _ = _resolve(defaults if defaults is not None else model.settings())
    return config


def _view(
    defaults: model.AgentSettings,
    context_tokens: int,
    output_tokens: int,
    updated_at: datetime | None = None,
) -> AgentConfigView:
    budget = context_tokens - output_tokens
    return AgentConfigView(
        mode=defaults.mode,
        model_provider=defaults.model_provider,
        model_name=defaults.model_name,
        context_tokens=context_tokens,
        output_tokens=output_tokens,
        input_budget_tokens=budget,
        default_context_tokens=defaults.context_tokens,
        default_output_tokens=defaults.output_tokens,
        source="env" if updated_at is None else "override",
        updated_at=updated_at,
        compaction_trigger_tokens=budget * COMPACTION_HIGH_WATERMARK_PERCENT // 100,
        compaction_target_tokens=budget * COMPACTION_LOW_WATERMARK_PERCENT // 100,
    )


def read_agent_config() -> AgentConfigView:
    defaults = model.settings()
    config, updated_at = _resolve(defaults)
    return _view(defaults, config.context_tokens, config.output_tokens, updated_at)


def save_agent_config(budget: AgentConfigUpdate) -> AgentConfigView:
    defaults = model.settings()
    with connect() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO agent_runtime_settings (id, context_tokens, output_tokens, updated_at)
            VALUES (%s, %s, %s, UTC_TIMESTAMP(6)) AS incoming
            ON DUPLICATE KEY UPDATE context_tokens = incoming.context_tokens,
                output_tokens = incoming.output_tokens, updated_at = incoming.updated_at
            """,
            (_SETTINGS_ID, budget.context_tokens, budget.output_tokens),
        )
        cursor.execute(
            "SELECT updated_at FROM agent_runtime_settings WHERE id = %s",
            (_SETTINGS_ID,),
        )
        updated_at = cursor.fetchone()["updated_at"].replace(tzinfo=UTC)
        connection.commit()
    return _view(defaults, budget.context_tokens, budget.output_tokens, updated_at)


def reset_agent_config() -> AgentConfigView:
    defaults = model.settings()
    with connect() as connection, connection.cursor() as cursor:
        cursor.execute(
            "DELETE FROM agent_runtime_settings WHERE id = %s", (_SETTINGS_ID,)
        )
        connection.commit()
    return _view(defaults, defaults.context_tokens, defaults.output_tokens)
