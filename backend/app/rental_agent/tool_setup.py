"""V2 tool registry and context policy assembly."""

from __future__ import annotations

from app.agent_core import ContextPolicy, ToolRegistry
from app.db import DatabaseSettings
from app.llm import ModelProvider
from app.rental.candidate_facts import CandidateFactsService
from app.rental_agent.approval_setup import (
    register_listing_write_tools,
    register_preference_tools,
)
from app.rental_agent.candidate_setup import create_candidate_service
from app.rental_agent.candidate_tools import register_candidate_compare_tool
from app.rental_agent.context import RentalContextPolicy
from app.rental_agent.knowledge import (
    V2KnowledgeService,
    register_rental_knowledge_tool,
)
from app.rental_agent.search import (
    PlatformSearchPort,
    register_search_tools,
)
from app.rental_agent.viewing_writes import register_viewing_tools


def build_v2_tool_registry(
    *,
    db_settings: DatabaseSettings,
    knowledge_service: V2KnowledgeService,
    platform_search: PlatformSearchPort | None = None,
    knowledge_model_provider: ModelProvider | None = None,
    allow_online_embeddings: bool | None = None,
    candidate_service: CandidateFactsService | None = None,
) -> ToolRegistry:
    """Assemble V2 tools bound per call to ToolExecutionContext.scope_id."""
    registry = ToolRegistry()
    register_search_tools(
        registry,
        db_settings=db_settings,
        platform_search=platform_search,
    )
    register_candidate_compare_tool(
        registry, candidate_service or create_candidate_service(db_settings)
    )
    register_rental_knowledge_tool(
        registry,
        db_settings=db_settings,
        service=knowledge_service,
        model_provider=knowledge_model_provider,
        allow_online_embeddings=allow_online_embeddings,
    )
    register_preference_tools(registry)
    register_listing_write_tools(registry)
    register_viewing_tools(registry, db_settings=db_settings)
    return registry


def build_v2_context_policy(*, db_settings: DatabaseSettings) -> ContextPolicy:
    """Build the dynamic context policy supplying long-term workspace facts."""
    return RentalContextPolicy(db_settings=db_settings)
