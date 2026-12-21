"""Composition of V2 candidate source verification and map dependencies."""

import json
import os

import httpx

from app.db import DatabaseSettings
from app.integrations.listing_source_errors import ListingSourceError
from app.integrations.listing_sources import get_listing_source_orchestrator
from app.integrations.maps import get_map_provider
from app.rental import listings
from app.rental.candidate_facts import (
    DEFAULT_TTL,
    CandidateFactsService,
    VerificationFact,
)


def _is_timeout(error: BaseException) -> bool:
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (TimeoutError, httpx.TimeoutException)):
            return True
        current = current.__cause__ or current.__context__
    return False


def fetch_candidate_fact(record: listings.Listing) -> VerificationFact:
    try:
        fresh = get_listing_source_orchestrator().lookup_candidate(record)
    except (ListingSourceError, TimeoutError, httpx.TimeoutException) as error:
        if _is_timeout(error):
            return VerificationFact(status="timeout")
        if isinstance(error, ListingSourceError):
            if error.code == "source_offer_off_market":
                return VerificationFact(status="off_market")
            if error.code in ("source_offer_missing", "source_not_found"):
                return VerificationFact(status="not_found")
        return VerificationFact(status="unavailable")
    return (
        VerificationFact(status="verified", listing=fresh)
        if fresh
        else VerificationFact(status="not_found")
    )


def create_candidate_service(db: DatabaseSettings) -> CandidateFactsService:
    # Process configuration is explicit; no dotenv file is read here.
    ttl = dict(DEFAULT_TTL)
    raw = os.environ.get("RENT_CANDIDATE_CACHE_SECONDS")
    if raw:
        overrides = json.loads(raw)
        if not isinstance(overrides, dict):
            raise ValueError(
                "RENT_CANDIDATE_CACHE_SECONDS 必须为来源到秒数的 JSON 对象"
            )
        for provider, seconds in overrides.items():
            if (
                provider not in ttl
                or type(seconds) not in (int, float)
                or not 0 <= seconds <= 3600
            ):
                raise ValueError("候选核验缓存配置无效")
            ttl[provider] = seconds
    return CandidateFactsService(
        db, fetch_candidate_fact, map_provider=get_map_provider(), ttl_by_provider=ttl
    )
