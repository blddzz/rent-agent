"""Reusable offline fixtures (local embeddings, sanitized platform search) for V2 tests."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, date, datetime
from threading import Event, Lock
from time import sleep

from pydantic import HttpUrl

from app.integrations.embeddings import EmbeddingClient, RagEmbeddingSettings
from app.integrations.listing_sources import (
    ExternalSearchQuery,
    ExternalSearchResult,
    ExternalSearchStarted,
    ExternalSourceResult,
    SourceStatus,
)
from app.rental import listings


def make_local_embedding_client() -> EmbeddingClient:
    """Create a deterministic local-only EmbeddingClient that never calls the network."""
    return EmbeddingClient(
        RagEmbeddingSettings(
            _env_file=None,
            embedding_provider="local",
            embedding_api_key=None,
            rerank_enabled=False,
        )
    )


def build_sanitized_platform_offers() -> list[listings.Listing]:
    now = datetime(2026, 12, 16, 4, 0, tzinfo=UTC)
    snapshot = date(2026, 12, 16)
    return [
        listings.Listing(
            id="off_hz_xh_4200",
            title="示例·西湖文三路一居",
            city="杭州",
            district="西湖区",
            monthly_rent_cny=4200,
            min_lease_months=6,
            address="西湖区示例路101号",
            source_kind="external",
            source_name="示例公寓",
            snapshot_date=snapshot,
            external_source=listings.ExternalSource(
                provider="guanyu",
                reference="sample_hz_xh_4200",
                url=HttpUrl("https://example.invalid/listings/sample-hz-xh-4200"),
                queried_at=now,
                rent_from_cny=4200,
                rent_to_cny=4200,
            ),
        ),
        listings.Listing(
            id="off_hz_xh_3950",
            title="示例·西湖古荡地铁开间",
            city="杭州",
            district="西湖区",
            monthly_rent_cny=3950,
            min_lease_months=6,
            address="西湖区示例路202号",
            source_kind="external",
            source_name="示例平台",
            snapshot_date=snapshot,
            external_source=listings.ExternalSource(
                provider="beike",
                reference="sample_hz_xh_3950",
                url=HttpUrl("https://example.invalid/listings/sample-hz-xh-3950"),
                queried_at=now,
                rent_from_cny=3950,
                rent_to_cny=3950,
            ),
        ),
        listings.Listing(
            id="off_hz_bj_3800",
            title="示例·滨江地铁精装一居",
            city="杭州",
            district="滨江区",
            monthly_rent_cny=3800,
            min_lease_months=6,
            address="滨江区示例大道303号",
            source_kind="external",
            source_name="示例公寓",
            snapshot_date=snapshot,
            external_source=listings.ExternalSource(
                provider="guanyu",
                reference="sample_hz_bj_3800",
                url=HttpUrl("https://example.invalid/listings/sample-hz-bj-3800"),
                queried_at=now,
                rent_from_cny=3800,
                rent_to_cny=3800,
            ),
        ),
        listings.Listing(
            id="off_bj_cy_4700",
            title="示例·朝阳望京一居",
            city="北京",
            district="朝阳区",
            monthly_rent_cny=4700,
            min_lease_months=6,
            address="朝阳区示例北路404号",
            source_kind="external",
            source_name="示例平台",
            snapshot_date=snapshot,
            external_source=listings.ExternalSource(
                provider="beike",
                reference="sample_bj_cy_4700",
                url=HttpUrl("https://example.invalid/listings/sample-bj-cy-4700"),
                queried_at=now,
                rent_from_cny=4700,
                rent_to_cny=4700,
            ),
        ),
    ]


class OfflineParallelPlatformSearch:
    """Deterministic sanitized PlatformSearchPort with real progress & out-of-order timing."""

    def __init__(
        self,
        *,
        delay_seconds: float = 0.12,
        slow_district: str = "西湖",
        fast_district: str = "滨江",
        coordinate_out_of_order: bool = True,
    ) -> None:
        self._delay_seconds = max(0.0, delay_seconds)
        self._slow_district = slow_district
        self._fast_district = fast_district
        self._coordinate_out_of_order = coordinate_out_of_order
        self._offers = build_sanitized_platform_offers()
        self._lock = Lock()
        self._fast_done = Event()
        self.queries: list[ExternalSearchQuery] = []

    def set_offer_rent(self, provider: str, reference: str, rent_cny: int) -> bool:
        """Mutate a sanitized source snapshot for offline price-change scenarios."""
        if rent_cny <= 0:
            raise ValueError("rent_cny must be positive")
        with self._lock:
            for index, offer in enumerate(self._offers):
                source = offer.external_source
                if (
                    source is None
                    or source.provider != provider
                    or source.reference != reference
                ):
                    continue
                now = datetime.now(UTC)
                updated_source = source.model_copy(
                    update={
                        "queried_at": now,
                        "rent_from_cny": rent_cny,
                        "rent_to_cny": rent_cny,
                    }
                )
                self._offers[index] = offer.model_copy(
                    update={
                        "monthly_rent_cny": rent_cny,
                        "external_source": updated_source,
                        "snapshot_date": now.date(),
                    }
                )
                return True
        return False

    def lookup_candidate(self, record: listings.Listing) -> listings.Listing | None:
        source = record.external_source
        if source is None:
            return None
        with self._lock:
            for offer in self._offers:
                current = offer.external_source
                if (
                    current is not None
                    and current.provider == source.provider
                    and current.reference == source.reference
                ):
                    return offer.model_copy(deep=True)
        return None

    def reset_coordination(self) -> None:
        with self._lock:
            self._fast_done.clear()

    def test_offers(self) -> list[listings.Listing]:
        """Return isolated sanitized fixture copies for the dedicated test app."""
        with self._lock:
            return [offer.model_copy(deep=True) for offer in self._offers]

    def iter_search(
        self, query: ExternalSearchQuery
    ) -> Iterator[ExternalSearchStarted | ExternalSourceResult | ExternalSearchResult]:
        with self._lock:
            self.queries.append(query)

        target_district = (query.target_district or "").strip()
        is_slow = bool(target_district and self._slow_district in target_district)
        is_fast = bool(target_district and self._fast_district in target_district)

        with self._lock:
            offers = [offer.model_copy(deep=True) for offer in self._offers]
        matched = [
            offer
            for offer in offers
            if offer.city == query.city
            and offer.monthly_rent_cny is not None
            and offer.monthly_rent_cny <= query.max_monthly_rent_cny
            and (offer.min_lease_months or 0) <= query.lease_months
            and (
                not target_district
                or (offer.district is not None and target_district in offer.district)
            )
        ]

        # If a city has no district-specific fixture (e.g. switched workspace), fall back to city offers.
        if not matched and target_district:
            matched = [
                offer
                for offer in offers
                if offer.city == query.city
                and offer.monthly_rent_cny is not None
                and offer.monthly_rent_cny <= query.max_monthly_rent_cny
                and (offer.min_lease_months or 0) <= query.lease_months
            ]

        by_provider: dict[listings.ExternalProvider, list[listings.Listing]] = {}
        for item in matched:
            provider: listings.ExternalProvider = (
                item.external_source.provider if item.external_source else "guanyu"
            )
            by_provider.setdefault(provider, []).append(item)

        providers: list[listings.ExternalProvider] = list(by_provider.keys()) or [
            "guanyu"
        ]
        yield ExternalSearchStarted(
            city=query.city,
            providers=providers,
            keyword=query.keyword,
        )

        statuses: list[SourceStatus] = []
        base_delay = self._delay_seconds
        try:
            for idx, provider in enumerate(providers):
                if is_slow:
                    wait_s = max(base_delay * (3 + idx * 2), 0.25)
                    sleep(wait_s)
                    if self._coordinate_out_of_order and idx == len(providers) - 1:
                        self._fast_done.wait(timeout=max(1.2, base_delay * 10))
                elif is_fast:
                    sleep(max(base_delay, 0.05))
                else:
                    sleep(base_delay)

                items = by_provider.get(provider, [])
                label = "示例公寓" if provider == "guanyu" else "示例平台"
                status = SourceStatus(
                    provider=provider,
                    label=label,
                    status="ok",
                    count=len(items),
                    cache_status="live",
                )
                statuses.append(status)
                yield ExternalSourceResult(
                    provider=provider,
                    status=status,
                    matches=items,
                    pending_confirmation=[],
                    partial=False,
                )

            if (
                is_slow
                and not self._fast_done.is_set()
                and self._coordinate_out_of_order
            ):
                self._fast_done.wait(timeout=max(1.2, base_delay * 10))
                if self._delay_seconds > 0:
                    sleep(min(0.1, self._delay_seconds))
        finally:
            if is_fast:
                self._fast_done.set()

        yield ExternalSearchResult(
            matches=matched,
            pending_confirmation=[],
            empty_reason=None if matched else "over_budget",
            partial=False,
            cache_status="live",
            source_statuses=statuses,
        )
