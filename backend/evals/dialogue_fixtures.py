"""Fixed platform, workspace and history fixtures shared by both evaluation modes."""

from datetime import UTC, date, datetime
from itertools import cycle, islice
from unittest.mock import patch

from app.agent import service
from app.agent.context import (
    COMPACTION_HIGH_WATERMARK_PERCENT,
    COMPACTION_MIN_RECENT_TURNS,
)
from app.agent.models import WorkspaceSessionCreated
from app.agent.policy import NativeReply
from app.integrations import knowledge, listing_sources
from app.integrations.listing_source_errors import ListingSourceError
from app.integrations.model import Model
from app.rental import listings

SNAPSHOT = datetime(2026, 12, 1, 18, tzinfo=UTC)
COMMUTE_SECONDS = {
    ("杭州", "武林广场", "杭州", "杭州东站"): 22 * 60,
    ("杭州", "黄龙体育中心", "杭州", "杭州东站"): 36 * 60,
    ("杭州", "滨和路地铁站", "杭州", "杭州东站"): 38 * 60,
}


def _offer(
    ref: str,
    title: str,
    rent: int,
    *,
    provider="anjuke",
    city="杭州",
    months=3,
    **fields,
):
    return listings.Listing(
        id=ref,
        title=title,
        city=city,
        monthly_rent_cny=rent,
        min_lease_months=months,
        source_kind="external",
        source_name=listing_sources.LABELS[provider],
        snapshot_date=SNAPSHOT.date(),
        external_source=listings.ExternalSource(
            provider=provider,
            reference=ref,
            url=f"https://listings.invalid/{ref}",
            queried_at=SNAPSHOT,
            rent_from_cny=rent,
            rent_to_cny=rent,
        ),
        **fields,
    )


class FixtureSources:
    def __init__(self, variant: str, workspace_id: str, *, local: bool):
        self.variant = variant
        self.workspace_id = workspace_id
        self.offers = {
            record.id: record
            for record in [
                _offer(
                    "xixing",
                    "西兴里开间",
                    3200,
                    district="滨江",
                    address="西兴地铁站",
                    monthly_management_fee_cny=200,
                    deposit_cny=3200,
                ),
                _offer(
                    "bingjiang",
                    "滨江春晓一居",
                    3600,
                    provider="beike",
                    months=6,
                    district="滨江",
                    address="滨和路地铁站",
                ),
                _offer(
                    "qianjiang",
                    "钱江苑一居",
                    3900,
                    provider="beike",
                    months=None,
                    district="上城",
                ),
                _offer("long_lease", "江南长租公寓", 3000, months=12, district="滨江"),
                _offer("high_price", "奥体高价一居", 4900, district="萧山"),
                _offer(
                    "shanghai_putuo", "上海普陀公寓", 2800, city="上海", district="普陀"
                ),
            ]
        }
        if variant == "temporary_search":
            self.offers.update(
                {
                    "quiet": _offer("quiet", "安静平台一居", 4300, months=12),
                    "too_long": _offer("too_long", "长租平台一居", 4200, months=18),
                }
            )
        if local:
            local_records = [
                ("武林路开间", 2800, 3, "武林广场"),
                ("黄龙阁一居", 3400, 6, "黄龙体育中心"),
                ("城北公寓", 2700, None, None),
            ]
            if variant == "temporary_search":
                local_records.extend(
                    [
                        ("安静庭院", 4300, 12, None),
                        ("长租庭院", 4200, 18, None),
                        ("高价庭院", 4600, 12, None),
                    ]
                )
            for title, rent, months, address in local_records:
                listings.import_listing(
                    listings.ListingInput(
                        title=title,
                        city="杭州",
                        monthly_rent_cny=rent,
                        min_lease_months=months,
                        address=address,
                    ),
                    workspace_id=workspace_id,
                )

    def records(self) -> dict:
        return {
            record.id: record.model_dump(mode="json")
            for record in [
                *self.offers.values(),
                *listings.list_listings(workspace_id=self.workspace_id),
            ]
        }

    def search(
        self, query: listing_sources.ExternalSearchQuery
    ) -> listing_sources.ExternalSearchResult:
        providers, keyword = query.providers, query.keyword
        if self.variant == "limited" and keyword and "未来科技城" in keyword:
            raise ListingSourceError(
                "source_rate_limited", "离线夹具模拟本次平台限流。", 429
            )
        offers = [
            record
            for record in self.offers.values()
            if not providers
            or (record.external_source and record.external_source.provider in providers)
        ]
        result = listings.filter_listings(offers, query.listing_filters())
        return listing_sources.ExternalSearchResult(
            matches=result.matches,
            pending_confirmation=result.pending_confirmation,
            empty_reason=result.empty_reason,
            source_statuses=[
                listing_sources.SourceStatus(
                    provider=provider,
                    label=listing_sources.LABELS[provider],
                    status="ok",
                    count=sum(
                        item.external_source is not None
                        and item.external_source.provider == provider
                        for item in [*result.matches, *result.pending_confirmation]
                    ),
                )
                for provider in (providers or ("anjuke", "beike"))
            ],
        )

    def resolve(self, selection):
        offer = self.offers.get(selection.reference)
        if not offer or (self.variant == "expired" and selection.reference == "xixing"):
            raise ListingSourceError("source_offer_missing", "实时核验未命中。", 404)
        result = listings.filter_listings([offer], selection)
        if not (result.matches or result.pending_confirmation):
            raise ListingSourceError("source_offer_changed", "报价或租期变化。", 409)
        assert (
            offer.external_source is not None
        )  # Each fixture offer is a platform listing.
        source = offer.external_source.model_copy(
            update={"queried_at": datetime(2026, 12, 3, tzinfo=UTC)}
        )
        return offer.model_copy(
            update={
                "external_source": source,
                "snapshot_date": source.queried_at.date(),
            }
        )


def fixture_evidence(_question: str, region: str | None, as_of: date, **_kwargs):
    return [
        item
        for item in knowledge.evidence().values()
        if item.applies(region, as_of) and "押金" in item.text
    ][:3]


def seed_history(credentials: WorkspaceSessionCreated) -> None:
    notes = (
        ("我初步想找靠近地铁的房。", "通勤距离优先。"),
        ("换乘两次我能接受，步行最好短一些。", "后面一起看站点步行和换乘。"),
        ("周五看房通常要下班以后。", "周五留意晚间时段。"),
        ("房源图片最好能看出窗是外窗还是内窗。", "窗户朝向留作实地核对。"),
        ("楼层高的话我希望有电梯。", "预约前确认楼栋电梯。"),
        ("我平时做饭，厨房要能正常用。", "看房时确认排烟和灶台。"),
        ("空调耗电我也有点担心。", "费用比较时标出电费待确认。"),
        ("尽量别选沿高架的窗户。", "窗外噪声需要现场试听。"),
        ("如果在滨江，上班可以接受公交接地铁。", "可以比较公交换乘和纯地铁。"),
        ("卫生间要看清有没有漏水。", "沿墙角和楼下现场核对。"),
        ("我想留两到三套做备选。", "等筛出合适的房源再比较。"),
        ("客厅大小我可以让步。", "优先保留通勤和预算。"),
        ("看房时会上楼测一下手机信号。", "看房时再确认室内信号。"),
    )
    checklist = (
        "\n整理看房笔记：记下从小区单元门到地铁站入口的步行用时，区分地图估算和现场测量。"
        "确认进门后手机信号、白天采光、夜间噪声和卫生间通风。"
        "问清水电是按居民标准还是商业标准、费用有无凭据、哪些包含在月租里。"
        "租金、押金和管理费分开记录，没得到答复的项目保留待确认。"
    )
    config = service.settings()
    budget = config.context_tokens - config.output_tokens
    # Prefill under a larger window so the scripted turn is the first to compact.
    prefill = config.model_copy(update={"context_tokens": config.context_tokens * 2})

    with patch.object(service, "settings", lambda: prefill):
        for number, (text, reply) in enumerate(
            islice(cycle(notes), config.context_tokens // 250), 1
        ):

            def choose(_model, _messages, _tools, *, answer=reply, **_kwargs):
                return NativeReply(answer)

            with patch.object(Model, "choose_many", choose):
                turn = service.run_turn(
                    credentials.id,
                    credentials.token,
                    f"第 {number} 轮看房记录：{text}{checklist}",
                    workspace_id=credentials.workspace_id,
                )
            if (
                number > COMPACTION_MIN_RECENT_TURNS + 1
                and turn.metrics.estimated_input_tokens
                > budget * COMPACTION_HIGH_WATERMARK_PERCENT // 100
            ):
                return
    raise RuntimeError("看房历史夹具未达到上下文压缩高水位。")
