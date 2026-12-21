from collections.abc import Mapping

from app.integrations.platform_connection import BrowserProvider
from app.integrations.sources.anjuke import AnjukeAdapter
from app.integrations.sources.base import (
    BrowserListingAdapter,
    HttpListingAdapter,
    HttpProvider,
    ListingSourceAdapter,
)
from app.integrations.sources.beike import BeikeAdapter
from app.integrations.sources.fang import FangAdapter
from app.integrations.sources.guanyu import GuanyuAdapter
from app.integrations.sources.lianjia import LianjiaAdapter
from app.integrations.sources.wellcee import WellceeAdapter
from app.rental.listings import ExternalProvider

HTTP_ADAPTERS: Mapping[HttpProvider, HttpListingAdapter] = {
    "fang": FangAdapter(),
    "wellcee": WellceeAdapter(),
}
BROWSER_ADAPTERS: Mapping[BrowserProvider, BrowserListingAdapter] = {
    "anjuke": AnjukeAdapter(),
    "beike": BeikeAdapter(),
    "lianjia": LianjiaAdapter(),
}
DEFAULT_ADAPTERS: Mapping[ExternalProvider, ListingSourceAdapter] = {
    "guanyu": GuanyuAdapter(),
    **HTTP_ADAPTERS,
    **BROWSER_ADAPTERS,
}
