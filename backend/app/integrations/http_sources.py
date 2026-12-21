from app.integrations.cache import CachedListings
from app.integrations.sources import HTTP_ADAPTERS
from app.integrations.sources.base import HTTP_HEADERS
from app.integrations.sources.base import HttpProvider as HttpProvider
from app.integrations.sources.fang import FANG_CITIES as FANG_CITIES
from app.integrations.sources.fang import FANG_ORIGIN as FANG_ORIGIN
from app.integrations.sources.fang import fang_url as fang_url
from app.integrations.sources.fang import parse_fang_html as parse_fang_html
from app.integrations.sources.wellcee import WELLCEE_CITIES as WELLCEE_CITIES
from app.integrations.sources.wellcee import WELLCEE_ORIGIN as WELLCEE_ORIGIN
from app.integrations.sources.wellcee import parse_wellcee_html as parse_wellcee_html
from app.integrations.sources.wellcee import wellcee_url as wellcee_url

HEADERS = HTTP_HEADERS
LABELS = {provider: adapter.label for provider, adapter in HTTP_ADAPTERS.items()}


def fetch_listings(provider: HttpProvider, city: str, url: str) -> CachedListings:
    return HTTP_ADAPTERS[provider].fetch_listings(city, url)
