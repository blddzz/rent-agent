"""Match explicit search preferences against the evidence supplied with listings."""

import re

from app.rental.listings import Listing

_EXCLUDED = re.compile(
    r"(?:绝不|不接受|不能接受|不考虑|不要|拒绝|排除|避开|不租)\s*([^。！？；\n]+)"
)
_ACCEPTED = re.compile(r"(?:可以|能|接受|允许|考虑|想要|也行|也可以|不介意|不限)")


def excluded_terms(content: str) -> tuple[str, ...]:
    if match := _EXCLUDED.search(content):
        return tuple(
            term.strip()
            for term in re.split(r"[、，,]|(?:和|或|以及)", match[1])
            if 1 < len(term.strip()) <= 40
        )
    return ()


def requests_exception(text: str, excluded: str) -> bool:
    return any(
        _ACCEPTED.search(clause)
        and any(_affirmative_mention(clause, term) for term in excluded_terms(excluded))
        and not _EXCLUDED.search(clause)
        for clause in re.split(r"[，,。！？；\n]", text)
    )


def _affirmative_mention(value: str, term: str) -> bool:
    return bool(re.search(rf"(?<!无)(?<!非)(?<!不){re.escape(term)}", value))


def _listing_evidence(record: Listing) -> tuple[str, ...]:
    tags = record.external_source.tags if record.external_source else []
    return (record.title, record.layout or "", record.source_note or "", *tags)


def matches_any_term(record: Listing, terms: tuple[str, ...]) -> bool:
    return any(
        _affirmative_mention(value, term)
        for value in _listing_evidence(record)
        for term in terms
    )


def prefer_listings(records: list[Listing], preferences: str) -> list[Listing]:
    terms = tuple(
        term.strip()
        for term in re.findall(r"(?:^|[；。])([^；。]{1,25}?)优先", preferences)
        if term.strip()
    )
    return (
        sorted(
            records,
            key=lambda record: (
                -sum(matches_any_term(record, (term,)) for term in terms)
            ),
        )
        if terms
        else records
    )
