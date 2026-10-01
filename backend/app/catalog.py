"""Car catalog: loading, filtering/ranking, and fuzzy car-name matching."""
from __future__ import annotations

import json
import logging
import os
import re
from functools import lru_cache
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent.parent / "data"

BRAND_ALIASES = {
    "chevrolet": "chevy",
    "volkswagen": "vw",
}

UNSTOCKED_BRANDS = [
    "mercedes",
    "benz",
    "audi",
    "nissan",
    "subaru",
    "jeep",
    "lexus",
    "volvo",
    "porsche",
]

SORTS = {
    "best_match": None,
    "price_asc": lambda c: c["price"],
    "price_desc": lambda c: -c["price"],
    "mpg": lambda c: -c["mpg"],
    "cargo": lambda c: -c["cargo_cu_ft"],
    "seats": lambda c: -c["seats"],
}


@lru_cache(maxsize=1)
def load_cars() -> list[dict]:
    """
    Load cars from PostgreSQL when DATABASE_URL is configured.

    If PostgreSQL is unavailable or the cars table is empty,
    fall back to the local cars.json catalog.
    """

    if os.getenv("DATABASE_URL"):
        try:
            from .database import SessionLocal
            from .models import Car

            with SessionLocal() as db:
                cars = [
                    car.to_dict()
                    for car in db.query(Car).order_by(Car.name).all()
                ]

            if cars:
                return cars

            logging.getLogger("showroom.catalog").warning(
                "cars table is empty; using cars.json"
            )

        except Exception:
            logging.getLogger("showroom.catalog").exception(
                "Database read failed; using cars.json"
            )

    with open(DATA_DIR / "cars.json", encoding="utf-8") as f:
        return json.load(f)


def get_car(name: str) -> dict | None:
    """Return a car matching the exact vehicle name."""

    name = name.strip().lower()

    return next(
        (
            car
            for car in load_cars()
            if car["name"].lower() == name
        ),
        None,
    )


def brands() -> list[str]:
    """Return all stocked vehicle brands."""

    return sorted(
        {
            car["name"].split()[0].lower()
            for car in load_cars()
        }
    )


def search_cars(
    max_price: int | None = None,
    car_type: str | None = None,
    fuel: str | None = None,
    usage: str | None = None,
    min_seats: int | None = None,
    sort_by: str = "best_match",
    exclude: list[str] | tuple[str, ...] = (),
    limit: int | None = None,
) -> list[dict]:
    """
    Search the vehicle catalog.

    Budget, type, fuel, and seats are hard filters.
    Usage is treated as a soft ranking signal.
    """

    results = []

    for car in load_cars():
        if car["name"] in exclude:
            continue

        if max_price is not None and car["price"] > max_price:
            continue

        if car_type and car["type"].lower() != car_type.lower():
            continue

        if fuel and car["fuel"].lower() != fuel.lower():
            continue

        if min_seats is not None and car["seats"] < min_seats:
            continue

        results.append(car)

    key = SORTS.get(sort_by)

    if key is None:
        # Best match:
        # 1. Prefer vehicles matching requested usage.
        # 2. Then prefer the cheaper vehicle.
        results.sort(
            key=lambda car: (
                0 if (usage and usage in car["usage"]) else 1,
                car["price"],
            )
        )
    else:
        results.sort(key=key)

    return results[:limit] if limit else results


@lru_cache(maxsize=1)
def _alias_patterns() -> list[tuple[dict, list[re.Pattern]]]:
    """
    Build cached regex patterns used to identify vehicle names
    in natural-language user messages.
    """

    out = []

    for car in load_cars():
        tokens = re.findall(
            r"[a-z0-9]+",
            car["name"].lower(),
        )

        variants = {tuple(tokens)}

        # Allow shorter aliases such as dropping "hatch" or "ev".
        if (
            tokens
            and tokens[-1] in {"hatch", "ev"}
            and len(tokens) > 1
        ):
            variants.add(tuple(tokens[:-1]))

        for variant in list(variants):
            # Drop leading tokens such as the brand/model prefix.
            for i in range(1, len(variant)):
                # Avoid aliases consisting only of a generic token.
                if len(variant) - i >= 2 or i == 1:
                    variants.add(variant[i:])

        patterns = []

        for variant in variants:
            if len("".join(variant)) >= 3:
                pattern = re.compile(
                    r"\b"
                    + r"[\s\-]*".join(
                        map(re.escape, variant)
                    )
                    + r"\b"
                )

                patterns.append(pattern)

        out.append((car, patterns))

    return out


def find_cars_in_text(text: str) -> list[dict]:
    """
    Find cars mentioned in user text.

    Results are ordered by their first appearance in the message.

    Examples:
    - rav4
    - model y
    - cr-v
    """

    text = text.lower()
    hits = []

    for car, patterns in _alias_patterns():
        positions = [
            match.start()
            for pattern in patterns
            if (match := pattern.search(text))
        ]

        if positions:
            hits.append(
                (
                    min(positions),
                    car,
                )
            )

    return [
        car
        for _, car in sorted(
            hits,
            key=lambda hit: hit[0],
        )
    ]


def find_brand_in_text(text: str) -> str | None:
    """Find a stocked vehicle brand mentioned in user text."""

    text = text.lower()

    for alias, brand in BRAND_ALIASES.items():
        text = re.sub(
            rf"\b{alias}\b",
            brand,
            text,
        )

    for brand in brands():
        if re.search(
            rf"\b{re.escape(brand)}\b",
            text,
        ):
            return brand

    return None


def find_unstocked_brand(text: str) -> str | None:
    """Find a known brand that is not currently stocked."""

    text = text.lower()

    return next(
        (
            brand
            for brand in UNSTOCKED_BRANDS
            if re.search(
                rf"\b{re.escape(brand)}\b",
                text,
            )
        ),
        None,
    )


def public_car(car: dict) -> dict:
    """
    Return the vehicle fields that are safe to send
    to API clients and LLM tools.
    """

    return {
        key: car[key]
        for key in (
            "name",
            "type",
            "price",
            "fuel",
            "mpg",
            "seats",
            "cargo_cu_ft",
            "usage",
            "description",
        )
    }


def clear_catalog_cache() -> None:
    """
    Clear catalog, fuzzy matching, and retrieval caches.

    This should be called after vehicle inventory changes.
    """

    load_cars.cache_clear()
    _alias_patterns.cache_clear()

    # Local import prevents a circular import during application startup.
    from .retriever import get_retriever

    get_retriever.cache_clear()