"""Rule-based language understanding used as the offline fallback.

Fixes the original substring matching bugs ("hi" in "this", "ev" in "even")
by using word-boundary regexes everywhere.
"""
from __future__ import annotations

import re

TYPE_PATTERNS = {
    "suv": r"\b(suvs?|crossovers?)\b",
    "sedan": r"\bsedans?\b",
    "hatchback": r"\b(hatchbacks?|hatch)\b",
    "truck": r"\b(trucks?|pickups?)\b",
    "ev": r"\b(evs?|electric (car|vehicle)s?)\b",
}
FUEL_PATTERNS = {
    "petrol": r"\b(petrol|gas|gasoline)\b",
    "diesel": r"\bdiesel\b",
    "hybrid": r"\bhybrids?\b",
    "electric": r"\belectric\b",
}
USAGE_PATTERNS = {
    "family": r"\b(family|families|kids?|children)\b",
    "city": r"\b(city|commute|commuting|urban|errands)\b",
    "long trips": r"\b(long (trips?|drives?)|road ?trips?|highway)\b",
    "off-road": r"\b(off-?road|towing|trails?)\b",
    "work": r"\b(work truck|for work|hauling|construction|job ?site)\b",
}


def extract_budget(text: str) -> int | None:
    t = text.lower().replace(",", "")
    m = re.search(r"\$?\s*(\d+(?:\.\d+)?)\s*k\b", t)
    if m:
        return int(float(m.group(1)) * 1000)
    m = re.search(r"\$\s*(\d+)", t)
    if m:
        return int(m.group(1))
    m = re.search(r"\b(\d{4,6})\b", t)
    if m and not 1990 <= int(m.group(1)) <= 2035:
        return int(m.group(1))
    return None


def extract_slots(text: str) -> dict:
    """Pull budget/type/fuel/usage/min_seats out of a free-text message."""
    t = text.lower()
    slots: dict = {}
    budget = extract_budget(t)
    if budget and 5000 <= budget <= 500000:
        slots["budget"] = budget

    found = [(m.start(), k) for k, p in TYPE_PATTERNS.items() if (m := re.search(p, t))]
    if found:
        slots["type"] = min(found)[1]

    fuels = [k for k, p in FUEL_PATTERNS.items() if re.search(p, t)]
    if fuels:
        slots["fuel"] = fuels[-1]
    if "electric" in fuels and ({"petrol", "diesel"} & set(fuels)):
        slots["fuel_conflict"] = True
    if slots.get("fuel") == "electric" and "type" not in slots:
        slots["type"] = "ev"
    if slots.get("type") == "ev" and "fuel" not in slots:
        slots["fuel"] = "electric"

    for k, p in USAGE_PATTERNS.items():
        if re.search(p, t):
            slots["usage"] = k
            break

    m = re.search(r"\b(\d)\s*[- ]?(seats?|seater|passengers?)\b", t) or re.search(r"at least\s+(\d)\s+seats?", t)
    if m:
        slots["min_seats"] = int(m.group(1))
    return slots


def is_greeting(t: str) -> bool:
    return bool(re.match(r"^\s*(hi+|hello|hey+|hai|good (morning|afternoon|evening))\b", t.lower()))

def is_reset(t: str) -> bool:
    return bool(re.search(r"\b(start over|restart|reset|new search|start fresh)\b", t.lower()))

def wants_more(t: str) -> bool:
    return bool(re.search(r"\b(more|another|next|other|else)\b", t.lower()))

def is_contact(t: str) -> bool:
    return bool(re.search(r"\b(contact|phone number|email address|reach you|call you|support)\b", t.lower()))

def is_booking(t: str) -> bool:
    return bool(re.search(r"\b(test[- ]drive|appointment|book(ing)?)\b", t.lower()))

def is_help(t: str) -> bool:
    return bool(re.search(r"\bhelp\b", t.lower()))

def is_compare(t: str) -> bool:
    return bool(re.search(r"\b(compare|versus|vs\.?|difference between)\b", t.lower()))

def is_question(t: str) -> bool:
    return "?" in t or bool(re.match(r"^\s*(what|how|which|why|does|do|is|are|can|will|tell me)\b", t.lower()))
