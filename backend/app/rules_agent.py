"""Deterministic fallback agent (no API key / LLM outage). Slot-filling over the catalog."""
from __future__ import annotations

from . import catalog, nlu
from .retriever import get_retriever
from .sessions import Session

PAGE = 2
NON_ELECTRIC = {"petrol", "diesel", "hybrid"}
ASK = {
    "budget": ("What's your budget? (for example 30000 or 30k)", ["Under $25k", "Around $30k", "Around $40k", "$50k+"]),
    "type": ("What type of car do you want? SUV, Sedan, Hatchback, Truck or EV?", ["SUV", "Sedan", "Hatchback", "Truck", "EV"]),
}
CHIPS_AFTER = ["Show me more", "Compare these", "Book a test drive", "Start over"]


def fmt_price(p: int) -> str:
    return f"${p:,}"


def car_line(c: dict) -> str:
    return f"• **{c['name']}** — {c['type']}, {c['fuel']}, {fmt_price(c['price'])} · {c['mpg']} mpg · {c['seats']} seats\n  {c['description']}"


def describe_filters(f: dict) -> str:
    parts = []
    if f.get("fuel") and f.get("type") != "ev":
        parts.append(f["fuel"])
    if f.get("type"):
        parts.append("EV" if f["type"] == "ev" else f["type"].upper() if f["type"] == "suv" else f["type"])
    s = " ".join(parts) or "car"
    if f.get("budget"):
        s += f" under {fmt_price(f['budget'])}"
    if f.get("min_seats"):
        s += f" with {f['min_seats']}+ seats"
    if f.get("usage"):
        s += f" for {f['usage']}"
    return s


def _search(f: dict, exclude=()):
    return catalog.search_cars(max_price=f.get("budget"), car_type=f.get("type"), fuel=f.get("fuel"),
                               usage=f.get("usage"), min_seats=f.get("min_seats"), exclude=exclude)


def _no_match(f: dict) -> str:
    tips = []
    for key, label in (("fuel", "fuel preference"), ("type", "car type"), ("min_seats", "seat requirement")):
        if key in f:
            n = len(_search({k: v for k, v in f.items() if k != key}))
            if n:
                tips.append(f"dropping the {label} ({n} option{'s' if n != 1 else ''})")
    if "budget" in f:
        others = _search({k: v for k, v in f.items() if k != "budget"})
        if others:
            cheapest = min(others, key=lambda c: c["price"])
            tips.append(f"raising your budget to {fmt_price(cheapest['price'])} (unlocks the {cheapest['name']})")
    hint = (" You could try " + "; or ".join(tips) + ".") if tips else " Try different preferences."
    return f"No exact match ({describe_filters(f)}).{hint}"


class RulesAgent:
    mode = "rules"

    def respond(self, s: Session, message: str) -> dict:
        r = self._respond(s, message)
        r.setdefault("cars", [])
        r.setdefault("suggestions", [])
        s.last_cars = [c["name"] for c in r["cars"]] or s.last_cars
        return r

    def _respond(self, s: Session, msg: str) -> dict:
        slots = nlu.extract_slots(msg)
        named = catalog.find_cars_in_text(msg)

        if nlu.is_reset(msg):
            s.reset()
            return {"reply": "Sure, let's start fresh! What are you looking for today?", "suggestions": ASK["budget"][1]}
        if nlu.is_greeting(msg) and not slots and not named:
            return {"reply": "Hello! I'm Alex from AutoElite. I can help you find the right car. What's your budget?",
                    "suggestions": ASK["budget"][1]}
        if nlu.is_booking(msg):
            return {"reply": "To book a test drive, call **1-800-AUTO-ELITE** or email bookings@autoelite.com.",
                    "suggestions": ["Start over"]}
        if nlu.is_contact(msg):
            return {"reply": "You can reach us at support@autoelite.com or 1-800-AUTO-ELITE. Showroom: 123 Motor Drive, Kansas City, MO."}
        if nlu.is_help(msg) and not slots:
            return {"reply": "Tell me your budget, car type, fuel and how you'll use it. Try: \"I want a hybrid SUV under 35k\"."}

        # compare
        if nlu.is_compare(msg) and (len(named) >= 2 or (not named and len(s.last_cars) >= 2)):
            cars = named[:3] if len(named) >= 2 else [catalog.get_car(n) for n in s.last_cars[:2]]
            return {"reply": self._compare(cars), "cars": cars}

        # one specific car
        if len(named) >= 1 and not slots.get("budget"):
            c = named[0]
            return {"reply": f"The **{c['name']}** is a {c['type']} ({c['fuel']}) at {fmt_price(c['price'])}: {c['mpg']} mpg, "
                             f"{c['seats']} seats, {c['cargo_cu_ft']} cu ft cargo.\n{c['description']}",
                    "cars": [c], "suggestions": ["Compare these", "Book a test drive", "Show me more"]}

        # brand browsing / unstocked brand
        if not slots:
            if (b := catalog.find_unstocked_brand(msg)):
                return {"reply": f"We don't carry {b.title()} at the moment, but I can suggest similar cars. What's your budget and preferred type?",
                        "suggestions": ASK["type"][1]}
            if (b := catalog.find_brand_in_text(msg)):
                cars = [c for c in catalog.load_cars() if c["name"].lower().split()[0] == b]
                return {"reply": f"Here's our {b.upper() if b in ('bmw', 'vw') else b.title()} lineup:\n" + "\n".join(car_line(c) for c in cars),
                        "cars": cars, "suggestions": ["Compare these", "Start over"]}

        # FAQ via retrieval
        asking_more = nlu.wants_more(msg) and bool(s.shown)
        if "budget" not in slots and not asking_more and nlu.is_question(msg):
            faq = [d for d in get_retriever().search(msg, 5) if d["kind"] == "faq" and d["score"] >= (3 if not slots else 5)]
            if faq:
                return {"reply": faq[0]["text"].split("? ", 1)[-1]}

        # slot filling
        f = s.filters
        conflict = slots.pop("fuel_conflict", False) or (slots.get("type") == "ev" and slots.get("fuel") in NON_ELECTRIC)
        if "type" not in slots and slots.get("fuel") in NON_ELECTRIC and f.get("type") == "ev" and not conflict:
            f.pop("type")  # latest preference wins
        elif conflict:
            slots.pop("type", None), slots.pop("fuel", None)
        if slots.get("type") not in (None, "ev") and f.get("fuel") == "electric" and "fuel" not in slots:
            f.pop("fuel")
        if conflict:
            return {"reply": "Electric cars don't use petrol. Do you want an EV or a petrol car?", "suggestions": ["EV", "Petrol", "Hybrid"]}
        changed = {k: v for k, v in slots.items() if f.get(k) != v}
        f.update(slots)
        if changed:
            s.shown.clear()

        is_more = nlu.wants_more(msg) and bool(s.shown) and not changed
        if not is_more:
            for need in ("budget", "type"):
                if need not in f:
                    return {"reply": ASK[need][0], "suggestions": ASK[need][1]}

        results = _search(f)
        if not results:
            return {"reply": _no_match(f), "suggestions": ["Start over"]}
        fresh = [c for c in results if c["name"] not in s.shown]
        page = fresh[:PAGE]
        if not page:
            return {"reply": "That's everything I have matching your preferences. Want to adjust the budget or type?",
                    "suggestions": ["Start over", "Book a test drive"]}
        s.shown += [c["name"] for c in page]
        intro = f"Here are my top picks ({describe_filters(f)}):" if len(s.shown) == len(page) else "Here are a few more options:"
        tail = "" if len(fresh) > PAGE else "\n\nThat's all the matches I have."
        if not f.get("fuel") and not f.get("usage") and len(s.shown) == len(page):
            tail += "\n\nTell me your fuel preference or how you'll use it and I'll refine these."
        return {"reply": intro + "\n" + "\n".join(car_line(c) for c in page) + tail, "cars": page, "suggestions": CHIPS_AFTER}

    @staticmethod
    def _compare(cars: list[dict]) -> str:
        names = " vs ".join(f"**{c['name']}**" for c in cars)
        rows = [("Price", lambda c: fmt_price(c["price"])), ("Type", lambda c: c["type"]), ("Fuel", lambda c: c["fuel"]),
                ("Efficiency", lambda c: f"{c['mpg']} mpg"), ("Seats", lambda c: str(c["seats"])),
                ("Cargo", lambda c: f"{c['cargo_cu_ft']} cu ft")]
        return names + "\n" + "\n".join(f"• {lbl}: " + " | ".join(fn(c) for c in cars) for lbl, fn in rows)
