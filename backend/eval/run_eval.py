"""Evaluate the chat agent on eval_set.json.

Usage (from backend/):  python -m eval.run_eval            # uses LLM if OPENAI_API_KEY set
                        python -m eval.run_eval --rules    # force the offline rules agent
Reports pass-rate plus *constraint violation rate*: how often a returned car breaks
the user's hard filters (type / fuel / budget / seats). Grounding failures = 0 is the goal.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
from app.llm_agent import LLMAgent  # noqa: E402
from app.rules_agent import RulesAgent  # noqa: E402
from app.service import ChatService  # noqa: E402
from app import catalog  # noqa: E402

CASES = json.loads((Path(__file__).parent / "eval_set.json").read_text(encoding="utf-8"))
KNOWN = {c["name"] for c in catalog.load_cars()}


def check(case: dict, replies: list[dict]) -> list[str]:
    e, last = case["expect"], replies[-1]
    cars, text = last["cars"], last["reply"].lower()
    errs = []
    for c in cars:
        if c["name"] not in KNOWN:
            errs.append(f"HALLUCINATED car {c['name']}")
        if "type" in e and c["type"] != e["type"]:
            errs.append(f"type {c['name']}")
        if "fuel" in e and c["fuel"] != e["fuel"]:
            errs.append(f"fuel {c['name']}")
        if "max_price" in e and c["price"] > e["max_price"]:
            errs.append(f"price {c['name']}")
        if "min_seats" in e and c["seats"] < e["min_seats"]:
            errs.append(f"seats {c['name']}")
        if "brand" in e and not c["name"].lower().startswith(e["brand"].lower()):
            errs.append(f"brand {c['name']}")
    names = {c["name"] for c in cars}
    if "min_results" in e and len(cars) < e["min_results"]:
        errs.append(f"expected >= {e['min_results']} cars, got {len(cars)}")
    if e.get("no_cars") and cars:
        errs.append("expected no cars")
    if "names_all" in e and not set(e["names_all"]) <= names:
        errs.append(f"missing {set(e['names_all']) - names}")
    if "names_any" in e and not names & set(e["names_any"]):
        errs.append("none of the expected cars returned")
    if "reply_contains_any" in e and not any(s.lower() in text for s in e["reply_contains_any"]):
        errs.append("reply missing expected text")
    if "reply_not_contains_any" in e and any(s.lower() in text for s in e["reply_not_contains_any"]):
        errs.append("reply contains forbidden text")
    if e.get("new_page") and (len(replies) < 2 or not cars or {c["name"] for c in replies[-2]["cars"]} & names):
        errs.append("page 2 empty or repeated page 1")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", action="store_true", help="force offline rules agent")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    svc = ChatService(llm=None)
    if not args.rules and svc.llm is None:
        try:
            svc.llm = LLMAgent()
        except Exception as exc:  # noqa: BLE001
            print(f"(LLM unavailable: {exc}; evaluating rules agent)")
    mode = "LLM" if svc.llm else "rules"

    passed = violations = total_cars = 0
    for case in CASES:
        sid, replies = None, []
        for m in case["messages"]:
            r = svc.chat(sid, m)
            sid = r["session_id"]
            replies.append(r)
        errs = check(case, replies)
        total_cars += sum(len(r["cars"]) for r in replies[-1:])
        violations += sum(1 for e in errs if e.split()[0] in ("type", "fuel", "price", "seats", "brand", "HALLUCINATED"))
        passed += not errs
        if errs or args.verbose:
            print(("PASS " if not errs else "FAIL ") + case["id"], errs or "")
    n = len(CASES)
    print(f"\nagent mode: {mode}\ncases passed: {passed}/{n} ({100 * passed / n:.0f}%)")
    print(f"constraint/grounding violations: {violations} across {total_cars} returned cars")
    return 0 if passed == n else 1


if __name__ == "__main__":
    sys.exit(main())
