from app import catalog, nlu
from app.retriever import get_retriever
from app.sessions import SessionStore


def test_catalog_filters_and_sorting():
    cars = catalog.search_cars(max_price=35000, car_type="SUV", fuel="hybrid")
    assert cars and all(c["type"] == "SUV" and c["fuel"] == "hybrid" and c["price"] <= 35000 for c in cars)
    assert catalog.search_cars(sort_by="mpg", limit=1)[0]["name"] == "Hyundai Ioniq 6"
    assert catalog.search_cars(sort_by="seats", limit=1)[0]["name"] == "Toyota Highlander"
    assert catalog.search_cars(min_seats=7, car_type="SUV")


def test_usage_is_soft_ranking_not_filter():
    ranked = catalog.search_cars(car_type="Truck", usage="family")
    assert len(ranked) == 3 and ranked[0]["name"] == "Ford F-150"


def test_car_name_matching_aliases():
    names = lambda t: [c["name"] for c in catalog.find_cars_in_text(t)]
    assert names("tell me about the rav4") == ["Toyota RAV4"]
    assert names("cr-v vs model y") == ["Honda CR-V", "Tesla Model Y"]
    assert names("is the mach-e good?") == ["Ford Mustang Mach-E"]
    assert names("I like cats") == []


def test_nlu_budget_variants():
    assert nlu.extract_budget("under 35k") == 35000
    assert nlu.extract_budget("$30,000") == 30000
    assert nlu.extract_budget("around 28000") == 28000
    assert nlu.extract_budget("a 2024 model") is None


def test_nlu_no_substring_false_positives():
    assert nlu.extract_slots("this is even never ending") == {}
    assert not nlu.is_greeting("this is great")
    assert nlu.is_greeting("Hello there")


def test_nlu_slots():
    s = nlu.extract_slots("family hybrid SUV with 7 seats under 40k")
    assert s == {"budget": 40000, "type": "suv", "fuel": "hybrid", "usage": "family", "min_seats": 7}
    assert nlu.extract_slots("electric petrol car")["fuel_conflict"] is True


def test_retriever_finds_faq():
    top = get_retriever().search("how long does it take to charge an EV", 1)[0]
    assert top["title"] == "EV charging"
    assert get_retriever().search("zzzz qqqq", 3) == []


def test_session_isolation_and_eviction():
    store = SessionStore(ttl_seconds=3600, max_sessions=2)
    a, b = store.get("a"), store.get("b")
    a.filters["budget"] = 1
    assert "budget" not in b.filters
    store.get("c")  # evicts oldest
    assert len(store) <= 2
