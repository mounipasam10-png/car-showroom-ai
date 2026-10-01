from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def chat(msg, sid=None):
    r = client.post("/chat", json={"message": msg, "session_id": sid})
    assert r.status_code == 200
    return r.json()


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_validation():
    assert client.post("/chat", json={"message": ""}).status_code == 422
    assert client.post("/chat", json={"message": "x" * 501}).status_code == 422


def test_full_flow_and_pagination():
    r = chat("sedan under 30k")
    sid = r["session_id"]
    first = {c["name"] for c in r["cars"]}
    more = chat("show me more", sid)
    assert more["cars"] and first.isdisjoint({c["name"] for c in more["cars"]})
    assert all(c["price"] <= 30000 and c["type"] == "Sedan" for c in r["cars"] + more["cars"])


def test_sessions_do_not_leak():
    a = chat("SUV under 40k")["session_id"]
    b = chat("hello")
    assert b["session_id"] != a
    assert "budget" in chat("suv", b["session_id"])["reply"].lower()


def test_ev_conflict():
    assert "EV or a petrol" in chat("electric petrol car under 40k")["reply"]


def test_no_match_suggests_relaxing():
    r = chat("SUV under 10k")
    assert r["cars"] == [] and "raising your budget" in r["reply"]


def test_faq_and_contact():
    assert "financ" in chat("how does financing work?")["reply"].lower()
    assert "1-800-AUTO-ELITE" in chat("how do I book a test drive")["reply"]


def test_cars_endpoint():
    assert all(c["fuel"] == "electric" for c in client.get("/cars", params={"fuel": "electric"}).json())
