# AutoElite Showroom AI

A conversational car-shopping assistant. Visitors describe what they want ("a hybrid SUV under 35k for my family"), and the assistant recommends real cars from inventory, compares models, and answers showroom questions (financing, EV charging, test drives).

**Two modes, one API**

| Mode | When | How it works |
|---|---|---|
| `llm` | `OPENAI_API_KEY` set | OpenAI **tool-calling agent**. The model can only see inventory through tools (`search_cars`, `get_car_details`, `compare_cars`, `search_knowledge`), so answers are grounded in the catalog. |
| `rules` | no key, or the LLM call fails | Deterministic slot-filling agent over the same tools/data. The service degrades to this automatically, so the app never goes down with the LLM. |

## Architecture

```
frontend/index.html ──POST /chat {message, session_id}──▶ FastAPI (app/main.py)
                                                              │
                                                     ChatService (service.py)
                                          ┌──────────────────┴──────────────────┐
                                   LLMAgent (llm_agent.py)              RulesAgent (rules_agent.py)
                                          │  tool-calling loop (max 5 steps)       │
                                          └──────────────▶ tools.py ◀──────────────┘
                                                   catalog.py (filter/rank)  retriever.py (BM25 RAG)
                                                   data/cars.json            data/faq.json
```

Key design choices
- **Grounding:** the LLM never gets the catalog in its prompt; it must call tools. Tool errors are returned as data instead of raising.
- **Retrieval:** a dependency-free BM25 retriever over car descriptions and FAQ docs. It is lexical on purpose (runs offline, tiny corpus); `Retriever` is the seam to swap in embeddings + a vector DB when the corpus grows.
- **Sessions:** per-visitor session IDs with TTL/size-capped eviction (the original shared one global `default_user`).
- **Safety/robustness:** input length limits, no HTML injection (frontend escapes server text), prompt-injection rule in the system prompt, bounded tool loop, 20s LLM timeout, graceful fallback.

## Run it

```bash
cd backend
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # optional: add OPENAI_API_KEY
uvicorn app.main:app --reload
```
Open http://localhost:8000 (the API also serves the frontend). `GET /health` shows the active mode.

Docker: `docker build -t autoelite . && docker run -p 8000:8000 -e OPENAI_API_KEY=sk-... autoelite`

## Tests & evaluation

```bash
cd backend
pip install -r requirements-dev.txt
pytest -q                          # 21 tests: catalog, NLU, retrieval, sessions, API, LLM tool loop (fake client)
python -m eval.run_eval --rules    # offline agent on 30 scripted conversations
python -m eval.run_eval            # same set against the real LLM (needs OPENAI_API_KEY)
```
The eval reports pass rate and a **constraint/grounding violation count** (returned cars that break the user's type/fuel/budget/seats limits, or aren't in the catalog).

| Agent | Cases passed | Violations |
|---|---|---|
| rules (offline) | 30/30 | 0 |
| llm (`gpt-4o-mini`) | _run it and fill in_ | _…_ |

> The rules agent was developed alongside this eval set, so its 100% shows regression safety, not generalization. The LLM row is the honest number. Expand the set with real user queries over time.

## Data
`backend/data/cars.json` is illustrative demo data (prices/specs are approximate). `faq.json` contains sample showroom policies.

## Roadmap
Embedding-based retrieval + vector store · streaming responses · rate limiting and auth · conversation logging with feedback buttons · Postgres-backed inventory · deployment (Render/Fly.io/AWS) with a live demo link.
