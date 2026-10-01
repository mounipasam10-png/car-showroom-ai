"""AutoElite Showroom AI: FastAPI app. Run from backend/: uvicorn app.main:app --reload"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

load_dotenv()
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

from . import catalog  # noqa: E402
from .service import ChatService  # noqa: E402

app = FastAPI(title="AutoElite Showroom AI", version="2.0.0")
origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",")]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False, allow_methods=["*"], allow_headers=["*"])
service = ChatService()


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    session_id: str | None = Field(default=None, max_length=64)


class ChatResponse(BaseModel):
    reply: str
    session_id: str
    mode: str
    cars: list[dict] = []
    suggestions: list[str] = []


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    return service.chat(req.session_id, req.message.strip())


@app.post("/reset")
def reset(session_id: str | None = None):
    return {"session_id": service.reset(session_id)}


@app.get("/cars")
def cars(type: str | None = None, fuel: str | None = None, max_price: int | None = None):
    return [catalog.public_car(c) for c in catalog.search_cars(max_price=max_price, car_type=type, fuel=fuel)]


@app.get("/health")
def health():
    return {"status": "ok", "mode": "llm" if service.llm else "rules", "cars": len(catalog.load_cars())}


FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
if FRONTEND.is_dir():  # serve the UI from the same origin
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
