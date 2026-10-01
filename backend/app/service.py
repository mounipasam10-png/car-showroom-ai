"""ChatService: picks LLM or rules agent, with graceful degradation."""
from __future__ import annotations

import logging
import os

from .llm_agent import LLMAgent
from .rules_agent import RulesAgent
from .sessions import SessionStore


log = logging.getLogger("showroom.service")


class ChatService:
    def __init__(
        self,
        llm: LLMAgent | None = None,
        store: SessionStore | None = None,
    ):
        self.store = store or SessionStore()
        self.rules = RulesAgent()
        self.llm = llm

        if (
            self.llm is None
            and os.getenv("OPENAI_API_KEY")
            and os.getenv("USE_LLM", "1") != "0"
        ):
            try:
                self.llm = LLMAgent()
            except Exception:  # noqa: BLE001
                log.exception(
                    "LLM unavailable, using rules agent"
                )

    def chat(
        self,
        session_id: str | None,
        message: str,
    ) -> dict:
        # Load an existing session or create a new one.
        s = self.store.get(session_id)

        mode = "rules"

        if self.llm:
            try:
                result = self.llm.respond(
                    s,
                    message,
                )
                mode = "llm"

            except Exception:  # noqa: BLE001
                log.exception(
                    "LLM call failed; falling back to rules"
                )

                result = self.rules.respond(
                    s,
                    message,
                )

        else:
            result = self.rules.respond(
                s,
                message,
            )

        # Persist session changes to PostgreSQL.
        self.store.save(s)

        return {
            "session_id": s.id,
            "mode": mode,
            **result,
        }

    def reset(
        self,
        session_id: str | None,
    ) -> str:
        # Load the session.
        s = self.store.get(session_id)

        # Clear filters, recommendations, and history.
        s.reset()

        # Persist the reset state to PostgreSQL.
        self.store.save(s)

        return s.id