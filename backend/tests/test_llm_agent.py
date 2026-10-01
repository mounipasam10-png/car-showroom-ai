"""Exercises the tool-calling loop with a scripted fake OpenAI client (no network)."""
import json
from types import SimpleNamespace as NS

from app.llm_agent import LLMAgent
from app.service import ChatService
from app.sessions import Session


def tool_call(name, args, id="call_1"):
    return NS(id=id, function=NS(name=name, arguments=json.dumps(args)))


def completion(content=None, tool_calls=None):
    return NS(choices=[NS(message=NS(content=content, tool_calls=tool_calls))])


class FakeClient:
    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_tool_loop_executes_tools_and_returns_cars():
    client = FakeClient([
        completion(tool_calls=[tool_call("search_cars", {"max_price": 30000, "car_type": "EV"})]),
        completion(content="The **Chevy Bolt EV** is your best bet."),
    ])
    out = LLMAgent(client=client).respond(Session(id="s"), "cheap EV please")
    assert "Bolt" in out["reply"]
    assert [c["name"] for c in out["cars"]] == ["Chevy Bolt EV"]
    tool_msg = [m for m in client.calls[1]["messages"] if m["role"] == "tool"][0]
    assert json.loads(tool_msg["content"])["count"] == 1  # model saw real tool output


def test_history_is_kept_between_turns():
    client = FakeClient([completion(content="Hi!"), completion(content="Sure.")])
    s, agent = Session(id="s"), LLMAgent(client=client)
    agent.respond(s, "hello")
    agent.respond(s, "and now?")
    roles = [m["role"] for m in client.calls[1]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]


def test_bad_tool_args_do_not_crash():
    client = FakeClient([
        completion(tool_calls=[NS(id="c", function=NS(name="search_cars", arguments="{not json"))]),
        completion(content="Could you tell me your budget?"),
    ])
    assert "budget" in LLMAgent(client=client).respond(Session(id="s"), "car").get("reply")


def test_service_falls_back_to_rules_when_llm_fails():
    svc = ChatService(llm=LLMAgent(client=FakeClient([RuntimeError("API down")])))
    r = svc.chat(None, "SUV under 40k")
    assert r["mode"] == "rules" and r["cars"]


def test_runaway_tool_loop_is_capped():
    looping = [completion(tool_calls=[tool_call("search_knowledge", {"query": "x"})]) for _ in range(10)]
    svc = ChatService(llm=LLMAgent(client=FakeClient(looping)))
    assert svc.chat(None, "SUV under 40k")["mode"] == "rules"
