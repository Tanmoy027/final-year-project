"""Tests for the System A web app: accounts, chat history and the three memory layers.

The LangGraph pipeline, the LLM and the embedding model are replaced by fakes,
so these tests run offline in a second.
"""

import hashlib
import json
import re

import numpy as np
import pytest
from fastapi.testclient import TestClient

from bdlegal.schema import FinalResponse, QueryPlan, TraceEvent, VerificationReport
from bdlegal.webapp import db, memory, pipeline


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
class FakeLLM:
    def generate(self, prompt, system=None, temperature=0.0, response_schema=None):
        if "Existing memories" in prompt:
            message = prompt.split('"""')[1].lower()
            facts = []
            if "garment" in message:
                facts.append("Works in a garment factory")
            if "bangla" in message:
                facts.append("Prefers answers in Bangla")
            if "arrested" in message:
                facts.append("Was arrested last year for theft")
            return json.dumps({"add": facts, "remove": []})
        if "short title" in prompt:
            return "Theft punishment question"
        if "running summary" in prompt:
            return "The user asked several questions about theft under the Penal Code."
        return "ok"


def fake_embedder(texts):
    vectors = []
    for text in texts:
        v = np.zeros(64, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
        n = np.linalg.norm(v)
        vectors.append(v / n if n else v)
    return np.stack(vectors)


class FakeGraph:
    """Records every pipeline input state and returns a canned answer."""

    def __init__(self):
        self.states = []

    def __call__(self, state):
        self.states.append(state)
        query = state["user_query"]
        plan = QueryPlan(lang="en", standalone_query=f"standalone: {query}", sub_questions=[query],
                         target_acts=["PENAL"])
        yield {"query_analyst": {"plan": plan, "trace": [TraceEvent(node="query_analyst", inputs_summary="",
                                                                    outputs_summary="", latency_ms=12.0)]}}
        yield {"act_retriever": {"candidates": [], "trace": []}}
        yield {"verifier": {"verification": VerificationReport(ids_valid=True, corpus_refs_valid=True,
                                                               trust_score=0.83, decision="accept")}}
        yield {"finalize": {"final": FinalResponse(
            answer_text="Theft is punished under Section 379 [E1].",
            citations=[{"eid": "E1", "law": "The Penal Code, 1860 - s.379", "text_orig": "379. ..."}],
            decision="accept")}}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("BDLEGAL_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("APP_SECRET_KEY", "test-secret")
    db.init_db()
    monkeypatch.setattr(memory, "llm_factory", lambda: FakeLLM())
    monkeypatch.setattr(memory, "embedder", fake_embedder)
    monkeypatch.setattr(memory, "run_in_background", lambda fn: fn())
    fake = FakeGraph()
    monkeypatch.setattr(pipeline, "stream_graph", fake)
    from bdlegal.app.api import app

    c = TestClient(app)
    c.fake_graph = fake
    return c


def register(client, email="a@example.com", name="Asha", password="password123"):
    r = client.post("/api/auth/register", json={"email": email, "name": name, "password": password})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


def parse_sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        lines = block.split("\n")
        name = lines[0].removeprefix("event: ")
        data = json.loads(lines[1].removeprefix("data: "))
        events.append((name, data))
    return events


def ask(client, headers, content, conversation_id=None):
    r = client.post("/api/chat", headers=headers, json={"content": content, "conversation_id": conversation_id})
    assert r.status_code == 200, r.text
    return parse_sse(r.text)


# ---------------------------------------------------------------------------
# Accounts
# ---------------------------------------------------------------------------
def test_register_login_and_me(client):
    headers = register(client)
    assert client.get("/api/auth/me", headers=headers).json()["email"] == "a@example.com"
    assert client.post("/api/auth/register", json={"email": "A@example.com", "name": "x",
                                                   "password": "password123"}).status_code == 409
    assert client.post("/api/auth/login", json={"email": "a@example.com", "password": "wrong-pass"}).status_code == 401
    assert client.post("/api/auth/login", json={"email": "a@example.com", "password": "password123"}).status_code == 200
    assert client.get("/api/auth/me").status_code == 401
    assert client.get("/api/auth/me", headers={"Authorization": "Bearer bad.token"}).status_code == 401


# ---------------------------------------------------------------------------
# Chat history
# ---------------------------------------------------------------------------
def test_chat_creates_conversation_and_saves_messages(client):
    headers = register(client)
    events = ask(client, headers, "What is the punishment for theft?")
    names = [e[0] for e in events]
    assert names[0] == "conversation" and names[1] == "memory"
    assert "stage" in names and names[-1] == "done"
    message = dict(events)["message"]
    assert message["kind"] == "answer"
    assert message["meta"]["trust_score"] == pytest.approx(0.83)
    assert message["meta"]["acts"] == ["PENAL"]
    assert dict(events)["title"]["title"] == "Theft punishment question"

    conv_id = dict(events)["conversation"]["id"]
    listed = client.get("/api/conversations", headers=headers).json()
    assert [c["id"] for c in listed] == [conv_id]
    detail = client.get(f"/api/conversations/{conv_id}", headers=headers).json()
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant"]


def test_follow_up_receives_history(client):
    headers = register(client)
    conv_id = dict(ask(client, headers, "What is the punishment for theft?"))["conversation"]["id"]
    ask(client, headers, "Can police arrest without a warrant for it?", conv_id)
    state = client.fake_graph.states[-1]
    assert [m.role for m in state["history"]] == ["user", "assistant"]
    assert state["history"][0].content == "What is the punishment for theft?"


def test_rename_search_and_delete_conversation(client):
    headers = register(client)
    conv_id = dict(ask(client, headers, "What is the punishment for theft?"))["conversation"]["id"]
    assert client.patch(f"/api/conversations/{conv_id}", headers=headers, json={"title": "My theft chat"}).status_code == 200
    assert client.get("/api/conversations?q=theft", headers=headers).json()[0]["title"] == "My theft chat"
    assert client.get("/api/conversations?q=divorce", headers=headers).json() == []
    assert client.delete(f"/api/conversations/{conv_id}", headers=headers).status_code == 200
    assert client.get(f"/api/conversations/{conv_id}", headers=headers).status_code == 404


def test_users_cannot_see_each_others_chats(client):
    alice = register(client, "alice@example.com")
    bob = register(client, "bob@example.com")
    conv_id = dict(ask(client, alice, "What is the punishment for theft?"))["conversation"]["id"]
    assert client.get(f"/api/conversations/{conv_id}", headers=bob).status_code == 404
    assert client.delete(f"/api/conversations/{conv_id}", headers=bob).status_code == 404
    r = client.post("/api/chat", headers=bob, json={"content": "hi", "conversation_id": conv_id})
    assert r.status_code == 404
    assert client.get("/api/conversations", headers=bob).json() == []


def test_running_summary_after_window_fills(client):
    headers = register(client)
    conv_id = dict(ask(client, headers, "Question 1 about theft"))["conversation"]["id"]
    for i in range(2, 9):
        ask(client, headers, f"Question {i} about theft", conv_id)
    state = client.fake_graph.states[-1]
    assert len(state["history"]) == memory.SHORT_TERM_MESSAGES
    assert "theft" in state["conversation_summary"]


# ---------------------------------------------------------------------------
# Layer 2: user memory
# ---------------------------------------------------------------------------
def test_user_facts_are_saved_and_used(client):
    headers = register(client)
    ask(client, headers, "I work in a garment factory. What are the working hours?")
    facts = [m["content"] for m in client.get("/api/memories", headers=headers).json()]
    assert facts == ["Works in a garment factory"]

    events = ask(client, headers, "What about overtime pay?")
    assert client.fake_graph.states[-1]["user_memory"] == "- Works in a garment factory"
    assert dict(events)["memory"]["user_memories"] == 1


def test_sensitive_facts_are_not_saved(client):
    headers = register(client)
    ask(client, headers, "I was arrested last year. What does section 54 say?")
    assert client.get("/api/memories", headers=headers).json() == []
    assert memory.is_sensitive("Was accused of theft")
    assert memory.is_sensitive("Earns 12000 taka per month")
    assert not memory.is_sensitive("Prefers answers in Bangla")


def test_memory_switch_off(client):
    headers = register(client)
    client.patch("/api/me", headers=headers, json={"save_memories": False})
    ask(client, headers, "I work in a garment factory. What are the working hours?")
    assert client.get("/api/memories", headers=headers).json() == []
    assert client.fake_graph.states[-1]["user_memory"] == ""


def test_memory_crud(client):
    headers = register(client)
    created = client.post("/api/memories", headers=headers, json={"content": "Is a law student"}).json()
    assert created["source"] == "manual"
    assert client.patch(f"/api/memories/{created['id']}", headers=headers,
                        json={"content": "Is a final-year law student"}).status_code == 200
    assert client.get("/api/memories", headers=headers).json()[0]["content"] == "Is a final-year law student"
    other = register(client, "other@example.com")
    assert client.delete(f"/api/memories/{created['id']}", headers=other).status_code == 404
    assert client.delete(f"/api/memories/{created['id']}", headers=headers).status_code == 200
    client.post("/api/memories", headers=headers, json={"content": "one"})
    assert client.delete("/api/memories", headers=headers).json() == {"deleted": 1}


# ---------------------------------------------------------------------------
# Layer 3: past-chat recall
# ---------------------------------------------------------------------------
def test_past_chat_recall(client):
    headers = register(client)
    ask(client, headers, "What is the punishment for theft under the penal code?")
    ask(client, headers, "How many hours can a worker work per week?")

    events = ask(client, headers, "Last time you told me about the punishment for theft, remind me")
    past = dict(events)["memory"]["past_chats"]
    assert len(past) >= 1 and past[0]["title"] == "Theft punishment question"
    assert "theft" in client.fake_graph.states[-1]["past_context"].lower()

    # No reference to the past -> no recall
    events = ask(client, headers, "What is the punishment for theft?")
    assert dict(events)["memory"]["past_chats"] == []


def test_past_reference_detection():
    assert memory.refers_to_past("Last time you told me about bail")
    assert memory.refers_to_past("গতবার আপনি জামিন নিয়ে কী বলেছিলেন?")
    assert not memory.refers_to_past("Can police arrest before a warrant is issued?")


# ---------------------------------------------------------------------------
# Pipeline helpers
# ---------------------------------------------------------------------------
def test_heuristic_follow_up_rewrite():
    from bdlegal.agents.query_analyst import _heuristic_standalone
    from bdlegal.schema import Message

    history = [Message(role="user", content="What is the punishment for theft?"),
               Message(role="assistant", content="Section 379 ...")]
    assert _heuristic_standalone("Is it bailable?", history) == "What is the punishment for theft? Is it bailable?"
    assert _heuristic_standalone("What is the punishment for murder?", history) == "What is the punishment for murder?"
    assert _heuristic_standalone("Is it bailable?", []) == "Is it bailable?"


def test_pipeline_without_final_reports_error(monkeypatch):
    monkeypatch.setattr(pipeline, "stream_graph", lambda state: iter([{"query_analyst": {"trace": []}}]))
    events = list(pipeline.run(pipeline.initial_state("s", "q", {})))
    assert events[-1][0] == "result" and events[-1][1]["kind"] == "error"
