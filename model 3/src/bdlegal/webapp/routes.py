"""FastAPI routes for the System A web application.

Auth:          POST /api/auth/register, POST /api/auth/login, GET /api/auth/me, PATCH /api/me
Conversations: GET /api/conversations, GET/PATCH/DELETE /api/conversations/{id}
Chat:          POST /api/chat  (Server-Sent Events: conversation, memory, stage, message, title, done)
Memory:        GET/POST/DELETE /api/memories, PATCH/DELETE /api/memories/{id}
"""

from __future__ import annotations

import json
import logging
import re
import threading
from typing import Any, Iterator

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from . import auth, db, memory, pipeline

logger = logging.getLogger("bdlegal.webapp")

router = APIRouter(prefix="/api")

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MAX_MESSAGE_CHARS = 4000


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def public_user(user: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": user["id"],
        "email": user["email"],
        "name": user["name"],
        "save_memories": bool(user["save_memories"]),
        "reference_past_chats": bool(user["reference_past_chats"]),
    }


def current_user(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Not signed in")
    user_id = auth.read_token(authorization.split(" ", 1)[1].strip())
    user = db.get_user(user_id) if user_id else None
    if user is None:
        raise HTTPException(status_code=401, detail="Session expired, please sign in again")
    return user


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
class RegisterBody(BaseModel):
    email: str
    name: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=8, max_length=200)


class LoginBody(BaseModel):
    email: str
    password: str


class SettingsBody(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=80)
    save_memories: bool | None = None
    reference_past_chats: bool | None = None


@router.post("/auth/register")
def register(body: RegisterBody):
    email = body.email.strip().lower()
    if not EMAIL_RE.match(email):
        raise HTTPException(status_code=400, detail="Please enter a valid email address")
    if db.get_user_by_email(email):
        raise HTTPException(status_code=409, detail="An account with this email already exists")
    user = db.create_user(email, body.name, auth.hash_password(body.password))
    return {"token": auth.create_token(user["id"]), "user": public_user(user)}


@router.post("/auth/login")
def login(body: LoginBody):
    user = db.get_user_by_email(body.email)
    if user is None or not auth.verify_password(body.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Wrong email or password")
    return {"token": auth.create_token(user["id"]), "user": public_user(user)}


@router.get("/auth/me")
def me(user: dict = Depends(current_user)):
    return public_user(user)


@router.patch("/me")
def update_me(body: SettingsBody, user: dict = Depends(current_user)):
    db.update_user_settings(
        user["id"], name=body.name, save_memories=body.save_memories,
        reference_past_chats=body.reference_past_chats,
    )
    return public_user(db.get_user(user["id"]))


# ---------------------------------------------------------------------------
# Conversations
# ---------------------------------------------------------------------------
class RenameBody(BaseModel):
    title: str = Field(min_length=1, max_length=120)


@router.get("/conversations")
def conversations(q: str | None = Query(default=None, max_length=200), user: dict = Depends(current_user)):
    return db.list_conversations(user["id"], q)


@router.get("/conversations/{conversation_id}")
def conversation(conversation_id: str, user: dict = Depends(current_user)):
    conv = db.get_conversation(user["id"], conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {
        "id": conv["id"],
        "title": conv["title"],
        "created_at": conv["created_at"],
        "updated_at": conv["updated_at"],
        "messages": db.list_messages(conv["id"]),
    }


@router.patch("/conversations/{conversation_id}")
def rename(conversation_id: str, body: RenameBody, user: dict = Depends(current_user)):
    if not db.rename_conversation(user["id"], conversation_id, body.title):
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"ok": True}


@router.delete("/conversations/{conversation_id}")
def delete(conversation_id: str, user: dict = Depends(current_user)):
    if not db.delete_conversation(user["id"], conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"ok": True}


# ---------------------------------------------------------------------------
# Chat (Server-Sent Events)
# ---------------------------------------------------------------------------
class ChatBody(BaseModel):
    content: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    conversation_id: str | None = None


def _chat_events(user: dict[str, Any], conv: dict[str, Any], is_new: bool, content: str) -> Iterator[str]:
    title_box: dict[str, str] = {}
    title_thread = None
    if is_new:
        def make_title() -> None:
            title_box["title"] = memory.generate_title(content)

        title_thread = threading.Thread(target=make_title, daemon=True)
        title_thread.start()

    previous = db.list_messages(conv["id"])
    user_msg = db.add_message(conv["id"], "user", content)
    yield _sse("conversation", {"id": conv["id"], "title": conv["title"], "created": is_new,
                                "user_message": user_msg})

    try:
        ctx = memory.build_context(user, conv, content, previous)
    except Exception as exc:  # memory must never block an answer
        logger.warning("building memory context failed: %s", exc)
        ctx = memory.MemoryContext(history=memory.build_history(previous))
    usage = ctx.usage()
    yield _sse("memory", usage)

    result: dict[str, Any] | None = None
    try:
        state = pipeline.initial_state(conv["id"], content, ctx.to_state())
        for kind, data in pipeline.run(state):
            if kind == "stage":
                yield _sse("stage", data)
            else:
                result = data
    except Exception as exc:
        logger.error("pipeline failed: %s", exc, exc_info=True)
        result = {"kind": "error", "decision": "abstain", "citations": [],
                  "answer_text": "Sorry, something went wrong while answering. Please try again."}

    meta = {k: v for k, v in result.items() if k != "answer_text"}
    meta["memory"] = usage
    assistant_msg = db.add_message(conv["id"], "assistant", result["answer_text"], kind=result["kind"], meta=meta)
    yield _sse("message", assistant_msg)

    if title_thread is not None:
        title_thread.join(timeout=10)
        title = title_box.get("title")
        if title and title != conv["title"]:
            db.rename_conversation(user["id"], conv["id"], title)
            yield _sse("title", {"id": conv["id"], "title": title})

    if result["kind"] != "error":
        memory.run_in_background(lambda: memory.after_turn(user, conv["id"], content))
    yield _sse("done", {"id": conv["id"]})


@router.post("/chat")
def chat(body: ChatBody, user: dict = Depends(current_user)):
    content = body.content.strip()
    if not content:
        raise HTTPException(status_code=400, detail="Message is empty")
    if body.conversation_id:
        conv = db.get_conversation(user["id"], body.conversation_id)
        if conv is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        is_new = False
    else:
        conv = db.create_conversation(user["id"], memory.fallback_title(content))
        is_new = True
    return StreamingResponse(
        _chat_events(user, conv, is_new, content),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Memory (layer 2)
# ---------------------------------------------------------------------------
class MemoryBody(BaseModel):
    content: str = Field(min_length=1, max_length=memory.MAX_MEMORY_CHARS)


@router.get("/memories")
def memories(user: dict = Depends(current_user)):
    return db.list_memories(user["id"])


@router.post("/memories")
def add_memory(body: MemoryBody, user: dict = Depends(current_user)):
    return db.add_memory(user["id"], body.content, source="manual")


@router.patch("/memories/{memory_id}")
def edit_memory(memory_id: str, body: MemoryBody, user: dict = Depends(current_user)):
    if not db.update_memory(user["id"], memory_id, body.content):
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"ok": True}


@router.delete("/memories/{memory_id}")
def remove_memory(memory_id: str, user: dict = Depends(current_user)):
    if not db.delete_memory(user["id"], memory_id):
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"ok": True}


@router.delete("/memories")
def clear_memories(user: dict = Depends(current_user)):
    return {"deleted": db.clear_memories(user["id"])}
