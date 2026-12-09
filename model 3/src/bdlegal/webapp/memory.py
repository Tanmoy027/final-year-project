"""The three memory layers of the System A web application.

Layer 1 - conversation memory (within one chat)
    The last ``SHORT_TERM_MESSAGES`` messages are passed to the pipeline word for
    word, and everything older is folded into a running summary. The query
    analyst uses both to rewrite follow-up questions into standalone questions.

Layer 2 - user memory (across chats, like ChatGPT's saved memories)
    After each turn, lasting facts about the user (preferred language, role,
    recurring topics) are extracted from what the *user* wrote. The user can see,
    edit, delete or switch them off.

Layer 3 - past-chat recall
    Each conversation gets a short recall text embedded with BGE-M3 (the model
    the retriever already loads). When a question refers to an earlier chat
    ("last time", "earlier", ...), the most similar past chats are added as
    background context.

Safety rule shared by all layers: memory is context only. It is never placed in
the evidence ledger and can never be cited, so every answer must still rest on
retrieved statutory provisions and pass the verifier and trust gate.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from bdlegal.schema import Message

from . import db

logger = logging.getLogger("bdlegal.memory")

SHORT_TERM_MESSAGES = 12        # last 6 turns (user + assistant)
SUMMARY_EVERY = 2               # refresh the running summary once a full turn has aged out
MAX_ASSISTANT_CHARS = 700       # assistant messages are shortened in the history
MAX_MEMORIES_PER_USER = 40
MAX_MEMORY_CHARS = 200
RECALL_TOP_K = 2
RECALL_MIN_SCORE = 0.45

# ---------------------------------------------------------------------------
# Pluggable dependencies (replaced by fakes in tests)
# ---------------------------------------------------------------------------


def _default_llm():
    from bdlegal.llm.base import get_task_llm
    return get_task_llm("query_analyst")


def _default_embedder(texts: list[str]) -> np.ndarray:
    from bdlegal.agents.retrieve import _get_hybrid_retriever
    model = _get_hybrid_retriever().dense.model
    vectors = model.encode(texts, normalize_embeddings=True)
    return np.asarray(vectors, dtype=np.float32)


def _default_background(fn: Callable[[], None]) -> None:
    threading.Thread(target=fn, daemon=True).start()


llm_factory: Callable[[], Any] = _default_llm
embedder: Callable[[list[str]], np.ndarray] = _default_embedder
run_in_background: Callable[[Callable[[], None]], None] = _default_background


def _llm_text(prompt: str, system: str) -> str | None:
    try:
        llm = llm_factory()
        if llm is None:
            return None
        return llm.generate(prompt=prompt, system=system, temperature=0.0)
    except Exception as exc:  # network or provider failure must never break chat
        logger.warning("memory LLM call failed: %s", exc)
        return None


def _parse_json(text: str | None) -> Any:
    if not text:
        return None
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
    return None


# ---------------------------------------------------------------------------
# Layer 1: conversation memory
# ---------------------------------------------------------------------------
def _shorten_assistant(text: str) -> str:
    text = re.sub(r"\n+\s*⚠️.*$", "", text, flags=re.DOTALL).strip()
    if len(text) > MAX_ASSISTANT_CHARS:
        text = text[:MAX_ASSISTANT_CHARS].rsplit(" ", 1)[0] + " ..."
    return text


def build_history(messages: list[dict[str, Any]]) -> list[Message]:
    """Last ``SHORT_TERM_MESSAGES`` messages as pipeline ``Message`` objects."""
    recent = messages[-SHORT_TERM_MESSAGES:]
    history: list[Message] = []
    for m in recent:
        content = m["content"] if m["role"] == "user" else _shorten_assistant(m["content"])
        history.append(Message(role=m["role"], content=content))
    return history


SUMMARY_SYSTEM = (
    "You summarise the earlier part of a conversation between a user and a Bangladeshi "
    "legal information assistant."
)
SUMMARY_PROMPT = """Update the running summary of this conversation.

Previous summary:
{previous}

Older messages to fold in:
{messages}

Write at most 120 words. Keep: what the user asked, the Acts and section numbers that came up,
and any facts the user stated about their situation. Do not add legal conclusions that were not
stated. Write in the language the user mostly used. Return only the summary text."""


def refresh_summary(conversation_id: str) -> None:
    """Fold messages that fell out of the short-term window into the summary."""
    conv_rows = db.list_messages(conversation_id)
    cutoff = len(conv_rows) - SHORT_TERM_MESSAGES
    if cutoff <= 0:
        return
    with db.connect() as conn:
        row = conn.execute(
            "SELECT summary, summarized_count FROM conversations WHERE id = ?", (conversation_id,)
        ).fetchone()
    if row is None:
        return
    previous, done = row["summary"], row["summarized_count"]
    if cutoff - done < SUMMARY_EVERY and done > 0:
        return
    new_messages = conv_rows[done:cutoff]
    if not new_messages:
        return
    lines = []
    for m in new_messages:
        speaker = "User" if m["role"] == "user" else "Assistant"
        text = m["content"] if m["role"] == "user" else _shorten_assistant(m["content"])
        lines.append(f"{speaker}: {text}")
    summary = _llm_text(
        SUMMARY_PROMPT.format(previous=previous or "(none)", messages="\n".join(lines)), SUMMARY_SYSTEM
    )
    if not summary:
        # Fallback without an LLM: keep the user's earlier questions.
        asked = [m["content"][:150] for m in new_messages if m["role"] == "user"]
        summary = (previous + " " if previous else "") + " ".join(f"User asked: {q}" for q in asked)
        summary = summary[-1200:]
    db.update_conversation_summary(conversation_id, summary.strip(), cutoff)


# ---------------------------------------------------------------------------
# Layer 2: user memory
# ---------------------------------------------------------------------------
_SENSITIVE = re.compile(
    r"(accus|arrest|convict|charged with|charge sheet|\bjail|prison|bail for me|my crime|"
    r"i (killed|stole|murdered|hit|cheated)|police (case|complaint) against|fir against|"
    r"hiv|cancer|disease|illness|pregnan|mental health|religio|political|vote for|"
    r"password|bank account|\bnid\b|national id|phone number|home address|"
    r"\d[\d,]*\s*(taka|tk|bdt)|"
    r"অভিযুক্ত|গ্রেপ্তার|গ্রেফতার|জেল|কারাগার|রোগ|অসুস্থ|গর্ভবতী|ধর্ম|রাজনৈতিক|পাসওয়ার্ড|"
    r"ব্যাংক হিসাব|জাতীয় পরিচয়পত্র|\d+\s*টাকা)",
    re.IGNORECASE,
)


def is_sensitive(text: str) -> bool:
    return bool(_SENSITIVE.search(text))


EXTRACT_SYSTEM = (
    "You maintain a short list of lasting facts about a user of a Bangladeshi legal "
    "information assistant. You only record preferences and general context."
)
EXTRACT_PROMPT = """Existing memories (id: text):
{existing}

The user's latest message:
\"\"\"{message}\"\"\"

Decide whether this message reveals a LASTING fact worth remembering for future chats.
Allowed kinds of facts:
- preferred answer language or level of detail ("Prefers answers in Bangla", "Wants section numbers")
- occupation or role ("Is a law student", "Works in a garment factory")
- recurring legal areas of interest ("Often asks about the Labour Act")
Never record:
- anything about crimes, accusations, arrests, court cases or disputes the user is involved in
- health, religion, politics, money amounts, contact details, identity numbers or passwords
- the legal question itself or any legal rule (those belong to the law, not to the user)
Only record facts the user stated about themselves. Write each fact in English, under 15 words.
If an existing memory is now wrong, list its id in "remove".

Return JSON only: {{"add": ["..."], "remove": ["id"]}}. Return {{"add": [], "remove": []}} if nothing applies."""


def _normalise(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def extract_user_facts(user_id: str, conversation_id: str, user_message: str) -> list[str]:
    """Run layer-2 extraction on one user message. Returns the facts added."""
    existing = db.list_memories(user_id)
    existing_txt = "\n".join(f"{m['id']}: {m['content']}" for m in existing) or "(none)"
    data = _parse_json(_llm_text(EXTRACT_PROMPT.format(existing=existing_txt, message=user_message[:1500]),
                                 EXTRACT_SYSTEM))
    if not isinstance(data, dict):
        return []

    existing_ids = {m["id"] for m in existing if m["source"] == "auto"}
    for mid in data.get("remove", []) or []:
        if isinstance(mid, str) and mid in existing_ids:
            db.delete_memory(user_id, mid)

    added: list[str] = []
    known = [_normalise(m["content"]) for m in db.list_memories(user_id)]
    for fact in data.get("add", []) or []:
        if not isinstance(fact, str):
            continue
        fact = fact.strip()[:MAX_MEMORY_CHARS]
        norm = _normalise(fact)
        if not norm or is_sensitive(fact):
            continue
        if any(norm == k or norm in k or k in norm for k in known):
            continue
        if len(known) >= MAX_MEMORIES_PER_USER:
            break
        db.add_memory(user_id, fact, source="auto", source_conversation_id=conversation_id)
        known.append(norm)
        added.append(fact)
    return added


# ---------------------------------------------------------------------------
# Layer 3: past-chat recall
# ---------------------------------------------------------------------------
_PAST_REFERENCE = re.compile(
    r"(last time|earlier (you|we|i)|previous (chat|conversation|question|answer)|"
    r"you (told|said|mentioned|explained)|we (discussed|talked)|i asked (you )?(before|earlier)|"
    r"\bremember\b|other chat|another chat|last week|yesterday|"
    r"গতবার|গত সপ্তাহে|গতকাল|মনে আছে|বলেছিলে|বলেছিলেন|আলোচনা করেছিলাম|"
    r"আগের (চ্যাট|প্রশ্ন|আলোচনা|উত্তর)|আগে (জিজ্ঞেস|জিজ্ঞাসা) করেছিলাম)",
    re.IGNORECASE,
)


def refers_to_past(query: str) -> bool:
    return bool(_PAST_REFERENCE.search(query))


def _to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def _from_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def refresh_recall(conversation_id: str) -> None:
    """Rebuild the recall text and embedding of one conversation."""
    with db.connect() as conn:
        row = conn.execute("SELECT title, summary FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
    if row is None:
        return
    messages = db.list_messages(conversation_id)
    questions = [m["content"][:200] for m in messages if m["role"] == "user"][-10:]
    last_answer = next((m for m in reversed(messages) if m["role"] == "assistant"), None)
    parts = [f"Title: {row['title']}"]
    if row["summary"]:
        parts.append(f"Summary: {row['summary']}")
    parts.append("Questions: " + " | ".join(questions))
    if last_answer is not None:
        parts.append("Last answer: " + _shorten_assistant(last_answer["content"])[:400])
    recall_text = "\n".join(parts)
    try:
        vector = embedder([recall_text])[0]
        blob = _to_blob(vector)
    except Exception as exc:
        logger.warning("recall embedding failed: %s", exc)
        blob = None
    db.update_conversation_recall(conversation_id, recall_text, blob)


def recall_past_chats(user_id: str, query: str, exclude_id: str | None,
                      top_k: int = RECALL_TOP_K, min_score: float = RECALL_MIN_SCORE) -> list[dict[str, Any]]:
    candidates = db.conversations_with_recall(user_id, exclude_id)
    if not candidates:
        return []
    try:
        qvec = embedder([query])[0]
    except Exception as exc:
        logger.warning("query embedding failed: %s", exc)
        return []
    matrix = np.stack([_from_blob(c["recall_embedding"]) for c in candidates])
    scores = matrix @ np.asarray(qvec, dtype=np.float32)
    order = np.argsort(-scores)[:top_k]
    results = []
    for i in order:
        if scores[i] < min_score:
            continue
        c = candidates[int(i)]
        results.append({"id": c["id"], "title": c["title"], "score": float(scores[i]),
                        "text": c["recall_text"][:700]})
    return results


# ---------------------------------------------------------------------------
# Putting the layers together
# ---------------------------------------------------------------------------
@dataclass
class MemoryContext:
    history: list[Message] = field(default_factory=list)
    conversation_summary: str = ""
    user_memory: list[str] = field(default_factory=list)
    past_chats: list[dict[str, Any]] = field(default_factory=list)

    def to_state(self) -> dict[str, Any]:
        """Fields added to the LangGraph ``AgentState``."""
        past = "\n\n".join(f"Earlier chat \"{p['title']}\":\n{p['text']}" for p in self.past_chats)
        return {
            "history": self.history,
            "conversation_summary": self.conversation_summary,
            "user_memory": "\n".join(f"- {m}" for m in self.user_memory),
            "past_context": past,
        }

    def usage(self) -> dict[str, Any]:
        """Small summary shown in the UI under each answer."""
        return {
            "history_messages": len(self.history),
            "used_summary": bool(self.conversation_summary),
            "user_memories": len(self.user_memory),
            "past_chats": [{"id": p["id"], "title": p["title"]} for p in self.past_chats],
        }


def build_context(user: dict[str, Any], conversation: dict[str, Any], query: str,
                  previous_messages: list[dict[str, Any]]) -> MemoryContext:
    ctx = MemoryContext()
    ctx.history = build_history(previous_messages)
    if len(previous_messages) > SHORT_TERM_MESSAGES:
        ctx.conversation_summary = conversation.get("summary", "") or ""
    if user.get("save_memories"):
        ctx.user_memory = [m["content"] for m in db.list_memories(user["id"])]
    if user.get("reference_past_chats") and refers_to_past(query):
        ctx.past_chats = recall_past_chats(user["id"], query, exclude_id=conversation["id"])
    return ctx


def after_turn(user: dict[str, Any], conversation_id: str, user_message: str) -> None:
    """Update all three layers after an answer has been saved."""
    try:
        refresh_summary(conversation_id)
    except Exception as exc:
        logger.warning("summary refresh failed: %s", exc)
    try:
        if user.get("save_memories"):
            extract_user_facts(user["id"], conversation_id, user_message)
    except Exception as exc:
        logger.warning("memory extraction failed: %s", exc)
    try:
        refresh_recall(conversation_id)
    except Exception as exc:
        logger.warning("recall refresh failed: %s", exc)


# ---------------------------------------------------------------------------
# Conversation titles
# ---------------------------------------------------------------------------
TITLE_PROMPT = """Write a short title (3 to 6 words) for a chat that starts with this legal question.
Use the same language as the question. No quotes, no ending punctuation.

Question: {question}"""


def fallback_title(question: str) -> str:
    text = re.sub(r"\s+", " ", question).strip()
    return text if len(text) <= 48 else text[:48].rsplit(" ", 1)[0] + "..."


def generate_title(question: str) -> str:
    title = _llm_text(TITLE_PROMPT.format(question=question[:500]), "You write concise chat titles.")
    if title:
        title = title.strip().strip('"').strip("'").splitlines()[0].strip()
        if 0 < len(title) <= 80:
            return title
    return fallback_title(question)
