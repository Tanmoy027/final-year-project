"""Pydantic models for all data crossing module boundaries."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, Optional

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------
ActCode = Literal["CONST", "CPC", "CRPC", "COMPANIES", "ICT", "LABOUR", "PENAL"]


# ---------------------------------------------------------------------------
# Data-layer models
# ---------------------------------------------------------------------------
class RawRecord(BaseModel):
    """One row from all_laws.json (18 fields). Part/Chapter may be null."""

    law_name_en: str
    law_name_bn: str
    part_no_en: str | None = None
    part_no_bn: str | None = None
    part_name_en: str | None = None
    part_name_bn: str | None = None
    chapter_no_en: str | None = None
    chapter_no_bn: str | None = None
    chapter_name_en: str | None = None
    chapter_name_bn: str | None = None
    section_no_en: str | None = None
    section_no_bn: str | None = None
    section_name_en: str | None = None
    section_name_bn: str | None = None
    content_en: str
    content_bn: str
    source_language: str
    source_file: str | None = Field(default=None, alias="_source_file")

    model_config = {"populate_by_name": True}


class ProcessedRecord(BaseModel):
    """Derived record written to records.jsonl (§5.1)."""

    record_id: str  # f"{ACT_CODE}:{section_no_en}", suffix "#2","#3" on collision
    act_code: ActCode
    orig_lang: str  # = source_language
    content_orig: str
    content_trans: str
    heading_orig: str
    heading_trans: str
    is_definitions: bool
    has_gap: bool
    translation_risk: float = 0.0

    # Carry forward raw fields
    law_name_en: str
    law_name_bn: str
    part_no_en: str | None = None
    part_no_bn: str | None = None
    part_name_en: str | None = None
    part_name_bn: str | None = None
    chapter_no_en: str | None = None
    chapter_no_bn: str | None = None
    chapter_name_en: str | None = None
    chapter_name_bn: str | None = None
    section_no_en: str | None = None
    section_no_bn: str | None = None
    section_name_en: str | None = None
    section_name_bn: str | None = None
    content_en: str
    content_bn: str
    source_language: str
    source_file: str | None = Field(default=None, alias="_source_file")

    model_config = {"populate_by_name": True}


class ChunkRecord(BaseModel):
    """One chunk for indexing (§5.2)."""

    record_id: str
    chunk_idx: int
    contextual_header_en: str
    contextual_header_bn: str
    text_en: str
    text_bn: str
    side_is_original_en: bool
    side_is_original_bn: bool


class EdgeRecord(BaseModel):
    """One edge in the reference graph (§5.4)."""

    source_id: str
    target_id: str
    edge_type: Literal["CONTAINS", "NEXT", "REFERS_TO", "DEFINES_FOR"]
    method: str  # e.g. "regex", "llm", "structure"
    confidence: float


# ---------------------------------------------------------------------------
# Agent-layer models (§7.1)
# ---------------------------------------------------------------------------
class QueryPlan(BaseModel):
    """Output of the query_analyst node."""

    lang: Literal["bn", "en", "mixed"]
    standalone_query: str
    sub_questions: list[str] = Field(default_factory=list, max_length=4)
    target_acts: list[ActCode] = Field(default_factory=list)
    needs_clarification: bool = False
    clarification_question: str | None = None
    out_of_scope: bool = False
    out_of_scope_reason: str | None = None


class EvidenceItem(BaseModel):
    """One piece of evidence in the ledger."""

    eid: str  # "E1", "E2", ...
    record_id: str
    act_code: ActCode
    section_label_en: str
    section_label_bn: str
    text_orig: str
    text_trans: str
    orig_lang: Literal["en", "bn"]
    translation_risk: float
    retrieval_path: list[str] = Field(default_factory=list)
    score: float


class Claim(BaseModel):
    """One claim with evidence markers."""

    text: str
    evidence_ids: list[str]  # subset of ledger eids


class DraftAnswer(BaseModel):
    """Output of the reasoner node."""

    answer_text: str  # in user's language, with [E#] markers
    claims: list[Claim] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)


class VerificationReport(BaseModel):
    """Output of the verifier node."""

    ids_valid: bool
    corpus_refs_valid: bool
    claim_labels: list[Literal["SUPPORTED", "PARTIAL", "UNSUPPORTED", "CONTRADICTED"]] = (
        Field(default_factory=list)
    )
    support_rate: float = 0.0
    mean_cited_translation_risk: float = 0.0
    cross_lingual_consistent: list[bool] = Field(default_factory=list)
    evidence_sufficiency: float = 0.0
    trust_score: float = 0.0
    decision: Literal["accept", "revise", "abstain"] = "abstain"
    feedback: str = ""


class FinalResponse(BaseModel):
    """Final user-facing response."""

    answer_text: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    decision: Literal["accept", "revise", "abstain"]
    disclaimer: str = (
        "⚠️ This is legal information only, NOT legal advice. "
        "Consult a qualified lawyer for advice on your specific situation."
    )
    trace_id: str = ""


# ---------------------------------------------------------------------------
# Trace and message models
# ---------------------------------------------------------------------------
class TraceEvent(BaseModel):
    """Appended by each agent node for observability (§1.6)."""

    node: str
    inputs_summary: str
    outputs_summary: str
    latency_ms: float
    tokens_used: int = 0


class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str


class Candidate(BaseModel):
    """Retrieval candidate before curation."""

    record_id: str
    chunk_idx: int = 0
    act_code: ActCode | str = ""
    text_en: str = ""
    text_bn: str = ""
    score: float = 0.0
    retrieval_path: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# LangGraph state (§7.2)
# ---------------------------------------------------------------------------
try:
    from typing import TypedDict
except ImportError:
    from typing_extensions import TypedDict


class AgentState(TypedDict, total=False):
    session_id: str
    history: list[Message]
    # Memory context from the web app (never evidence, never cited):
    conversation_summary: str   # layer 1: summary of older turns in this chat
    user_memory: str            # layer 2: lasting facts about the user
    past_context: str           # layer 3: related earlier chats
    user_query: str
    plan: QueryPlan | None
    candidates: Annotated[list[Candidate], operator.add]
    ledger: list[EvidenceItem]
    retrieval_iter: int
    draft: DraftAnswer | None
    verification: VerificationReport | None
    regen_iter: int
    final: FinalResponse | None
    trace: Annotated[list[TraceEvent], operator.add]
