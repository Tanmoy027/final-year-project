"""Gradio chat UI for BD Legal Agentic RAG (§M7)."""

from __future__ import annotations

import uuid

import gradio as gr
from dotenv import load_dotenv

load_dotenv()

DISCLAIMER = (
    "⚠️ This is legal information only, NOT legal advice. "
    "Consult a qualified lawyer for advice on your specific situation."
)


def chat(message: str, history: list) -> str:
    """Process a chat message through the agentic pipeline."""
    from bdlegal.agents.graph import graph

    session_id = str(uuid.uuid4())
    initial_state = {
        "session_id": session_id,
        "user_query": message,
        "history": [],
        "candidates": [],
        "ledger": [],
        "retrieval_iter": 0,
        "regen_iter": 0,
        "plan": None,
        "draft": None,
        "verification": None,
        "final": None,
        "trace": [],
    }

    try:
        result = graph.invoke(initial_state)
        final = result.get("final")

        if final is None:
            return f"❌ Unable to process your question.\n\n---\n{DISCLAIMER}"

        answer = final.answer_text if hasattr(final, "answer_text") else final.get("answer_text", "")
        decision = final.decision if hasattr(final, "decision") else final.get("decision", "")
        citations = final.citations if hasattr(final, "citations") else final.get("citations", [])

        reply = ""

        # Show abstention reason
        if decision == "abstain":
            reply += "**⚠️ Unable to provide a reliable answer.**\n\n"

        reply += answer

        # Show citations
        if citations:
            reply += "\n\n---\n**📎 Citations:**\n"
            for cit in citations:
                eid = cit.get("eid", "?")
                law = cit.get("law", "")
                law_bn = cit.get("law_bn", "")
                risk = cit.get("translation_risk", 0)
                snippet = cit.get("text_snippet", "")[:150]
                risk_marker = " ⚠️ *[machine-translated]*" if risk > 0.5 else ""
                reply += f"\n**[{eid}]** {law}\n"
                reply += f"  {law_bn}{risk_marker}\n"
                reply += f"  > {snippet}...\n"

        reply += f"\n\n---\n{DISCLAIMER}"
        return reply

    except Exception as e:
        return f"❌ Error: {e}\n\n---\n{DISCLAIMER}"


demo = gr.ChatInterface(
    fn=chat,
    title="🇧🇩 BD Legal RAG — Bangladeshi Law Assistant",
    description=(
        "Ask questions about Bangladeshi law in **Bangla**, **English**, or **mixed**. "
        "Covers: Constitution, CPC, CrPC, Companies Act, ICT Act, Labour Act, and Penal Code."
    ),
    examples=[
        "What is the punishment for murder under the Penal Code?",
        "দণ্ডবিধির ৩০২ ধারায় কি শাস্তি?",
        "What are the grounds for bail under CrPC?",
        "কোম্পানি আইনে পরিচালকের দায়িত্ব কি?",
    ],
    theme="soft",
)

if __name__ == "__main__":
    demo.launch(share=False)
