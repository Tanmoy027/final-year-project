from google.adk.agents import LlmAgent
from google.adk.tools import FunctionTool
from core.llm_client import adk_model
from core.prompts import ADVOCATE_B_SYSTEM_PROMPT


def get_evidence_ledger(state: dict) -> str:
    """Returns the evidence ledger contents for the advocate to analyze."""
    ledger = state.get('evidence_ledger', None)
    if ledger is None:
        return "No evidence ledger available. Cannot proceed."
    return ledger.get_context_for_agents()

evidence_tool_b = FunctionTool(func=get_evidence_ledger)

advocate_b = LlmAgent(
    name="AdvocateB",
    model=adk_model("advocate_b"),
    instruction=ADVOCATE_B_SYSTEM_PROMPT,
    tools=[evidence_tool_b],
)
