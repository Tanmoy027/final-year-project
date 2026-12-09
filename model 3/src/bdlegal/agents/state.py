"""AgentState definition — re-exports from schema.py for convenience.

The canonical AgentState is defined in schema.py (§7.2).
This module exists so agent nodes can ``from .state import AgentState``.
"""

from bdlegal.schema import AgentState  # noqa: F401

__all__ = ["AgentState"]
