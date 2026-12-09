"""Web application layer for System A: accounts, chat history and memory.

Modules:
    db        - SQLite storage (users, conversations, messages, memories)
    auth      - password hashing and signed session tokens
    memory    - the three memory layers (conversation, user facts, past-chat recall)
    pipeline  - runs the LangGraph pipeline and reports progress per node
    routes    - FastAPI routes used by the React frontend in ``web/``
"""
