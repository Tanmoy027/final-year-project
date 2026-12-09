import json
import logging
import os
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Dict, Any

from src.config import SESSION_DIR, SHORT_TERM_WINDOW, GEMINI_API_KEY, GEMINI_MODEL

try:
    from google import genai
except ImportError:
    genai = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

@dataclass
class Turn:
    role: str
    content: str
    timestamp: str
    metadata: Optional[Dict[str, Any]] = None

    @classmethod
    def from_dict(cls, data: dict):
        return cls(
            role=data.get('role', ''),
            content=data.get('content', ''),
            timestamp=data.get('timestamp', ''),
            metadata=data.get('metadata')
        )

class SessionManager:
    def __init__(self, session_id: str, session_dir: Optional[Path] = None):
        self.session_id = session_id
        self.session_dir = session_dir or SESSION_DIR
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.session_file = self.session_dir / f"{self.session_id}.json"
        
        self.turns: List[Turn] = []
        self.long_term_summary: Optional[str] = None
        self.created_at: str = datetime.now(timezone.utc).isoformat()
        self.updated_at: str = self.created_at
        
        self.load_session()

    def add_turn(self, role: str, content: str, metadata: dict = None):
        turn = Turn(
            role=role,
            content=content,
            timestamp=datetime.now(timezone.utc).isoformat(),
            metadata=metadata
        )
        self.turns.append(turn)
        self.updated_at = datetime.now(timezone.utc).isoformat()
        self.save_session()

    def get_recent_turns(self, n: int = None) -> List[Turn]:
        n = n or SHORT_TERM_WINDOW
        return self.turns[-n:] if n > 0 else []

    def get_context_for_llm(self) -> str:
        context_parts = []
        if self.long_term_summary:
            context_parts.append(f"Previous Summary:\n{self.long_term_summary}\n")
            
        recent_turns = self.get_recent_turns()
        if recent_turns:
            context_parts.append("Recent Conversation:")
            for turn in recent_turns:
                role = "User" if turn.role.lower() == 'user' else "Assistant"
                context_parts.append(f"{role}: {turn.content}")
                
        return "\n".join(context_parts)

    def summarize_if_needed(self, llm_client=None) -> Optional[str]:
        if len(self.turns) <= SHORT_TERM_WINDOW:
            return None
            
        turns_to_summarize = self.turns[:-SHORT_TERM_WINDOW]
        
        summary = ""
        if genai and GEMINI_API_KEY:
            try:
                prompt = "Summarize the following conversation key points:\n\n"
                for t in turns_to_summarize:
                    prompt += f"{t.role}: {t.content}\n"
                
                client = genai.Client(api_key=GEMINI_API_KEY)
                response = client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=prompt
                )
                summary = response.text
            except Exception as e:
                logger.error(f"Error calling LLM for summary: {e}")
                summary = self._fallback_summary(turns_to_summarize)
        else:
            summary = self._fallback_summary(turns_to_summarize)
            
        self.long_term_summary = summary
        self.save_session()
        return self.long_term_summary

    def _fallback_summary(self, turns: List[Turn]) -> str:
        summary_points = []
        for t in turns:
            if t.role == 'user':
                summary_points.append(f"User asked: {t.content}")
            else:
                summary_points.append(f"Assistant replied: {t.content[:50]}...")
        return " | ".join(summary_points)

    def save_session(self):
        temp_file = self.session_file.with_suffix('.tmp')
        data = {
            "session_id": self.session_id,
            "turns": [asdict(t) for t in self.turns],
            "long_term_summary": self.long_term_summary,
            "created_at": self.created_at,
            "updated_at": self.updated_at
        }
        try:
            with open(temp_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=4, ensure_ascii=False)
            temp_file.replace(self.session_file)
        except Exception as e:
            logger.error(f"Failed to save session: {e}")
            if temp_file.exists():
                temp_file.unlink()

    def load_session(self) -> bool:
        if not self.session_file.exists():
            return False
            
        try:
            with open(self.session_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            self.session_id = data.get('session_id', self.session_id)
            self.long_term_summary = data.get('long_term_summary')
            self.created_at = data.get('created_at', self.created_at)
            self.updated_at = data.get('updated_at', self.updated_at)
            
            self.turns = [Turn.from_dict(t) for t in data.get('turns', [])]
            return True
        except Exception as e:
            logger.error(f"Failed to load session: {e}")
            return False

    def get_long_term_summary(self) -> Optional[str]:
        return self.long_term_summary

    def clear(self):
        self.turns = []
        self.long_term_summary = None
        self.updated_at = datetime.now(timezone.utc).isoformat()
        if self.session_file.exists():
            self.session_file.unlink()
