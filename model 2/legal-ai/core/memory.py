import sqlite3
import os
import json
from typing import List, Dict


class ShortTermMemory:
    """Short-term memory: stores last 5 turns within a session."""
    
    def __init__(self, max_turns: int = 5):
        self.turns = []
        self.max_turns = max_turns
    
    def add_turn(self, query: str, answer: str):
        self.turns.append({"query": query, "answer": answer})
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns:]
    
    def get_short_term_context(self) -> str:
        if not self.turns:
            return ""
        parts = []
        for turn in self.turns:
            parts.append(f"User: {turn['query']}\nAgent: {turn['answer']}")
        return "\n\n".join(parts)


class LongTermMemory:
    """Long-term memory: SQLite-based across sessions."""
    
    def __init__(self, db_path: str = None):
        if db_path is None:
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            db_path = os.path.join(project_root, 'memory.db')
        self.db_path = db_path
        self.init_db()
    
    def init_db(self):
        db_dir = os.path.dirname(os.path.abspath(self.db_path))
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    timestamp TEXT,
                    query TEXT,
                    summary TEXT,
                    cited_sections TEXT
                )
            ''')
            conn.commit()
    
    def save_session(self, session_id: str, query: str, summary: str, cited_sections: list):
        import datetime
        timestamp = datetime.datetime.now().isoformat()
        # Use a unique key combining session_id and timestamp to allow multiple entries
        unique_id = f"{session_id}_{timestamp}"
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO sessions (id, timestamp, query, summary, cited_sections)
                VALUES (?, ?, ?, ?, ?)
            ''', (unique_id, timestamp, query, summary, json.dumps(cited_sections)))
            conn.commit()
    
    def get_relevant_sessions(self, query: str, limit: int = 3) -> List[Dict]:
        words = query.split()
        if not words:
            return []
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            # Simple keyword match using OR for broader results
            conditions = []
            params = []
            for word in words[:5]:  # Limit to first 5 words to avoid huge queries
                if len(word) > 2:  # Skip very short words
                    conditions.append("(query LIKE ? OR summary LIKE ?)")
                    params.extend([f"%{word}%", f"%{word}%"])
            
            if not conditions:
                return []
            
            query_str = f"SELECT id, timestamp, query, summary, cited_sections FROM sessions WHERE {' OR '.join(conditions)} ORDER BY timestamp DESC LIMIT ?"
            params.append(limit)
            
            cursor.execute(query_str, params)
            rows = cursor.fetchall()
            
            results = []
            for row in rows:
                results.append({
                    "id": row[0],
                    "timestamp": row[1],
                    "query": row[2],
                    "summary": row[3],
                    "cited_sections": json.loads(row[4]) if row[4] else []
                })
            return results
