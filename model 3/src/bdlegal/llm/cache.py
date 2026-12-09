import sqlite3
import hashlib
import json
import time
from typing import Callable, Any
from functools import wraps
from bdlegal.llm.base import LLMProvider

class LLMCache:
    def __init__(self, db_path: str = "llm_cache.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS llm_cache (
                    key TEXT PRIMARY KEY,
                    prompt TEXT,
                    response TEXT,
                    model TEXT,
                    tokens INTEGER,
                    latency REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')

    def _generate_key(self, model: str, prompt: str, params: dict) -> str:
        key_str = f"{model}|{prompt}|{json.dumps(params, sort_keys=True)}"
        return hashlib.sha256(key_str.encode()).hexdigest()

    def get(self, key: str) -> str | None:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT response FROM llm_cache WHERE key = ?", (key,))
            row = cursor.fetchone()
            if row:
                return row[0]
        return None

    def put(self, key: str, prompt: str, response: str, model: str, tokens: int, latency: float):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                INSERT OR REPLACE INTO llm_cache (key, prompt, response, model, tokens, latency)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (key, prompt, response, model, tokens, latency))

def with_cache(cache: LLMCache):
    def decorator(func: Callable):
        @wraps(func)
        def wrapper(self: LLMProvider, prompt: str, system: str | None = None, temperature: float = 0.0, response_schema=None):
            model_name = getattr(self, "model", "unknown")
            params = {"system": system, "temperature": temperature, "schema": str(response_schema) if response_schema else None}
            key = cache._generate_key(model_name, prompt, params)
            
            cached_response = cache.get(key)
            if cached_response is not None:
                return cached_response
                
            start_time = time.time()
            response = func(self, prompt, system, temperature, response_schema)
            latency = time.time() - start_time
            
            tokens = self.count_tokens(response)
            cache.put(key, prompt, response, model_name, tokens, latency)
            return response
        return wrapper
    return decorator
