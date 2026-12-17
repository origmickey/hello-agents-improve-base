import tiktoken
from typing import Dict, List

from ..core.message import Message


class TokenCounter:
    def __init__(self, model="gpt-4"):
        self.model = model
        self._encoding = self._get_encoding()
        self._cache: Dict[str, int] = {}

    def _get_encoding(self):
        try:
            return tiktoken.encoding_for_model(self.model)
        except Exception:
            try:
                return tiktoken.get_encoding("cl100k_base")
            except Exception:
                return None

    def _count_text(self, text):
        if self._encoding:
            return len(self._encoding.encode(text))
        return len(text) // 4

    def count_message(self, message: Message):
        key = f"{message.role}:{message.content}"
        if key in self._cache:
            return self._cache[key]
        tokens = self._count_text(message.content) + 4
        self._cache[key] = tokens
        return tokens

    def count_messages(self, messages: List[Message]):
        return sum(self.count_message(msg) for msg in messages)

    def clear_cache(self):
        self._cache.clear()