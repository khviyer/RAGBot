"""User message history management."""

import logging
from typing import Dict, List, Optional
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

from config import Config

logger = logging.getLogger(__name__)


@dataclass
class Interaction:
    """Represents a single user interaction."""
    role: str  # "user" or "assistant"
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    interaction_type: str = "text"  # "text", "image", "rag"


class UserHistoryManager:
    """Manages conversation history per user."""
    
    def __init__(self, max_history: int = None):
        self.max_history = max_history or Config.MAX_HISTORY_PER_USER
        self._history: Dict[int, List[Interaction]] = defaultdict(list)
        self._last_image_result: Dict[int, Dict] = {}
        self._last_rag_result: Dict[int, Dict] = {}
    
    def add_interaction(self, user_id: int, role: str, content: str,
                       interaction_type: str = "text"):
        """Add an interaction to user's history."""
        interaction = Interaction(
            role=role,
            content=content,
            interaction_type=interaction_type
        )
        
        self._history[user_id].append(interaction)
        
        if len(self._history[user_id]) > self.max_history * 2:
            self._history[user_id] = self._history[user_id][-self.max_history * 2:]
    
    def get_history(self, user_id: int, as_messages: bool = True) -> List:
        """
        Get user's conversation history.
        
        Args:
            user_id: The user's ID
            as_messages: If True, return as list of dicts for LLM
        
        Returns:
            List of interactions or message dicts
        """
        history = self._history.get(user_id, [])
        
        if as_messages:
            return [
                {"role": h.role, "content": h.content}
                for h in history[-self.max_history * 2:]
            ]
        
        return history
    
    def clear_history(self, user_id: int):
        """Clear a user's history."""
        if user_id in self._history:
            del self._history[user_id]
        if user_id in self._last_image_result:
            del self._last_image_result[user_id]
        if user_id in self._last_rag_result:
            del self._last_rag_result[user_id]
    
    def store_image_result(self, user_id: int, result: Dict):
        """Store the last image description result for a user."""
        self._last_image_result[user_id] = {
            **result,
            "timestamp": datetime.now()
        }
    
    def get_last_image_result(self, user_id: int) -> Optional[Dict]:
        """Get the last image description result for a user."""
        return self._last_image_result.get(user_id)
    
    def store_rag_result(self, user_id: int, query: str, result: Dict):
        """Store the last RAG result for a user."""
        self._last_rag_result[user_id] = {
            "query": query,
            **result,
            "timestamp": datetime.now()
        }
    
    def get_last_rag_result(self, user_id: int) -> Optional[Dict]:
        """Get the last RAG result for a user."""
        return self._last_rag_result.get(user_id)
    
    def get_last_interaction_summary(self, user_id: int) -> Optional[str]:
        """Get a summary of the user's last interaction."""
        if user_id in self._last_image_result:
            img = self._last_image_result[user_id]
            return f"Image: {img.get('caption', 'No caption')}"
        
        if user_id in self._last_rag_result:
            rag = self._last_rag_result[user_id]
            return f"Query: {rag.get('query', 'Unknown')}"
        
        history = self._history.get(user_id, [])
        if history:
            last = history[-1]
            return f"{last.role}: {last.content[:100]}..."
        
        return None


history_manager = UserHistoryManager()
